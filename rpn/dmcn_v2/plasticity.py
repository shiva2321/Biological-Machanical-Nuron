"""Block-Diagonal Orthogonal Weight Modification (OWM) + MESU plasticity floor.

Fixes two v1 continual-learning bugs identified in `docs/v2/ARCHITECTURE_V2_PLAN.md`:
1. Projects pure instantaneous local updates BEFORE scaling/momentum (no stale
   cross-task momentum leakage across orthogonal subspaces).
2. Enables null-space-only weight decay (zero erosion of occupied task subspaces)
   while applying a non-destructive MESU floor `P_eff = (1 - f)*P + f*I` at
   projection time so `P` never exponentially forgets earlier tasks over batches.
"""
from __future__ import annotations

from typing import List, Tuple
import torch
import torch.nn as nn


class BlockOWMProjector(nn.Module):
    """Block-diagonal online Woodbury orthogonal projector with MESU floor."""

    def __init__(
        self,
        d_psi: int,
        n_blocks: int = 4,
        ridge: float = 1.0,
        mesu_floor: float = 0.02,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_psi = int(d_psi)
        self.n_blocks = max(1, min(int(n_blocks), self.d_psi))
        self.ridge = max(1e-6, float(ridge))
        self.mesu_floor = float(mesu_floor)

        # Partition d_psi cleanly into n_blocks contiguous slices
        self.slices: List[Tuple[int, int]] = []
        base = self.d_psi // self.n_blocks
        rem = self.d_psi % self.n_blocks
        cursor = 0
        for idx in range(self.n_blocks):
            size = base + (1 if idx < rem else 0)
            self.slices.append((cursor, cursor + size))
            eye = torch.eye(size, device=device, dtype=dtype)
            self.register_buffer(f"P_{idx}", eye)
            cursor += size

    def _get_block(self, idx: int) -> torch.Tensor:
        return getattr(self, f"P_{idx}")

    def _set_block(self, idx: int, val: torch.Tensor) -> None:
        getattr(self, f"P_{idx}").copy_(val)

    @torch.no_grad()
    def reset(self) -> None:
        """Reset all block projectors back to identity."""
        for idx, (s, e) in enumerate(self.slices):
            p_blk = self._get_block(idx)
            p_blk.copy_(torch.eye(e - s, device=p_blk.device, dtype=p_blk.dtype))

    @torch.no_grad()
    def project(self, grad: torch.Tensor, ablate: bool = False) -> torch.Tensor:
        """Project a gradient/matrix `(rows, d_psi)` through block-diagonal `P_eff`."""
        if ablate:
            return grad.clone()
        out = torch.empty_like(grad)
        f = self.mesu_floor
        one_minus_f = 1.0 - f
        for idx, (s, e) in enumerate(self.slices):
            g_blk = grad[:, s:e]
            p_blk = self._get_block(idx)
            proj_blk = g_blk @ p_blk
            if f > 0.0:
                out[:, s:e] = one_minus_f * proj_blk + f * g_blk
            else:
                out[:, s:e] = proj_blk
        return out

    @torch.no_grad()
    def update(self, psi: torch.Tensor, ablate: bool = False) -> None:
        """Absorb input subspace `psi` of shape `(B, d_psi)` via exact block Woodbury."""
        if ablate:
            return
        bsz = int(psi.shape[0])
        if bsz == 0:
            return
        dev = psi.device
        dtype = psi.dtype
        eye_b = torch.eye(bsz, device=dev, dtype=dtype) * self.ridge

        for idx, (s, e) in enumerate(self.slices):
            x_blk = psi[:, s:e]
            p_blk = self._get_block(idx)
            # K = P X^T (size, B); S = ridge * I_B + X K (B, B)
            k_mat = p_blk @ x_blk.T
            s_mat = eye_b + x_blk @ k_mat
            # Solve S * U = K^T  =>  U = S^{-1} K^T  =>  delta = K @ U
            try:
                u_mat = torch.linalg.solve(s_mat, k_mat.T)
            except RuntimeError:
                u_mat = torch.linalg.pinv(s_mat) @ k_mat.T
            p_new = p_blk - (k_mat @ u_mat)
            p_new = 0.5 * (p_new + p_new.T)
            self._set_block(idx, p_new)

    @torch.no_grad()
    def memory_bytes(self) -> int:
        total = 0
        for idx in range(self.n_blocks):
            p_blk = self._get_block(idx)
            total += p_blk.numel() * p_blk.element_size()
        return total


class CheckpointedGramHead(nn.Module):
    """Exact batch-order-invariant Gram-Cholesky accumulator for readout layers.

    Accumulates `G += psi^T psi` and `H += psi^T Y` in-place on GPU/CPU and
    solves `W^T = cholesky_solve(H, cholesky(G))` cleanly at evaluation/task
    checkpoints (algebraically identical to exact Woodbury RLS).
    """

    def __init__(
        self,
        d_psi: int,
        d_out: int,
        ridge: float = 1.0,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_psi = int(d_psi)
        self.d_out = int(d_out)
        self.ridge = max(1e-6, float(ridge))
        self.register_buffer("gram", torch.eye(self.d_psi, device=device, dtype=dtype) * self.ridge)
        self.register_buffer("cross", torch.zeros((self.d_psi, self.d_out), device=device, dtype=dtype))
        self.dirty = False

    @torch.no_grad()
    def reset(self) -> None:
        self.gram.copy_(
            torch.eye(self.d_psi, device=self.gram.device, dtype=self.gram.dtype) * self.ridge
        )
        self.cross.zero_()
        self.dirty = False

    @torch.no_grad()
    def accumulate(self, psi: torch.Tensor, target: torch.Tensor) -> None:
        self.gram.add_(psi.T @ psi)
        self.cross.add_(psi.T @ target)
        self.dirty = True

    @torch.no_grad()
    def solve(self) -> torch.Tensor:
        """Return solved readout weight matrix of shape `(d_out, d_psi)`."""
        g_sym = 0.5 * (self.gram + self.gram.T)
        try:
            chol = torch.linalg.cholesky(g_sym)
            w_t = torch.cholesky_solve(self.cross, chol)
        except RuntimeError:
            jitter = torch.eye(self.d_psi, device=g_sym.device, dtype=g_sym.dtype) * (self.ridge * 1e-3 + 1e-5)
            w_t = torch.linalg.solve(g_sym + jitter, self.cross)
        self.dirty = False
        return w_t.T.contiguous()
