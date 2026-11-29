"""Coordinate-free sparse dendritic topology with Correlation-Guided SET rewiring.

Replaces hardcoded 2D spatial patch masks (`make_patch_receptive_field_mask`)
with a general Erdős-Rényi sparse connectivity mask that periodically prunes
weakest synapses and regrows connections onto presynaptic dimensions showing
the highest local dendritic burst-input correlation.
"""
from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn


class SparseTopologyManager(nn.Module):
    """Manages binary dendritic fan-in masks and correlation-guided SET rewiring."""

    def __init__(
        self,
        n_rows: int,
        d_psi: int,
        density: float,
        sparse_threshold: int,
        rewire_interval: int,
        rewire_fraction: float,
        alpha_corr: float,
        seed: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.n_rows = int(n_rows)
        self.d_psi = int(d_psi)
        self.rewire_interval = max(1, int(rewire_interval))
        self.rewire_fraction = float(rewire_fraction)
        self.alpha_corr = float(alpha_corr)
        self.is_sparse = (self.d_psi >= int(sparse_threshold)) and (density < 0.999)

        self._gen = torch.Generator(device="cpu")
        self._gen.manual_seed(int(seed) + 31337)

        # Last column is the constant dendritic bias spine (always connected).
        n_non_bias = max(1, self.d_psi - 1)
        if self.is_sparse:
            k_active = max(4, min(n_non_bias, int(round(density * n_non_bias))))
            mask_cpu = torch.zeros((self.n_rows, self.d_psi), dtype=dtype)
            scores = torch.rand((self.n_rows, n_non_bias), generator=self._gen, dtype=dtype)
            top_idx = torch.topk(scores, k=k_active, dim=1).indices
            mask_cpu.scatter_(1, top_idx, 1.0)
            mask_cpu[:, -1] = 1.0
            self.k_active = k_active
        else:
            mask_cpu = torch.ones((self.n_rows, self.d_psi), dtype=dtype)
            self.k_active = n_non_bias

        self.register_buffer("mask", mask_cpu.to(device=device))
        self.register_buffer(
            "corr_ema",
            torch.zeros((self.n_rows, self.d_psi), device=device, dtype=dtype),
        )
        self.step_count = 0
        self.rewire_events = 0

    @torch.no_grad()
    def observe_correlation(self, delta_branch: torch.Tensor, psi: torch.Tensor) -> None:
        """Accumulate strictly local |delta_branch|^T @ |psi| correlation EMA."""
        if not self.is_sparse:
            return
        bsz = max(1, int(psi.shape[0]))
        local_corr = (delta_branch.abs().T @ psi.abs()) / float(bsz)
        self.corr_ema.mul_(1.0 - self.alpha_corr).add_(local_corr, alpha=self.alpha_corr)

    @torch.no_grad()
    def observe_local_activity(self, grad_mag: torch.Tensor) -> None:
        """Accumulate full-trajectory TD-modulated local correlation EMA directly."""
        if not self.is_sparse:
            return
        self.corr_ema.mul_(1.0 - self.alpha_corr).add_(grad_mag, alpha=self.alpha_corr)

    @torch.no_grad()
    def maybe_rewire(
        self,
        w_flat: torch.Tensor,
        regrow_std: float,
        ablate_rewiring: bool = False,
    ) -> Tuple[int, torch.Tensor]:
        """Prune weakest synapses and regrow highest-correlation inactive synapses.

        Returns `(n_rewired_total, updated_w_flat)` while preserving exact row fan-in.
        """
        self.step_count += 1
        if ablate_rewiring or (not self.is_sparse) or (self.step_count % self.rewire_interval != 0):
            return 0, w_flat

        n_non_bias = self.d_psi - 1
        n_inactive = n_non_bias - self.k_active
        k_swap = min(n_inactive, max(1, int(round(self.rewire_fraction * self.k_active))))
        if k_swap <= 0 or n_non_bias <= 1:
            return 0, w_flat

        dev = w_flat.device
        dtype = w_flat.dtype
        active_nb = self.mask[:, :n_non_bias] > 0.5

        # 1. Identify k_swap weakest active synapses per row (inactive set to +inf)
        mag = w_flat[:, :n_non_bias].abs().clone()
        mag = torch.where(active_nb, mag, torch.full_like(mag, float("inf")))
        prune_idx = torch.topk(mag, k=k_swap, dim=1, largest=False).indices

        # 2. Identify k_swap highest-correlation inactive synapses per row (active set to -inf)
        tie_noise = torch.rand((self.n_rows, n_non_bias), generator=self._gen, dtype=dtype).to(dev) * 1e-7
        corr_nb = self.corr_ema[:, :n_non_bias] + tie_noise
        corr_nb = torch.where(~active_nb, corr_nb, torch.full_like(corr_nb, float("-inf")))
        regrow_idx = torch.topk(corr_nb, k=k_swap, dim=1, largest=True).indices

        # 3. Apply swap to mask and weights
        self.mask.scatter_(1, prune_idx, 0.0)
        w_flat.scatter_(1, prune_idx, 0.0)

        new_vals = (
            torch.randn((self.n_rows, k_swap), generator=self._gen, dtype=dtype).to(dev)
            * float(regrow_std)
        )
        self.mask.scatter_(1, regrow_idx, 1.0)
        w_flat.scatter_(1, regrow_idx, new_vals)
        self.mask[:, -1] = 1.0

        self.rewire_events += 1
        return int(self.n_rows * k_swap), w_flat

    @torch.no_grad()
    def active_synapse_count(self) -> int:
        return int((self.mask > 0.5).sum().item())
