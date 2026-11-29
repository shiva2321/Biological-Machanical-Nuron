"""Unified stateful dendritic neuron layer (`DMCNv2`) with local `PDNCv2` plasticity.

Combines inside one strictly autograd-free (`requires_grad=False`) `nn.Module`:
1. Dual-band causal sensory conditioning (fast-attack slow-release RMS contrast,
   causal transient, and a single locally gated log-energy scalar).
2. Complex Zero-Order-Hold oscillatory spine bank (`O(K * d_in)` state).
3. Coordinate-free sparse paired dendrites (`dCaAP` + `tanh` + bounded pairwise
   multiplicative coincidence + divisive soft lateral competition) with
   Correlation-Guided SET rewiring (`SparseTopologyManager`).
4. Local `PDNCv2` plasticity: antithetic Weight Mirroring + Kolen-Pollack
   reciprocal feedback alignment (disjoint RNG, zero weight transport),
   burst-gated Oja dendritic sharpening, Block-Diagonal OWM with MESU floor and
   null-space-only weight decay, and TD(lambda) eligibility traces.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn

from .config import UnifiedDMCNv2Config
from .plasticity import BlockOWMProjector, CheckpointedGramHead
from .topology import SparseTopologyManager


class UnifiedDendriticLayer(nn.Module):
    """Single general-purpose stateful dendritic layer (CPU & CUDA, zero autograd)."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        cfg: UnifiedDMCNv2Config,
        is_readout: bool = False,
        linear_readout: bool = False,
        layer_seed_offset: int = 0,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.cfg = cfg
        self.is_readout = bool(is_readout)
        self.linear_readout = bool(is_readout and linear_readout)
        self.n_branches = 1 if self.linear_readout else int(cfg.n_branches)
        self.n_spines = 0 if self.linear_readout else int(cfg.n_spine_scales)
        self.n_rows = self.d_out * self.n_branches

        # Feature layout:
        # - linear_readout: [x (d_in), bias (1)] (avoids redundant double RMS/spine on already-conditioned h)
        # - dendritic cell: [x_norm (d_in), transient (d_in), spine_re (K*d_in), spine_im (K*d_in), scale_feat (1), bias (1)]
        if self.linear_readout:
            self.d_psi = self.d_in + 1
            self.idx_scale = -1
            self.idx_bias = self.d_psi - 1
        elif self.n_spines > 0:
            self.d_psi = (2 + 2 * self.n_spines) * self.d_in + 2
            self.idx_scale = self.d_psi - 2
            self.idx_bias = self.d_psi - 1
        else:
            self.d_psi = 2 * self.d_in + 2
            self.idx_scale = self.d_psi - 2
            self.idx_bias = self.d_psi - 1

        layer_seed = int(cfg.seed) + int(layer_seed_offset) * 1009

        # Strictly disjoint RNG streams for forward weights, feedback, probes, and shuffle null
        gen_w = torch.Generator(device="cpu").manual_seed(layer_seed)
        gen_b = torch.Generator(device="cpu").manual_seed(layer_seed + 7919)
        self._gen_wm = torch.Generator(device="cpu").manual_seed(layer_seed + 23117)
        self._gen_shuf = torch.Generator(device="cpu").manual_seed(layer_seed + 15485)

        # Coordinate-free sparse dendritic topology (dense automatically below sparse_threshold)
        self.topology = SparseTopologyManager(
            n_rows=self.n_rows,
            d_psi=self.d_psi,
            density=1.0 if self.linear_readout else cfg.connectivity_density,
            sparse_threshold=cfg.sparse_threshold,
            rewire_interval=cfg.rewire_interval,
            rewire_fraction=cfg.rewire_fraction,
            alpha_corr=cfg.alpha_corr,
            seed=layer_seed,
            device=device,
            dtype=dtype,
        )

        # Forward dendritic weights W: (d_out * n_branches, d_psi)
        fan_in = max(1, self.topology.k_active)
        self.w_init_std = float(cfg.weight_init_scale) / math.sqrt(float(fan_in) * float(self.n_branches))
        w_cpu = torch.randn((self.n_rows, self.d_psi), generator=gen_w, dtype=dtype) * self.w_init_std
        w_cpu[:, self.idx_bias] = 0.0
        self.register_buffer("W", w_cpu.to(device=device) * self.topology.mask)

        # Reciprocal apical feedback matrix B_fb: (d_in, d_out) — independent RNG (zero weight transport)
        fb_std = float(cfg.fb_init_scale) / math.sqrt(float(max(1, self.d_out)))
        b_cpu = torch.randn((self.d_in, self.d_out), generator=gen_b, dtype=dtype) * fb_std
        self.register_buffer("B_fb", b_cpu.to(device=device))

        # Dual-band causal sensory state & single learned log-scale gate
        self.register_buffer("rms_energy", torch.ones((1, 1), device=device, dtype=dtype))
        self.rms_initialized = False
        self.register_buffer("transient_ema", torch.zeros((1, self.d_in), device=device, dtype=dtype))
        self.transient_initialized = False
        self.register_buffer("scale_gate_logit", torch.zeros((), device=device, dtype=dtype))

        # Complex oscillatory spine parameters and states
        if self.n_spines > 0:
            if self.n_spines == 1:
                taus = torch.tensor([cfg.tau_min], dtype=dtype)
                omegas = torch.tensor([0.0], dtype=dtype)
            else:
                taus = torch.logspace(
                    math.log10(max(1e-3, cfg.tau_min)),
                    math.log10(max(cfg.tau_min + 1e-3, cfg.tau_max)),
                    steps=self.n_spines,
                    dtype=dtype,
                )
                # Mode 0 is purely real exponential decay; higher modes span phase frequencies
                omegas = torch.linspace(0.0, 2.2, steps=self.n_spines, dtype=dtype)
            self.register_buffer("spine_taus", taus.to(device=device))
            self.register_buffer("spine_omegas", omegas.to(device=device))
            self.register_buffer(
                "spine_re", torch.zeros((self.n_spines, self.d_in), device=device, dtype=dtype)
            )
            self.register_buffer(
                "spine_im", torch.zeros((self.n_spines, self.d_in), device=device, dtype=dtype)
            )
        else:
            self.spine_taus = None
            self.spine_omegas = None
            self.spine_re = None
            self.spine_im = None

        # Block-Diagonal OWM + MESU projector (always active unless ablated)
        self.projector = BlockOWMProjector(
            d_psi=self.d_psi,
            n_blocks=cfg.owm_blocks,
            ridge=cfg.owm_ridge,
            mesu_floor=cfg.mesu_floor,
            device=device,
            dtype=dtype,
        )

        # Optional exact Checkpointed Gram-Cholesky head for linear readout checkpoints
        self.gram_head: Optional[CheckpointedGramHead] = None
        if self.linear_readout and cfg.use_gram_cholesky_readout:
            self.gram_head = CheckpointedGramHead(
                d_psi=self.d_psi,
                d_out=self.d_out,
                ridge=cfg.owm_ridge,
                device=device,
                dtype=dtype,
            )

        # TD(lambda) eligibility traces (O(1) memory in trajectory length)
        self.register_buffer("elig_w", torch.zeros((self.n_rows, self.d_psi), device=device, dtype=dtype))
        self.register_buffer("elig_b", torch.zeros((self.d_in, self.d_out), device=device, dtype=dtype))
        self.register_buffer("accum_dw", torch.zeros((self.n_rows, self.d_psi), device=device, dtype=dtype))
        self.register_buffer("accum_db", torch.zeros((self.d_in, self.d_out), device=device, dtype=dtype))
        self.accum_steps = 0

        # Subspace-preserving per-branch scalar RMS (used with OWM) + local elementwise synaptic BONG (used without OWM)
        self.register_buffer("branch_rms", torch.zeros((self.n_rows, 1), device=device, dtype=dtype))
        self.register_buffer("fb_rms", torch.zeros((1, self.d_out), device=device, dtype=dtype))
        self.register_buffer("syn_m_w", torch.zeros((self.n_rows, self.d_psi), device=device, dtype=dtype))
        self.register_buffer("syn_v_w", torch.zeros((self.n_rows, self.d_psi), device=device, dtype=dtype))
        self.register_buffer("syn_m_b", torch.zeros((self.d_in, self.d_out), device=device, dtype=dtype))
        self.register_buffer("syn_v_b", torch.zeros((self.d_in, self.d_out), device=device, dtype=dtype))
        self.opt_steps = 0

        # Cached local pre/post tensors for strictly local plasticity (zero autograd)
        self._last_x_norm: Optional[torch.Tensor] = None
        self._last_psi: Optional[torch.Tensor] = None
        self._last_scale_raw: Optional[torch.Tensor] = None
        self._last_d_branch: Optional[torch.Tensor] = None
        self._last_dphi_branch: Optional[torch.Tensor] = None
        self._last_z_soma: Optional[torch.Tensor] = None
        self._last_dz_dv: Optional[torch.Tensor] = None
        self._last_lat_denom: Optional[torch.Tensor] = None
        self._was_1d: bool = True

    @torch.no_grad()
    def reset_temporal_state(self) -> None:
        """Reset episode-local temporal states (RMS envelope, transient, spines, traces)."""
        self.rms_energy.fill_(1.0)
        self.rms_initialized = False
        self.transient_ema.zero_()
        self.transient_initialized = False
        if self.spine_re is not None and self.spine_im is not None:
            self.spine_re.zero_()
            self.spine_im.zero_()
        self.reset_eligibility()

    @torch.no_grad()
    def reset_eligibility(self) -> None:
        self.elig_w.zero_()
        self.elig_b.zero_()
        self.accum_dw.zero_()
        self.accum_db.zero_()
        self.accum_steps = 0

    def _scale_gate_value(self) -> torch.Tensor:
        if self.cfg.ablation.ablate_scale_gate or self.cfg.ablation.ablate_sensory_conditioning:
            return torch.zeros_like(self.scale_gate_logit)
        return torch.sigmoid(self.scale_gate_logit)

    def _condition_input(
        self,
        x_mat: torch.Tensor,
        dt: float,
        stateless_eval: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dual-band causal sensory conditioning + complex oscillatory spine assembly."""
        bsz = int(x_mat.shape[0])
        dev = x_mat.device
        dtype = x_mat.dtype

        if self.linear_readout:
            bias_col = torch.ones((bsz, 1), device=dev, dtype=dtype)
            psi = torch.cat([x_mat, bias_col], dim=1)
            return x_mat, psi, torch.zeros((bsz, 1), device=dev, dtype=dtype)

        abl = self.cfg.ablation

        if abl.ablate_sensory_conditioning:
            x_norm = x_mat
            s_raw = torch.zeros((bsz, 1), device=dev, dtype=dtype)
        else:
            q_t = (x_mat * x_mat).mean(dim=-1, keepdim=True)
            if bsz == 1:
                if not self.rms_initialized:
                    e_t = q_t
                    if not stateless_eval:
                        self.rms_energy.copy_(e_t)
                        self.rms_initialized = True
                else:
                    decayed = (1.0 - self.cfg.alpha_rms) * self.rms_energy
                    e_t = torch.maximum(decayed, q_t)
                    if not stateless_eval:
                        self.rms_energy.copy_(e_t)
            else:
                # Strictly per-sample causal RMS for i.i.d. mini-batches (zero cross-sample leakage)
                e_t = q_t
            x_norm = torch.clamp(x_mat / torch.sqrt(e_t + self.cfg.eps_rms), -8.0, 8.0)
            s_raw = torch.tanh(0.5 * torch.log(e_t + self.cfg.eps_rms))

        # Causal fast transient + complex oscillatory spine bank
        if abl.ablate_spine_bank:
            transient = torch.zeros_like(x_norm)
            spine_feats = (
                torch.zeros((bsz, 2 * self.n_spines * self.d_in), device=dev, dtype=dtype)
                if self.n_spines > 0
                else None
            )
        else:
            if bsz == 1:
                alpha_tr = 1.0 - math.exp(-max(1e-4, float(dt)) / max(1e-4, self.cfg.tau_transient))
                if not self.transient_initialized:
                    transient = torch.zeros_like(x_norm)
                    if not stateless_eval:
                        self.transient_ema.copy_(x_norm)
                        self.transient_initialized = True
                else:
                    transient = x_norm - self.transient_ema
                    if not stateless_eval:
                        self.transient_ema.mul_(1.0 - alpha_tr).add_(x_norm, alpha=alpha_tr)
            else:
                transient = torch.zeros_like(x_norm)

            if self.n_spines > 0 and self.spine_re is not None and self.spine_im is not None:
                assert self.spine_taus is not None and self.spine_omegas is not None
                dt_f = max(1e-4, float(dt))
                r_k = torch.exp(-dt_f / self.spine_taus).unsqueeze(1)  # (K, 1)
                ang = (self.spine_omegas * dt_f).unsqueeze(1)
                cos_k = torch.cos(ang)
                sin_k = torch.sin(ang)
                if bsz == 1:
                    x_row = x_norm[0].unsqueeze(0)  # (1, d_in)
                    re_new = r_k * (cos_k * self.spine_re - sin_k * self.spine_im) + (1.0 - r_k) * x_row
                    im_new = r_k * (sin_k * self.spine_re + cos_k * self.spine_im)
                    if not stateless_eval:
                        self.spine_re.copy_(re_new)
                        self.spine_im.copy_(im_new)
                    spine_feats = torch.cat(
                        [re_new.reshape(1, -1), im_new.reshape(1, -1)], dim=1
                    )
                else:
                    # Single-tick batch response from resting spines (zero cross-sample bleed)
                    one_minus_r = (1.0 - r_k).reshape(1, self.n_spines, 1)
                    re_b = one_minus_r * x_norm.unsqueeze(1)  # (B, K, d_in)
                    im_b = torch.zeros_like(re_b)
                    spine_feats = torch.cat(
                        [re_b.reshape(bsz, -1), im_b.reshape(bsz, -1)], dim=1
                    )
            else:
                spine_feats = None

        g_scale = self._scale_gate_value()
        s_feat = s_raw * g_scale
        bias_col = torch.ones((bsz, 1), device=dev, dtype=dtype)

        if spine_feats is not None:
            psi = torch.cat([x_norm, transient, spine_feats, s_feat, bias_col], dim=1)
        else:
            psi = torch.cat([x_norm, transient, s_feat, bias_col], dim=1)
        return x_norm, psi, s_raw

    def _branch_activation(self, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Smooth blend of monotonic tanh and non-monotonic dCaAP band-pass conductance."""
        th = torch.tanh(u)
        d_th = 1.0 - th * th
        rho = 0.0 if self.cfg.ablation.ablate_dcaap else float(self.cfg.dcaap_mix)
        if rho <= 0.0:
            return th, d_th

        beta = float(self.cfg.dcaap_beta)
        s_on = torch.sigmoid(beta * (u - float(self.cfg.dcaap_theta_on)))
        s_off = torch.sigmoid(beta * (u - float(self.cfg.dcaap_theta_off)))
        dcaap = s_on - s_off
        d_dcaap = beta * (s_on * (1.0 - s_on) - s_off * (1.0 - s_off))
        out = (1.0 - rho) * th + rho * dcaap
        dout = (1.0 - rho) * d_th + rho * d_dcaap
        return out, dout

    def _compute_from_psi(
        self,
        x_norm: torch.Tensor,
        psi: torch.Tensor,
        s_raw: torch.Tensor,
        cache: bool = True,
    ) -> torch.Tensor:
        bsz = int(psi.shape[0])
        u_flat = psi @ self.W.T  # (B, d_out * n_branches)

        if self.linear_readout:
            d_branch = u_flat.reshape(bsz, self.d_out, 1)
            dphi_branch = torch.ones_like(d_branch)
            v = u_flat
            z = v
            dz_dv = torch.ones_like(v)
            lat_denom = torch.ones((bsz, 1), device=v.device, dtype=v.dtype)
            h = z
        else:
            d_flat, dphi_flat = self._branch_activation(u_flat)
            d_branch = d_flat.reshape(bsz, self.d_out, self.n_branches)
            dphi_branch = dphi_flat.reshape(bsz, self.d_out, self.n_branches)

            # Paired inter-branch integration: additive + bounded multiplicative coincidence
            d_even = d_branch[:, :, 0::2]
            d_odd = d_branch[:, :, 1::2]
            gamma_m = 0.0 if self.cfg.ablation.ablate_multiplicative else float(self.cfg.gamma_mul)
            v = (d_even + d_odd + gamma_m * (d_even * d_odd)).sum(dim=2)

            if self.is_readout:
                z = v
                dz_dv = torch.ones_like(v)
                lat_denom = torch.ones((bsz, 1), device=v.device, dtype=v.dtype)
                h = z
            else:
                z = torch.tanh(v)
                dz_dv = 1.0 - z * z
                c_lat = (
                    0.0
                    if (self.cfg.ablation.ablate_lateral_competition or self.d_out <= 1)
                    else float(self.cfg.lateral_strength)
                )
                if c_lat > 0.0:
                    lat_denom = 1.0 + c_lat * (z * z).mean(dim=1, keepdim=True)
                    h = z / torch.sqrt(lat_denom)
                else:
                    lat_denom = torch.ones((bsz, 1), device=v.device, dtype=v.dtype)
                    h = z

        if cache:
            self._last_x_norm = x_norm
            self._last_psi = psi
            self._last_scale_raw = s_raw
            self._last_d_branch = d_branch
            self._last_dphi_branch = dphi_branch
            self._last_z_soma = z
            self._last_dz_dv = dz_dv
            self._last_lat_denom = lat_denom

        return h

    def _condition_sequence(
        self,
        x_seq: torch.Tensor,
        dt: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly causal batched sequence conditioning `(B, T, d_in)` -> final-tick `(x_norm, psi, s_raw)`."""
        bsz, t_steps, _ = x_seq.shape
        dev = x_seq.device
        dtype = x_seq.dtype
        if self.linear_readout:
            x_last = x_seq[:, -1, :]
            bias_col = torch.ones((bsz, 1), device=dev, dtype=dtype)
            return x_last, torch.cat([x_last, bias_col], dim=1), torch.zeros((bsz, 1), device=dev, dtype=dtype)

        abl = self.cfg.ablation
        dt_f = max(1e-4, float(dt))
        alpha_tr = 1.0 - math.exp(-dt_f / max(1e-4, self.cfg.tau_transient))

        e_rms = torch.ones((bsz, 1), device=dev, dtype=dtype)
        tr_ema = torch.zeros((bsz, self.d_in), device=dev, dtype=dtype)
        transient = torch.zeros((bsz, self.d_in), device=dev, dtype=dtype)
        x_norm = x_seq[:, 0, :]
        s_raw = torch.zeros((bsz, 1), device=dev, dtype=dtype)

        use_spines = (self.n_spines > 0) and (not abl.ablate_spine_bank)
        if use_spines:
            assert self.spine_taus is not None and self.spine_omegas is not None
            r_k = torch.exp(-dt_f / self.spine_taus).reshape(1, self.n_spines, 1)
            ang = (self.spine_omegas * dt_f).reshape(1, self.n_spines, 1)
            c_rot = r_k * torch.cos(ang)
            s_rot = r_k * torch.sin(ang)
            one_m_r = 1.0 - r_k
            z_re = torch.zeros((bsz, self.n_spines, self.d_in), device=dev, dtype=dtype)
            z_im = torch.zeros((bsz, self.n_spines, self.d_in), device=dev, dtype=dtype)
        else:
            c_rot = None
            s_rot = None
            one_m_r = None
            z_re = None
            z_im = None

        for t in range(t_steps):
            xt = x_seq[:, t, :]
            if abl.ablate_sensory_conditioning:
                x_norm = xt
                s_raw = torch.zeros((bsz, 1), device=dev, dtype=dtype)
            else:
                q_t = (xt * xt).mean(dim=-1, keepdim=True)
                e_rms = q_t if t == 0 else torch.maximum((1.0 - self.cfg.alpha_rms) * e_rms, q_t)
                x_norm = torch.clamp(xt / torch.sqrt(e_rms + self.cfg.eps_rms), -8.0, 8.0)
                s_raw = torch.tanh(0.5 * torch.log(e_rms + self.cfg.eps_rms))

            if not abl.ablate_spine_bank:
                if t == 0:
                    tr_ema = x_norm.clone()
                    transient = torch.zeros_like(x_norm)
                else:
                    transient = x_norm - tr_ema
                    tr_ema = (1.0 - alpha_tr) * tr_ema + alpha_tr * x_norm

            if use_spines and z_re is not None and z_im is not None and c_rot is not None and s_rot is not None and one_m_r is not None:
                xn = x_norm.unsqueeze(1)
                new_re = c_rot * z_re - s_rot * z_im + one_m_r * xn
                new_im = s_rot * z_re + c_rot * z_im
                z_re = new_re
                z_im = new_im

        g_scale = self._scale_gate_value()
        s_feat = s_raw * g_scale
        bias_col = torch.ones((bsz, 1), device=dev, dtype=dtype)
        if self.n_spines > 0:
            if use_spines and z_re is not None and z_im is not None:
                spine_feats = torch.cat(
                    [z_re.reshape(bsz, -1), z_im.reshape(bsz, -1)], dim=1
                )
            else:
                spine_feats = torch.zeros((bsz, 2 * self.n_spines * self.d_in), device=dev, dtype=dtype)
            psi = torch.cat([x_norm, transient, spine_feats, s_feat, bias_col], dim=1)
        else:
            psi = torch.cat([x_norm, transient, s_feat, bias_col], dim=1)
        return x_norm, psi, s_raw

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        dt: float = 1.0,
        stateless_eval: bool = False,
    ) -> torch.Tensor:
        x_dev = x.to(device=self.W.device, dtype=self.W.dtype)
        if x_dev.ndim == 3:
            x_norm, psi, s_raw = self._condition_sequence(x_dev, dt=dt)
            h = self._compute_from_psi(x_norm, psi, s_raw, cache=not stateless_eval)
            if not stateless_eval:
                self._was_1d = False
            return h.clone()

        was_1d = x_dev.ndim == 1
        x_mat = x_dev.reshape(1, self.d_in) if was_1d else x_dev.reshape(-1, self.d_in)
        x_norm, psi, s_raw = self._condition_input(x_mat, dt=dt, stateless_eval=stateless_eval)
        h = self._compute_from_psi(x_norm, psi, s_raw, cache=not stateless_eval)
        if not stateless_eval:
            self._was_1d = was_1d
        return h[0].clone() if was_1d else h.clone()

    @torch.no_grad()
    def recompute_cached(self) -> torch.Tensor:
        """Re-evaluate layer output on cached presynaptic `psi` (for prospective settling)."""
        assert self._last_x_norm is not None and self._last_psi is not None and self._last_scale_raw is not None
        h = self._compute_from_psi(self._last_x_norm, self._last_psi, self._last_scale_raw, cache=True)
        return h[0].clone() if self._was_1d else h.clone()

    def _apical_to_branch_error(
        self,
        apical_signal: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Map top-down apical drive `(B, d_out)` to `(delta_soma, delta_branch_flat)` locally."""
        assert self._last_d_branch is not None
        assert self._last_dphi_branch is not None
        assert self._last_z_soma is not None
        assert self._last_dz_dv is not None
        assert self._last_lat_denom is not None

        a_mat = apical_signal.to(device=self.W.device, dtype=self.W.dtype)
        if a_mat.ndim == 1:
            a_mat = a_mat.reshape(1, self.d_out)

        if self.cfg.ablation.shuffle_apical and self.d_out > 1:
            perm = torch.randperm(self.d_out, generator=self._gen_shuf).to(a_mat.device)
            a_mat = a_mat[:, perm]

        # Undo divisive lateral competition derivative locally: O(d_out)
        c_lat = (
            0.0
            if (self.is_readout or self.cfg.ablation.ablate_lateral_competition or self.d_out <= 1)
            else float(self.cfg.lateral_strength)
        )
        if c_lat > 0.0:
            denom = self._last_lat_denom
            inv_sqrt = torch.rsqrt(denom)
            dot_az = (a_mat * self._last_z_soma).sum(dim=1, keepdim=True)
            d_loss_dz = a_mat * inv_sqrt - (c_lat / float(self.d_out)) * (dot_az * (inv_sqrt ** 3)) * self._last_z_soma
        else:
            d_loss_dz = a_mat

        delta_soma = d_loss_dz * self._last_dz_dv  # (B, d_out)

        if self.linear_readout:
            delta_branch_flat = delta_soma
        else:
            gamma_m = 0.0 if self.cfg.ablation.ablate_multiplicative else float(self.cfg.gamma_mul)
            d_b = self._last_d_branch
            dv_dd = torch.empty_like(d_b)
            dv_dd[:, :, 0::2] = 1.0 + gamma_m * d_b[:, :, 1::2]
            dv_dd[:, :, 1::2] = 1.0 + gamma_m * d_b[:, :, 0::2]
            delta_branch = delta_soma.unsqueeze(2) * dv_dd * self._last_dphi_branch
            delta_branch_flat = delta_branch.reshape(a_mat.shape[0], self.n_rows)

        return delta_soma, delta_branch_flat

    def _compute_local_gradients(
        self,
        delta_soma: torch.Tensor,
        delta_branch_flat: torch.Tensor,
        include_burst_oja: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute local forward & reciprocal Kolen-Pollack endpoint gradients."""
        assert self._last_psi is not None and self._last_x_norm is not None and self._last_d_branch is not None
        bsz = max(1, int(self._last_psi.shape[0]))
        psi = self._last_psi
        x_norm = self._last_x_norm

        g_err = (delta_branch_flat.T @ psi) / float(bsz)

        if include_burst_oja and (not self.linear_readout) and (not self.cfg.ablation.ablate_burst_oja) and self.cfg.eta_oja > 0.0:
            # Burst-gated Oja: local sharpening proportional to apical surprise |delta_branch|
            d_flat = self._last_d_branch.reshape(bsz, self.n_rows)
            burst_y = delta_branch_flat.abs() * d_flat
            hebb_pos = (burst_y.T @ psi) / float(bsz)
            hebb_norm = (burst_y * d_flat).mean(dim=0, keepdim=True).T * self.W
            g_oja = hebb_pos - hebb_norm
            g_w = g_err + float(self.cfg.eta_oja) * g_oja
        else:
            g_w = g_err

        g_w = g_w * self.topology.mask
        g_b = (x_norm.T @ delta_soma) / float(bsz)
        return g_w, g_b

    @torch.no_grad()
    def propagate_apical_only(self, apical_signal: torch.Tensor) -> torch.Tensor:
        """Compute apical signal for layer l-1 via reciprocal `B_fb` without mutating weights."""
        delta_soma, _ = self._apical_to_branch_error(apical_signal)
        apical_prev = delta_soma @ self.B_fb.T
        return apical_prev[0] if self._was_1d else apical_prev

    @torch.no_grad()
    def learn_local(
        self,
        apical_signal: torch.Tensor,
        eta_scale: float = 1.0,
        update_projector: bool = True,
    ) -> torch.Tensor:
        """Execute one strictly local PDNCv2 plasticity step and return apical drive for layer l-1."""
        assert self._last_psi is not None and self._last_scale_raw is not None
        delta_soma, delta_branch_flat = self._apical_to_branch_error(apical_signal)
        g_w, g_b = self._compute_local_gradients(delta_soma, delta_branch_flat, include_burst_oja=True)

        # 1. Project pure instantaneous local update FIRST via Block-OWM + MESU (fixes v1 drift!)
        abl_proj = self.cfg.ablation.ablate_orthogonal_projector
        g_proj = self.projector.project(g_w, ablate=abl_proj) * self.topology.mask

        # 1b. Subspace-preserving per-branch scalar RMS conditioning:
        # Scaling each branch row by a positive scalar strictly preserves (g_proj @ x_old == 0).
        self.opt_steps += 1
        b2 = float(self.cfg.beta_rms)
        bc2 = 1.0 - (b2 ** self.opt_steps)
        active_per_row = self.topology.mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        row_sq = (g_proj * g_proj).sum(dim=1, keepdim=True) / active_per_row
        self.branch_rms.mul_(b2).add_(row_sq, alpha=1.0 - b2)
        g_cond = g_proj / (torch.sqrt(self.branch_rms / bc2) + float(self.cfg.eps_opt))

        # 2. Null-space-only weight decay: zero erosion along previously occupied task subspaces!
        if self.cfg.lambda_kp > 0.0:
            w_null = self.projector.project(self.W, ablate=abl_proj) * self.topology.mask
            step_w = g_cond - float(self.cfg.lambda_kp) * w_null
        else:
            step_w = g_cond

        # Elementwise clip preserves scale-independence across layer widths (avoids 1/sqrt(N) shrinkage)
        clip_v = float(self.cfg.grad_clip)
        if clip_v > 0.0:
            step_w = torch.clamp(step_w, -clip_v, clip_v)

        eff_eta = float(self.cfg.eta) * float(eta_scale)
        self.W.add_(step_w, alpha=eff_eta).mul_(self.topology.mask)

        # 3. Local adaptation of the single scalar log-scale gate (replaces 4 duplicate mini-nets!)
        if (
            self.idx_scale >= 0
            and (not self.cfg.ablation.ablate_scale_gate)
            and (not self.cfg.ablation.ablate_sensory_conditioning)
        ):
            g_s = torch.sigmoid(self.scale_gate_logit)
            w_scale = self.W[:, self.idx_scale]  # (n_rows,)
            d_loss_dg = ((delta_branch_flat @ w_scale) * self._last_scale_raw.squeeze(1)).mean()
            d_logit = d_loss_dg * g_s * (1.0 - g_s)
            d_logit = torch.clamp(d_logit, -1.0, 1.0)
            self.scale_gate_logit.add_(d_logit, alpha=float(self.cfg.eta_scale_gate) * float(eta_scale))
            self.scale_gate_logit.clamp_(-6.0, 6.0)

        # 4. Symmetric endpoint Kolen-Pollack reciprocal feedback update
        if not self.cfg.ablation.ablate_kolen_pollack:
            eff_eta_fb = float(self.cfg.eta_fb) * float(eta_scale)
            col_sq = (g_b * g_b).mean(dim=0, keepdim=True)
            self.fb_rms.mul_(b2).add_(col_sq, alpha=1.0 - b2)
            g_b_cond = g_b / (torch.sqrt(self.fb_rms / bc2) + float(self.cfg.eps_opt))
            step_b = g_b_cond - float(self.cfg.lambda_kp) * self.B_fb
            if clip_v > 0.0:
                step_b = torch.clamp(step_b, -clip_v, clip_v)
            self.B_fb.add_(step_b, alpha=eff_eta_fb)

        # 5. Update Block-OWM projector with current presynaptic subspace
        if update_projector:
            self.projector.update(self._last_psi, ablate=abl_proj)

        # 6. Coordinate-free Correlation-Guided SET rewiring
        self.topology.observe_correlation(delta_branch_flat, self._last_psi)
        _, w_updated = self.topology.maybe_rewire(
            self.W,
            regrow_std=self.w_init_std * 0.25,
            ablate_rewiring=self.cfg.ablation.ablate_rewiring,
        )
        self.W.copy_(w_updated)

        apical_prev = delta_soma @ self.B_fb.T
        return apical_prev[0] if self._was_1d else apical_prev

    @torch.no_grad()
    def accumulate_gram(self, target: torch.Tensor) -> None:
        """Accumulate exact normal equations for checkpointed Gram-Cholesky readout."""
        if self.gram_head is None:
            raise RuntimeError("accumulate_gram requires linear_readout=True and use_gram_cholesky_readout=True")
        assert self._last_psi is not None
        t_mat = target.to(device=self.W.device, dtype=self.W.dtype)
        if t_mat.ndim == 1:
            t_mat = t_mat.reshape(1, self.d_out)
        self.gram_head.accumulate(self._last_psi, t_mat)

    @torch.no_grad()
    def solve_gram(self) -> None:
        """Solve accumulated normal equations into `W` via Cholesky factorization."""
        if self.gram_head is None:
            raise RuntimeError("solve_gram requires linear_readout=True and use_gram_cholesky_readout=True")
        if self.gram_head.dirty:
            self.W.copy_(self.gram_head.solve() * self.topology.mask)

    @torch.no_grad()
    def weight_mirror_step(
        self,
        batch_probes: int = 32,
        probe_std: float = 0.5,
        eta_wm: Optional[float] = None,
    ) -> float:
        """One strictly local antithetic Weight Mirror step aligning `B_fb` -> forward Jacobian^T.

        Never reads `W`: injects local zero-mean probes `+/- xi`, observes the
        layer's own output response `0.5 * (f(+xi) - f(-xi))`, and updates `B_fb`.
        """
        if self.cfg.ablation.ablate_weight_mirror or self.cfg.ablation.ablate_kolen_pollack:
            return self.alignment_cosine()

        dev = self.W.device
        dtype = self.W.dtype
        xi = (
            torch.randn((int(batch_probes), self.d_in), generator=self._gen_wm, dtype=dtype).to(dev)
            * float(probe_std)
        )
        # Stateless antithetic evaluation: even terms (bias, log-scale, quadratic products) cancel cleanly
        x_pos, psi_pos, s_pos = self._condition_input(xi, dt=1.0, stateless_eval=True)
        x_neg, psi_neg, s_neg = self._condition_input(-xi, dt=1.0, stateless_eval=True)
        h_pos = self._compute_from_psi(x_pos, psi_pos, s_pos, cache=False)
        h_neg = self._compute_from_psi(x_neg, psi_neg, s_neg, cache=False)

        delta_h = 0.5 * (h_pos - h_neg)
        # Estimate J^T = E[x_norm^T delta_h] / E[||x_norm||^2 / d_in]
        denom = float((x_pos * x_pos).mean().item()) + 1e-8
        j_est = (x_pos.T @ delta_h) / (float(batch_probes) * denom)

        step_rate = float(self.cfg.eta_wm if eta_wm is None else eta_wm)
        self.B_fb.mul_(1.0 - step_rate).add_(j_est, alpha=step_rate)
        return self.alignment_cosine()

    @torch.no_grad()
    def effective_input_jacobian(self) -> torch.Tensor:
        """Diagnostic-only analytical input-to-output Jacobian `(d_out, d_in)` around resting state.

        Never called inside forward or plasticity; used purely to measure
        feedback alignment cosine similarity `cos(B_fb, J^T)`.
        """
        # At resting zero input (psi = [0..0, bias=1]), u_0 = W[:, bias]
        u0 = self.W[:, self.idx_bias]
        w_x = self.W[:, : self.d_in]
        if self.n_spines > 0 and (not self.cfg.ablation.ablate_spine_bank):
            assert self.spine_taus is not None
            # Single-tick batch forward also activates spine_re_k = (1 - exp(-1/tau_k)) * x_norm
            r_k = torch.exp(-1.0 / self.spine_taus)
            one_minus_r = 1.0 - r_k
            w_eff = w_x.clone()
            spine_offset = 2 * self.d_in
            for k in range(self.n_spines):
                s_col = spine_offset + k * self.d_in
                w_eff = w_eff + one_minus_r[k] * self.W[:, s_col : s_col + self.d_in]
        else:
            w_eff = w_x

        if self.linear_readout:
            return w_eff

        d0, dphi0 = self._branch_activation(u0)
        d0_b = d0.reshape(self.d_out, self.n_branches)
        dphi0_b = dphi0.reshape(self.d_out, self.n_branches)
        gamma_m = 0.0 if self.cfg.ablation.ablate_multiplicative else float(self.cfg.gamma_mul)

        dv_dd = torch.empty_like(d0_b)
        dv_dd[:, 0::2] = 1.0 + gamma_m * d0_b[:, 1::2]
        dv_dd[:, 1::2] = 1.0 + gamma_m * d0_b[:, 0::2]

        branch_gain = (dv_dd * dphi0_b).reshape(self.n_rows, 1)
        j_v = (w_eff * branch_gain).reshape(self.d_out, self.n_branches, self.d_in).sum(dim=1)

        if self.is_readout:
            return j_v
        v0 = (d0_b[:, 0::2] + d0_b[:, 1::2] + gamma_m * d0_b[:, 0::2] * d0_b[:, 1::2]).sum(dim=1)
        z0 = torch.tanh(v0)
        dz_dv0 = (1.0 - z0 * z0).unsqueeze(1)
        return j_v * dz_dv0

    @torch.no_grad()
    def alignment_cosine(self) -> float:
        """Cosine similarity between reciprocal feedback `B_fb` and forward `J^T`."""
        j_t = self.effective_input_jacobian().T
        num = float((self.B_fb * j_t).sum().item())
        den = float(torch.linalg.norm(self.B_fb).item() * torch.linalg.norm(j_t).item()) + 1e-12
        return num / den

    @torch.no_grad()
    def accumulate_eligibility(self, apical_sensitivity: torch.Tensor) -> torch.Tensor:
        """Update local TD(lambda) eligibility traces and propagate sensitivity down via `B_fb`."""
        assert self._last_psi is not None and self._last_x_norm is not None
        delta_soma, delta_branch_flat = self._apical_to_branch_error(apical_sensitivity)
        inv_bsz = 1.0 / float(max(1, int(self._last_psi.shape[0])))

        if self.cfg.ablation.ablate_eligibility:
            torch.mm(delta_branch_flat.T, self._last_psi, out=self.elig_w)
            self.elig_w.mul_(inv_bsz)
            torch.mm(self._last_x_norm.T, delta_soma, out=self.elig_b)
            self.elig_b.mul_(inv_bsz)
        else:
            decay = float(self.cfg.gamma_elig) * float(self.cfg.lambda_elig)
            self.elig_w.mul_(decay).addmm_(delta_branch_flat.T, self._last_psi, alpha=inv_bsz)
            self.elig_b.mul_(decay).addmm_(self._last_x_norm.T, delta_soma, alpha=inv_bsz)

        apical_prev = delta_soma @ self.B_fb.T
        return apical_prev[0] if self._was_1d else apical_prev

    @torch.no_grad()
    def apply_rpe(
        self,
        rpe: float,
        consolidate: bool = True,
        eta_scale: float = 1.0,
        use_owm: bool = False,
    ) -> None:
        """Modulate eligibility traces by scalar TD error `rpe` (`O(1)` in trajectory length)."""
        rpe_f = float(rpe)
        self.accum_dw.add_(self.elig_w, alpha=rpe_f)
        self.accum_db.add_(self.elig_b, alpha=rpe_f)
        self.accum_steps += 1

        if not consolidate:
            return

        inv_n = 1.0 / float(max(1, self.accum_steps))
        g_w = self.accum_dw * inv_n * self.topology.mask
        g_b = self.accum_db * inv_n

        abl_proj = self.cfg.ablation.ablate_orthogonal_projector or (not use_owm)
        g_proj = self.projector.project(g_w, ablate=abl_proj) * self.topology.mask

        self.opt_steps += 1
        b1 = float(self.cfg.beta_mom)
        b2 = float(self.cfg.beta_rms)
        bc1 = 1.0 - (b1 ** self.opt_steps)
        bc2 = 1.0 - (b2 ** self.opt_steps)
        eps_o = float(self.cfg.eps_opt)

        if abl_proj:
            # Local per-synapse BONG (momentum + diagonal RMS): prevents dense features from starving sparse inputs
            self.syn_m_w.mul_(b1).add_(g_proj, alpha=1.0 - b1)
            self.syn_v_w.mul_(b2).addcmul_(g_proj, g_proj, value=1.0 - b2)
            g_cond = (self.syn_m_w / bc1) / (torch.sqrt(self.syn_v_w / bc2) + eps_o)
        else:
            # Subspace-preserving per-branch scalar RMS when OWM projection is active
            active_per_row = self.topology.mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            row_sq = (g_proj * g_proj).sum(dim=1, keepdim=True) / active_per_row
            self.branch_rms.mul_(b2).add_(row_sq, alpha=1.0 - b2)
            g_cond = g_proj / (torch.sqrt(self.branch_rms / bc2) + eps_o)

        if self.cfg.lambda_kp > 0.0:
            w_null = self.projector.project(self.W, ablate=abl_proj) * self.topology.mask
            step_w = g_cond - float(self.cfg.lambda_kp) * w_null
        else:
            step_w = g_cond

        clip_v = float(self.cfg.grad_clip)
        if clip_v > 0.0:
            step_w = torch.clamp(step_w, -clip_v, clip_v)

        eff_eta = float(self.cfg.eta) * float(eta_scale)
        self.W.add_(step_w, alpha=eff_eta).mul_(self.topology.mask)

        if not self.cfg.ablation.ablate_kolen_pollack:
            if abl_proj:
                self.syn_m_b.mul_(b1).add_(g_b, alpha=1.0 - b1)
                self.syn_v_b.mul_(b2).addcmul_(g_b, g_b, value=1.0 - b2)
                g_b_cond = (self.syn_m_b / bc1) / (torch.sqrt(self.syn_v_b / bc2) + eps_o)
            else:
                col_sq = (g_b * g_b).mean(dim=0, keepdim=True)
                self.fb_rms.mul_(b2).add_(col_sq, alpha=1.0 - b2)
                g_b_cond = g_b / (torch.sqrt(self.fb_rms / bc2) + eps_o)
            step_b = g_b_cond - float(self.cfg.lambda_kp) * self.B_fb
            if clip_v > 0.0:
                step_b = torch.clamp(step_b, -clip_v, clip_v)
            self.B_fb.add_(step_b, alpha=float(self.cfg.eta_fb) * float(eta_scale))

        if use_owm and self._last_psi is not None:
            self.projector.update(self._last_psi, ablate=abl_proj)

        # Full-trajectory TD-modulated correlation-guided SET rewiring (uses unmasked accum_dw across all frames)
        if self.topology.is_sparse:
            self.topology.observe_local_activity((self.accum_dw * inv_n).abs())
            _, w_updated = self.topology.maybe_rewire(
                self.W,
                regrow_std=self.w_init_std * 0.25,
                ablate_rewiring=self.cfg.ablation.ablate_rewiring,
            )
            self.W.copy_(w_updated)

        self.accum_dw.zero_()
        self.accum_db.zero_()
        self.accum_steps = 0

    @torch.no_grad()
    def diagnostics(self) -> Dict[str, float]:
        return {
            "alignment_cosine": self.alignment_cosine(),
            "scale_gate": float(self._scale_gate_value().item()),
            "active_synapses": float(self.topology.active_synapse_count()),
            "rewire_events": float(self.topology.rewire_events),
            "projector_bytes": float(self.projector.memory_bytes()),
        }
