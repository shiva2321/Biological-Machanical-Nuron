"""Boids-like strictly local, backpropagation-free learning algorithms.

Implements four predefined local-rule neuron learning engines inspired by
Reynolds' Boids, computational neuroscience, and developmental psychology
(see `docs/RESEARCH_EMERGENT_LOCAL_LEARNING.md`), running identically on:

1. `RegularPointSubstrate`: standard point neurons (`y = tanh(psi @ W^T)`).
2. `DMCNv2DendriticSubstrate`: stateful multi-compartment dendritic neurons
   built directly on `UnifiedDendriticLayer` (causal RMS conditioning,
   complex oscillatory spines, paired `dCaAP` + multiplicative branches,
   and divisive lateral competition).

All four algorithms enforce strict locality:
- Zero `.backward()` and zero autograd graphs (`requires_grad=False`).
- Zero weight transport (no `W^T` backward pass across layers).
- Every weight update uses strictly local presynaptic, postsynaptic/dendritic,
  or single-scalar broadcast neuromodulator signals.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn

from .config import DMCNv2Ablation, UnifiedDMCNv2Config
from .neuron import UnifiedDendriticLayer


@dataclass
class BoidsLocalConfig:
    """Configuration for Boids-like local neuron learning rules."""

    # Substrate selector: "regular" or "dmcn_v2"
    substrate: str = "regular"
    # DMCNv2 biophysical knobs (ignored for "regular" substrate)
    n_branches: int = 2
    n_spine_scales: int = 0
    dcaap_mix: float = 0.25
    gamma_mul: float = 0.5
    lateral_strength: float = 0.15
    ablate_dcaap: bool = False
    ablate_multiplicative: bool = False
    ablate_spine_bank: bool = False
    ablate_sensory_conditioning: bool = False

    # Common local plasticity / homeostasis knobs
    lr: float = 0.03
    weight_norm_cap: float = 3.0
    sep_strength: float = 0.15
    homeo_rate: float = 0.02

    # Boids-3 (SoftHebb + separation + homeostasis)
    boids3_temp: float = 2.0

    # PredBoids-4 (local predictive coding)
    pred_settle_steps: int = 4
    pred_settle_lr: float = 0.25
    pred_sparsity: float = 0.05
    pred_lr_gen: float = 0.03

    # NeuroBoids-4 (babbling + BTSP eligibility + scalar neuromodulator)
    babble_std: float = 0.15
    elig_decay: float = 0.70
    rpe_ema: float = 0.05

    # ContrastBoids-4 (Wake-Sleep / Forward-Forward local goodness)
    contrast_theta_init: float = 0.35
    contrast_theta_rate: float = 0.02

    # HybridBioBoids-5 (Unified Predictive + Dual-Scalar DA/NE Neuromodulated Boids)
    ne_gain: float = 2.5
    ne_max: float = 4.0
    ne_ema: float = 0.08
    pred_aux_weight: float = 0.15
    ablate_ne_surprise: bool = False
    ablate_predictive_term: bool = False
    ablate_da_modulation: bool = False

    # BioBoids-v3 (Local Metaplasticity + Decoupled NE Reset Reflex + Mushroom-Spine Consolidation)
    meta_beta1: float = 0.85          # local synaptic momentum (CaMKII trace smoothing)
    meta_beta2: float = 0.99          # local synaptic RMS variance normalization
    meta_eps: float = 1e-4
    ne_reset_thresh: float = 2.2      # causal surprise ratio triggering phasic NE reset reflex
    ne_reset_streak: int = 2          # consecutive high-surprise steps before reflex fires
    ne_rebabble_steps: int = 16       # duration of brief full-range motor re-babble reflex
    ne_gen_decay: float = 0.55        # fast reset decay on stale local predictive readout G_0
    ne_lr_cap: float = 1.25           # gentle cap on regression LR boost (prevents Task 4 overshoot)
    consol_rate: float = 0.04         # local mushroom-spine importance accumulation rate
    consol_stiffness: float = 3.0     # plasticity stiffness per unit local consolidation Omega_ij
    consol_anchor_pull: float = 0.02  # gentle local spring toward consolidated anchor weight
    ablate_metaplasticity: bool = False
    ablate_ne_reset: bool = False
    ablate_consolidation: bool = False

    # BioBoids-v4 (Row-Wise Dendritic Metaplasticity + Efference-Normalized NE Reset)
    row_wise_rms: bool = True         # row-mean RMS preserves within-branch weight ratios
    efference_norm_floor: float = 0.30  # normalizes surprise by |body_state| + floor
    ablate_efference_norm: bool = False

    # BioBoids-v5 (CaMKII Coherence-Gated Metaplasticity + Absolute-Floored NE Reset)
    camkii_power: float = 1.0         # exponent p on local synaptic SNR gate c_ij = |m| / sqrt(v)
    ne_min_abs_surprise: float = 0.35  # minimum absolute efference mismatch to fire reset reflex
    ablate_camkii_gate: bool = False
    ablate_ne_abs_floor: bool = False

    # BioBoids-v6 (Floor-Bounded CaMKII Momentum + Surprise-Gated Dynamic Neuron Recruitment)
    meta_floor_alpha: float = 0.50    # physiological variance floor = alpha * RMS(sqrt(v_hat))
    spawn_init_frac: float = 0.34     # initial active fraction of hidden neuron pool
    spawn_step_frac: float = 0.33     # fraction recruited per genuine disequilibrium event
    spawn_surprise_margin: float = 0.45  # loss jump above converged best_loss to trigger spawn
    spawn_mastery_thresh: float = 0.65   # best_loss must drop below this (blocks white-noise FP!)
    spawn_cooldown_steps: int = 80    # minimum batch steps between recruitment events
    spawn_lock_omega: float = 25.0    # consolidation boost applied to mature cohort upon recruitment
    ablate_dynamic_spawning: bool = False
    ablate_floor_momentum: bool = False

    # BioBoids-v7 (Pure CaMKII Momentum — zero 1/sqrt(v) division — + Unified 5-Rule Law)
    camkii_momentum: float = 0.85     # pure local synaptic trace smoothing (no variance division!)
    ablate_momentum: bool = False

    # BioBoids-Final (v8 paper-ready unified class: clean step_mode="raw"|"adam" + SNR^2 consolidation)
    step_mode: str = "raw"            # "raw" (sparse-vision optimal) or "adam" (distractor-equalized)

    seed: int = 42


class RegularPointSubstrate(nn.Module):
    """Standard point-neuron layer (`requires_grad=False`) with local cache."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        seed: int = 42,
        lateral_strength: float = 0.0,
        is_readout: bool = False,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.n_branches = 1
        self.n_rows = self.d_out
        self.d_psi = self.d_in + 1  # [x, bias=1]
        self.lateral_strength = float(lateral_strength)
        self.is_readout = bool(is_readout)

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        scale = 0.8 / math.sqrt(float(max(1, self.d_in)))
        w = torch.randn((self.n_rows, self.d_psi), generator=gen, dtype=dtype) * scale
        w[:, -1] = 0.0
        self.register_buffer("W", w.to(device=device))
        self.register_buffer("homeo_bias", torch.zeros(self.n_rows, device=device, dtype=dtype))

        self._last_psi: Optional[torch.Tensor] = None
        self._last_u: Optional[torch.Tensor] = None
        self._last_y: Optional[torch.Tensor] = None
        self._last_dy_du: Optional[torch.Tensor] = None

    @torch.no_grad()
    def reset_temporal_state(self) -> None:
        self._last_psi = None
        self._last_u = None
        self._last_y = None
        self._last_dy_du = None

    @torch.no_grad()
    def extract_psi(self, x: torch.Tensor, dt: float = 1.0, stateless_eval: bool = False) -> torch.Tensor:
        x_dev = x.to(device=self.W.device, dtype=self.W.dtype)
        x_mat = x_dev.reshape(1, self.d_in) if x_dev.ndim == 1 else x_dev.reshape(-1, self.d_in)
        ones = torch.ones((x_mat.shape[0], 1), device=self.W.device, dtype=self.W.dtype)
        return torch.cat([x_mat, ones], dim=1)

    @torch.no_grad()
    def forward_from_psi(
        self,
        psi: torch.Tensor,
        noise_u: Optional[torch.Tensor] = None,
        cache: bool = True,
    ) -> torch.Tensor:
        u = psi @ self.W.T + self.homeo_bias.unsqueeze(0)
        if noise_u is not None:
            u = u + noise_u
        if self.is_readout:
            y = u
            dy_du = torch.ones_like(u)
        else:
            z = torch.tanh(u)
            dz = 1.0 - z * z
            if self.lateral_strength > 0.0 and self.d_out > 1:
                denom = 1.0 + self.lateral_strength * (z * z).mean(dim=1, keepdim=True)
                inv_s = torch.rsqrt(denom)
                y = z * inv_s
                dy_du = dz * inv_s
            else:
                y = z
                dy_du = dz
        if cache:
            self._last_psi = psi
            self._last_u = u
            self._last_y = y
            self._last_dy_du = dy_du
        return y

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        dt: float = 1.0,
        stateless_eval: bool = False,
        noise_u: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        was_1d = x.ndim == 1
        psi = self.extract_psi(x, dt=dt, stateless_eval=stateless_eval)
        y = self.forward_from_psi(psi, noise_u=noise_u, cache=not stateless_eval)
        return y[0] if was_1d else y

    @torch.no_grad()
    def local_soma_to_row_drive(self, soma_drive: torch.Tensor) -> torch.Tensor:
        """Map strictly local somatic drive `(B, d_out)` to row pre-activation drive `(B, n_rows)`."""
        assert self._last_dy_du is not None
        return soma_drive * self._last_dy_du

    @torch.no_grad()
    def regulate_weights(self, max_norm: float) -> None:
        """Homeostatic per-neuron weight norm regulation (excludes bias column)."""
        if max_norm <= 0.0:
            return
        w_feat = self.W[:, :-1]
        norms = torch.linalg.norm(w_feat, dim=1, keepdim=True).clamp(min=1e-8)
        scale = torch.clamp(max_norm / norms, max=1.0)
        self.W[:, :-1].mul_(scale)


class DMCNv2DendriticSubstrate(nn.Module):
    """Stateful dendritic neuron substrate wrapping `UnifiedDendriticLayer`."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        cfg: BoidsLocalConfig,
        layer_seed_offset: int = 0,
        is_readout: bool = False,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.is_readout = bool(is_readout)

        dmcn_cfg = UnifiedDMCNv2Config(
            n_branches=int(cfg.n_branches),
            n_spine_scales=int(cfg.n_spine_scales),
            dcaap_mix=float(cfg.dcaap_mix),
            gamma_mul=float(cfg.gamma_mul),
            lateral_strength=float(cfg.lateral_strength),
            connectivity_density=1.0,  # dense for parameter-fair comparisons on compact layers
            sparse_threshold=10**9,
            seed=int(cfg.seed),
            ablation=DMCNv2Ablation(
                ablate_dcaap=bool(cfg.ablate_dcaap),
                ablate_multiplicative=bool(cfg.ablate_multiplicative),
                ablate_spine_bank=bool(cfg.ablate_spine_bank),
                ablate_sensory_conditioning=bool(cfg.ablate_sensory_conditioning),
            ),
        )
        self.core = UnifiedDendriticLayer(
            d_in=self.d_in,
            d_out=self.d_out,
            cfg=dmcn_cfg,
            is_readout=self.is_readout,
            linear_readout=self.is_readout,
            layer_seed_offset=layer_seed_offset,
            device=device,
            dtype=dtype,
        )
        self.n_branches = self.core.n_branches
        self.n_rows = self.core.n_rows
        self.d_psi = self.core.d_psi
        self.register_buffer("homeo_bias", torch.zeros(self.n_rows, device=device, dtype=dtype))

        self._last_psi: Optional[torch.Tensor] = None
        self._last_u: Optional[torch.Tensor] = None
        self._last_y: Optional[torch.Tensor] = None
        self._last_d_branch: Optional[torch.Tensor] = None
        self._last_dphi_branch: Optional[torch.Tensor] = None
        self._last_dz_dv: Optional[torch.Tensor] = None
        self._last_inv_lat: Optional[torch.Tensor] = None

    @property
    def W(self) -> torch.Tensor:
        return self.core.W

    @torch.no_grad()
    def reset_temporal_state(self) -> None:
        self.core.reset_temporal_state()

    @torch.no_grad()
    def extract_psi(self, x: torch.Tensor, dt: float = 1.0, stateless_eval: bool = False) -> torch.Tensor:
        x_dev = x.to(device=self.core.W.device, dtype=self.core.W.dtype)
        x_mat = x_dev.reshape(1, self.d_in) if x_dev.ndim == 1 else x_dev.reshape(-1, self.d_in)
        _, psi, _ = self.core._condition_input(x_mat, dt=dt, stateless_eval=stateless_eval)
        return psi

    @torch.no_grad()
    def forward_from_psi(
        self,
        psi: torch.Tensor,
        noise_u: Optional[torch.Tensor] = None,
        cache: bool = True,
    ) -> torch.Tensor:
        bsz = int(psi.shape[0])
        u_flat = psi @ self.core.W.T + self.homeo_bias.unsqueeze(0)
        if noise_u is not None:
            u_flat = u_flat + noise_u

        if self.core.linear_readout:
            y = u_flat
            d_branch = u_flat.reshape(bsz, self.d_out, 1)
            dphi_branch = torch.ones_like(d_branch)
            dz_dv = torch.ones_like(y)
            inv_lat = torch.ones((bsz, 1), device=y.device, dtype=y.dtype)
        else:
            d_flat, dphi_flat = self.core._branch_activation(u_flat)
            d_branch = d_flat.reshape(bsz, self.d_out, self.n_branches)
            dphi_branch = dphi_flat.reshape(bsz, self.d_out, self.n_branches)

            d_even = d_branch[:, :, 0::2]
            d_odd = d_branch[:, :, 1::2]
            gamma_m = 0.0 if self.core.cfg.ablation.ablate_multiplicative else float(self.core.cfg.gamma_mul)
            v = (d_even + d_odd + gamma_m * (d_even * d_odd)).sum(dim=2)

            if self.is_readout:
                y = v
                dz_dv = torch.ones_like(v)
                inv_lat = torch.ones((bsz, 1), device=v.device, dtype=v.dtype)
            else:
                z = torch.tanh(v)
                dz_dv = 1.0 - z * z
                c_lat = float(self.core.cfg.lateral_strength) if self.d_out > 1 else 0.0
                if c_lat > 0.0:
                    denom = 1.0 + c_lat * (z * z).mean(dim=1, keepdim=True)
                    inv_lat = torch.rsqrt(denom)
                    y = z * inv_lat
                else:
                    inv_lat = torch.ones((bsz, 1), device=v.device, dtype=v.dtype)
                    y = z

        if cache:
            self._last_psi = psi
            self._last_u = u_flat
            self._last_y = y
            self._last_d_branch = d_branch
            self._last_dphi_branch = dphi_branch
            self._last_dz_dv = dz_dv
            self._last_inv_lat = inv_lat
        return y

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        dt: float = 1.0,
        stateless_eval: bool = False,
        noise_u: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        was_1d = x.ndim == 1
        psi = self.extract_psi(x, dt=dt, stateless_eval=stateless_eval)
        y = self.forward_from_psi(psi, noise_u=noise_u, cache=not stateless_eval)
        return y[0] if was_1d else y

    @torch.no_grad()
    def local_soma_to_row_drive(self, soma_drive: torch.Tensor) -> torch.Tensor:
        """Map strictly local somatic drive `(B, d_out)` into neuron-internal dendritic rows."""
        assert self._last_d_branch is not None
        assert self._last_dphi_branch is not None
        assert self._last_dz_dv is not None
        assert self._last_inv_lat is not None
        if self.core.linear_readout:
            return soma_drive
        delta_v = soma_drive * self._last_inv_lat * self._last_dz_dv
        gamma_m = 0.0 if self.core.cfg.ablation.ablate_multiplicative else float(self.core.cfg.gamma_mul)
        d_b = self._last_d_branch
        dv_dd = torch.empty_like(d_b)
        dv_dd[:, :, 0::2] = 1.0 + gamma_m * d_b[:, :, 1::2]
        dv_dd[:, :, 1::2] = 1.0 + gamma_m * d_b[:, :, 0::2]
        delta_branch = delta_v.unsqueeze(2) * dv_dd * self._last_dphi_branch
        return delta_branch.reshape(soma_drive.shape[0], self.n_rows)

    @torch.no_grad()
    def regulate_weights(self, max_norm: float) -> None:
        if max_norm <= 0.0:
            return
        w_feat = self.core.W[:, :-1]
        norms = torch.linalg.norm(w_feat, dim=1, keepdim=True).clamp(min=1e-8)
        scale = torch.clamp(max_norm / norms, max=1.0)
        self.core.W[:, :-1].mul_(scale)


def build_substrate_layer(
    d_in: int,
    d_out: int,
    cfg: BoidsLocalConfig,
    layer_idx: int = 0,
    is_readout: bool = False,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> RegularPointSubstrate | DMCNv2DendriticSubstrate:
    if cfg.substrate == "regular":
        return RegularPointSubstrate(
            d_in=d_in,
            d_out=d_out,
            seed=int(cfg.seed) + layer_idx * 1009,
            lateral_strength=float(cfg.lateral_strength) if not is_readout else 0.0,
            is_readout=is_readout,
            device=device,
            dtype=dtype,
        )
    if cfg.substrate == "dmcn_v2":
        return DMCNv2DendriticSubstrate(
            d_in=d_in,
            d_out=d_out,
            cfg=cfg,
            layer_seed_offset=layer_idx,
            is_readout=is_readout,
            device=device,
            dtype=dtype,
        )
    raise ValueError(f"Unknown substrate: {cfg.substrate}")


# =============================================================================
# Algorithm 1: Boids-3 (Pure Unsupervised Local Self-Organization)
# Rules: 1. Cohesion (SoftHebb)  2. Separation (Anti-Hebbian)  3. Homeostasis
# =============================================================================
class Boids3Learner(nn.Module):
    """Pure 3-rule unsupervised local learner (zero labels, zero feedback, zero reward)."""

    def __init__(
        self,
        dims: Sequence[int],
        cfg: BoidsLocalConfig,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.dims = [int(d) for d in dims]
        self.layers = nn.ModuleList(
            [
                build_substrate_layer(
                    self.dims[i], self.dims[i + 1], cfg, layer_idx=i, is_readout=False, device=device, dtype=dtype
                )
                for i in range(len(self.dims) - 1)
            ]
        )
        # Initialize row weights onto unit sphere for clean cosine competition
        for layer in self.layers:
            w_f = layer.W[:, :-1]
            norms = torch.linalg.norm(w_f, dim=1, keepdim=True).clamp(min=1e-6)
            layer.W[:, :-1].div_(norms)

    @torch.no_grad()
    def reset_state(self) -> None:
        for layer in self.layers:
            layer.reset_temporal_state()

    @torch.no_grad()
    def forward(self, x: torch.Tensor, dt: float = 1.0, stateless_eval: bool = True) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h, dt=dt, stateless_eval=stateless_eval)
        return h

    @torch.no_grad()
    def self_organize_step(self, x: torch.Tensor, dt: float = 1.0) -> Dict[str, float]:
        """Run one purely unsupervised 3-rule Boids step across all layers."""
        h = x
        mean_entropy = 0.0
        temp = float(self.cfg.boids3_temp)
        sep = float(self.cfg.sep_strength)
        lr = float(self.cfg.lr)
        h_rate = float(self.cfg.homeo_rate)

        for layer in self.layers:
            psi = layer.extract_psi(h, dt=dt, stateless_eval=False)
            y = layer.forward_from_psi(psi, cache=True)
            assert layer._last_u is not None
            u = layer._last_u  # (B, n_rows)
            bsz = max(1, int(psi.shape[0]))
            psi_feat = psi[:, :-1]  # exclude constant bias column from prototype attraction
            w_feat = layer.W[:, :-1]

            # Rule 1 (Cohesion): Soft-WTA responsibility draws winning neuron toward input
            p_win = torch.softmax(temp * u, dim=1)  # (B, n_rows)
            # Rule 2 (Separation): Broad runner-up competition gently repels non-winning overlap
            p_broad = torch.softmax(0.25 * temp * u, dim=1)
            p_repel = torch.clamp(p_broad - p_win, min=0.0)

            eff_p = p_win - sep * p_repel  # (B, n_rows)
            # Oja/SoftHebb bounded local update: eff_p * (psi_feat - u_feat * w_feat)
            u_feat = psi_feat @ w_feat.T  # (B, n_rows)
            hebb_pos = (eff_p.T @ psi_feat) / float(bsz)
            hebb_decay = ((eff_p * u_feat).mean(dim=0, keepdim=True).T) * w_feat
            dw = hebb_pos - hebb_decay

            w_feat.add_(dw, alpha=lr)

            # Rule 3 (Homeostasis): Sliding threshold keeps all neurons active + unit norm
            target_rate = 1.0 / float(layer.n_rows)
            mean_p = p_win.mean(dim=0)
            layer.homeo_bias.add_(target_rate - mean_p, alpha=h_rate)
            layer.homeo_bias.clamp_(-1.5, 1.5)

            norms = torch.linalg.norm(w_feat, dim=1, keepdim=True).clamp(min=1e-6)
            w_feat.div_(norms)

            ent = -(p_win * torch.log(p_win.clamp(min=1e-8))).sum(dim=1).mean().item()
            mean_entropy += ent / max(1, len(self.layers))
            h = y
        return {"competition_entropy": float(mean_entropy)}


# =============================================================================
# Algorithm 2: PredBoids-4 (Local Predictive-Coding Boids)
# Rules: 1. Local Prediction  2. Local Accommodation  3. Separation  4. Homeostasis
# =============================================================================
class PredBoids4Learner(nn.Module):
    """Strictly local predictive-coding Boids network (zero backprop)."""

    def __init__(
        self,
        dims: Sequence[int],
        cfg: BoidsLocalConfig,
        pred_dim_0: Optional[int] = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.dims = [int(d) for d in dims]
        self.layers = nn.ModuleList(
            [
                build_substrate_layer(
                    self.dims[i], self.dims[i + 1], cfg, layer_idx=i, is_readout=False, device=device, dtype=dtype
                )
                for i in range(len(self.dims) - 1)
            ]
        )
        # Local generative predictive weights G_l: predicts local target/input from h_l
        self.gen_weights = nn.ParameterList()
        for i, layer in enumerate(self.layers):
            gen = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + 5003 + i * 313)
            out_pred_dim = int(pred_dim_0) if (i == 0 and pred_dim_0 is not None) else layer.d_in
            g_mat = torch.randn((layer.d_out, out_pred_dim), generator=gen, dtype=dtype) * (
                0.5 / math.sqrt(float(max(1, layer.d_out)))
            )
            p = nn.Parameter(g_mat.to(device=device), requires_grad=False)
            self.gen_weights.append(p)

    @torch.no_grad()
    def predict_local_obs(
        self,
        x: torch.Tensor,
        dt: float = 1.0,
        stateless_eval: bool = True,
    ) -> torch.Tensor:
        """Causal single-pass prediction of layer-0's local observation BEFORE seeing target."""
        was_1d = x.ndim == 1
        x_mat = x.reshape(1, -1) if was_1d else x
        h0 = self.layers[0](x_mat, dt=dt, stateless_eval=stateless_eval)
        pred = h0 @ self.gen_weights[0]
        return pred[0] if was_1d else pred

    @torch.no_grad()
    def reset_state(self) -> None:
        for layer in self.layers:
            layer.reset_temporal_state()

    @torch.no_grad()
    def forward(self, x: torch.Tensor, dt: float = 1.0, stateless_eval: bool = True) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h, dt=dt, stateless_eval=stateless_eval)
        return h

    @torch.no_grad()
    def local_predict_and_accommodate(
        self,
        x: torch.Tensor,
        target_next: Optional[torch.Tensor] = None,
        dt: float = 1.0,
    ) -> Tuple[torch.Tensor, float]:
        """Settle each layer against its strictly local prediction error and update locally.

        If `target_next` is provided (shape matching `x`), layer 0 predicts `target_next`
        (temporal predictive coding); otherwise each layer predicts its immediate input.
        """
        h_in = x.reshape(1, -1) if x.ndim == 1 else x
        total_err = 0.0
        lr_w = float(self.cfg.lr)
        lr_g = float(self.cfg.pred_lr_gen)
        s_steps = int(self.cfg.pred_settle_steps)
        s_lr = float(self.cfg.pred_settle_lr)
        lam_sp = float(self.cfg.pred_sparsity)
        sep = float(self.cfg.sep_strength)

        for idx, (layer, g_mat) in enumerate(zip(self.layers, self.gen_weights)):
            psi = layer.extract_psi(h_in, dt=dt, stateless_eval=False)
            h0 = layer.forward_from_psi(psi, cache=True)  # (B, d_out)
            bsz = max(1, int(psi.shape[0]))

            # Local sensory target for this layer's prediction
            obs_local = (
                (target_next.reshape(bsz, -1).to(device=h0.device, dtype=h0.dtype))
                if (idx == 0 and target_next is not None)
                else h_in.to(device=h0.device, dtype=h0.dtype)
            )

            # Rule 1 & 2: Local settling to minimize local prediction error + sparsity
            h_star = h0.clone()
            for _ in range(s_steps):
                pred_obs = h_star @ g_mat  # (B, d_in)
                err_obs = obs_local - pred_obs
                # Rule 3: Lateral separation via soft decorrelation pressure
                if sep > 0.0 and h_star.shape[1] > 1 and bsz > 1:
                    corr = (h_star.T @ h_star) / float(bsz)
                    corr.fill_diagonal_(0.0)
                    sep_force = h_star @ corr
                else:
                    sep_force = 0.0
                dh = err_obs @ g_mat.T - lam_sp * h_star - sep * sep_force
                h_star = torch.tanh(h_star + s_lr * dh)

            pred_final = h_star @ g_mat
            err_final = obs_local - pred_final
            if idx == 0:
                total_err = float((err_final * err_final).mean().item())

            # Strictly local generative update (reduce local mismatch)
            dg = (h_star.T @ err_final) / float(bsz)
            g_mat.add_(dg, alpha=lr_g)

            # Strictly local forward alignment: align initial bottom-up h0 toward settled h_star
            soma_drive = h_star - h0
            row_drive = layer.local_soma_to_row_drive(soma_drive)
            dw = (row_drive.T @ psi) / float(bsz)
            layer.W.add_(dw, alpha=lr_w)

            # Rule 4: Homeostasis (norm bounds on forward & predictive weights)
            layer.regulate_weights(self.cfg.weight_norm_cap)
            g_norms = torch.linalg.norm(g_mat, dim=1, keepdim=True).clamp(min=1e-6)
            g_scale = torch.clamp(self.cfg.weight_norm_cap / g_norms, max=1.0)
            g_mat.mul_(g_scale)

            h_in = h_star

        return h_in, total_err


# =============================================================================
# Algorithm 3: NeuroBoids-4 (Developmental Baby-Loop: Babbling + BTSP + Scalar M(t))
# Rules: 1. Babbling  2. Local Eligibility  3. Single Scalar Neuromodulator  4. Homeostasis
# =============================================================================
class NeuroBoids4Learner(nn.Module):
    """Strictly local three-factor baby-loop learner driven by ONE global scalar M(t).

    Zero backprop, zero error vectors, zero feedback alignment matrix `B_fb`.
    """

    def __init__(
        self,
        dims: Sequence[int],
        cfg: BoidsLocalConfig,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.dims = [int(d) for d in dims]
        n_layers = len(self.dims) - 1
        self.layers = nn.ModuleList(
            [
                build_substrate_layer(
                    self.dims[i],
                    self.dims[i + 1],
                    cfg,
                    layer_idx=i,
                    is_readout=(i == n_layers - 1),
                    device=device,
                    dtype=dtype,
                )
                for i in range(n_layers)
            ]
        )
        # Local BTSP eligibility traces per layer
        self.elig_traces: List[torch.Tensor] = [
            torch.zeros_like(layer.W) for layer in self.layers
        ]
        self._gen_babble = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + 9901)
        self.reward_mean = 0.0
        self.reward_var = 1.0
        self.reward_count = 0

    @torch.no_grad()
    def reset_state(self) -> None:
        for layer in self.layers:
            layer.reset_temporal_state()
        for e in self.elig_traces:
            e.zero_()

    @torch.no_grad()
    def forward(self, x: torch.Tensor, dt: float = 1.0, stateless_eval: bool = True) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h, dt=dt, stateless_eval=stateless_eval)
        return h

    @torch.no_grad()
    def babble_step(
        self,
        x: torch.Tensor,
        dt: float = 1.0,
        babble_scale: float = 1.0,
    ) -> torch.Tensor:
        """Forward pass with local spontaneous neural babbling; updates local eligibility traces."""
        was_1d = x.ndim == 1
        h = x.reshape(1, -1) if was_1d else x
        sigma = float(self.cfg.babble_std) * float(babble_scale)
        decay = float(self.cfg.elig_decay)
        inv_var = 1.0 / max(1e-6, sigma * sigma)

        for idx, layer in enumerate(self.layers):
            psi = layer.extract_psi(h, dt=dt, stateless_eval=False)
            bsz = int(psi.shape[0])
            xi = (
                torch.randn((bsz, layer.n_rows), generator=self._gen_babble, dtype=psi.dtype)
                .to(device=psi.device)
                * sigma
            )
            h = layer.forward_from_psi(psi, noise_u=xi, cache=True)
            # Rule 2: Local eligibility trace e_ij(t) = decay * e_ij(t-1) + (xi_i / sigma^2) * psi_j
            inst_elig = (xi.T @ psi) * (inv_var / float(max(1, bsz)))
            self.elig_traces[idx].mul_(decay).add_(inst_elig)

        return h[0] if was_1d else h

    @torch.no_grad()
    def modulate_scalar(self, scalar_reward: float, use_baseline: bool = True) -> float:
        """Broadcast ONE scalar chemical neuromodulator M(t) identically to all synapses."""
        r = float(scalar_reward)
        if use_baseline:
            if self.reward_count >= 5:
                m_val = (r - self.reward_mean) / (math.sqrt(max(1e-6, self.reward_var)) + 1e-3)
            else:
                m_val = r - self.reward_mean
            alpha = float(self.cfg.rpe_ema)
            self.reward_count += 1
            diff = r - self.reward_mean
            self.reward_mean += alpha * diff
            self.reward_var = (1.0 - alpha) * self.reward_var + alpha * (diff * diff)
        else:
            m_val = r

        m_clip = max(-3.0, min(3.0, float(m_val)))
        lr = float(self.cfg.lr)

        for idx, layer in enumerate(self.layers):
            step = self.elig_traces[idx] * m_clip
            snorm = float(torch.linalg.norm(step).item())
            if snorm > 2.0:
                step = step * (2.0 / (snorm + 1e-12))
            layer.W.add_(step, alpha=lr)
            # Rule 4: Homeostasis
            layer.regulate_weights(self.cfg.weight_norm_cap)
        return m_clip

    @torch.no_grad()
    def antithetic_scalar_batch_step(
        self,
        x: torch.Tensor,
        score_fn,
        dt: float = 1.0,
    ) -> float:
        """Variance-reduced local babbling step for batch tasks: STILL uses ONLY 1 scalar per sample!

        For each layer, every neuron perturbs itself by `+xi` and `-xi` (local exploratory twin);
        the environment returns ONLY a scalar outcome `r+` and `r-` per sample (zero error vectors!).
        """
        bsz = int(x.shape[0])
        sigma = float(self.cfg.babble_std)
        inv_2sigma2 = 0.5 / max(1e-6, sigma * sigma)

        # Sample local per-neuron perturbations once
        noises: List[torch.Tensor] = []
        for layer in self.layers:
            xi = (
                torch.randn((bsz, layer.n_rows), generator=self._gen_babble, dtype=layer.W.dtype)
                .to(device=layer.W.device)
                * sigma
            )
            noises.append(xi)

        # Forward +xi and -xi (stateless on temporal state for i.i.d. batch)
        h_pos = x
        psi_pos_list: List[torch.Tensor] = []
        for layer, xi in zip(self.layers, noises):
            psi = layer.extract_psi(h_pos, dt=dt, stateless_eval=True)
            psi_pos_list.append(psi)
            h_pos = layer.forward_from_psi(psi, noise_u=xi, cache=False)

        h_neg = x
        psi_neg_list: List[torch.Tensor] = []
        for layer, xi in zip(self.layers, noises):
            psi = layer.extract_psi(h_neg, dt=dt, stateless_eval=True)
            psi_neg_list.append(psi)
            h_neg = layer.forward_from_psi(psi, noise_u=-xi, cache=False)

        # Environment returns strictly ONE scalar reward per sample
        r_pos = score_fn(h_pos)  # (B,)
        r_neg = score_fn(h_neg)  # (B,)
        m_scalar = (r_pos - r_neg).reshape(bsz, 1)  # (B, 1) scalar chemical difference

        lr = float(self.cfg.lr)
        for layer, xi, psi_p, psi_n in zip(self.layers, noises, psi_pos_list, psi_neg_list):
            psi_mid = 0.5 * (psi_p + psi_n)
            # Strictly local update: M_scalar * xi_i * psi_j
            dw = ((m_scalar * xi).T @ psi_mid) * (inv_2sigma2 / float(max(1, bsz)))
            dnorm = float(torch.linalg.norm(dw).item())
            if dnorm > 2.0:
                dw = dw * (2.0 / (dnorm + 1e-12))
            layer.W.add_(dw, alpha=lr)
            layer.regulate_weights(self.cfg.weight_norm_cap)

        return float(0.5 * (r_pos.mean().item() + r_neg.mean().item()))


# =============================================================================
# Algorithm 4: ContrastBoids-4 (Wake-Sleep / Forward-Forward Local Goodness)
# Rules: 1. Local Goodness  2. Wake vs Sleep Contrast  3. Separation  4. Homeostasis
# =============================================================================
class ContrastBoids4Learner(nn.Module):
    """Multi-layer Wake-Sleep / Forward-Forward local goodness learner (zero backprop)."""

    def __init__(
        self,
        dims: Sequence[int],
        cfg: BoidsLocalConfig,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.dims = [int(d) for d in dims]
        self.layers = nn.ModuleList(
            [
                build_substrate_layer(
                    self.dims[i], self.dims[i + 1], cfg, layer_idx=i, is_readout=False, device=device, dtype=dtype
                )
                for i in range(len(self.dims) - 1)
            ]
        )
        self.register_buffer(
            "thetas",
            torch.full((len(self.layers),), float(cfg.contrast_theta_init), device=device, dtype=dtype),
        )

    @torch.no_grad()
    def reset_state(self) -> None:
        for layer in self.layers:
            layer.reset_temporal_state()

    @staticmethod
    def _layer_norm_pass(h: torch.Tensor) -> torch.Tensor:
        """Pass only activity direction (unit RMS) to next layer so depth must learn new structure."""
        rms = torch.sqrt((h * h).mean(dim=1, keepdim=True) + 1e-6)
        return h / rms

    @torch.no_grad()
    def layer_goodness(self, x: torch.Tensor, dt: float = 1.0) -> torch.Tensor:
        """Compute total summed local goodness across all layers for each sample in `x`."""
        h = x.reshape(1, -1) if x.ndim == 1 else x
        total_g = torch.zeros(h.shape[0], device=self.thetas.device, dtype=self.thetas.dtype)
        for layer in self.layers:
            y = layer(h, dt=dt, stateless_eval=True)
            total_g = total_g + (y * y).mean(dim=1)
            h = self._layer_norm_pass(y)
        return total_g

    @torch.no_grad()
    def wake_sleep_step(
        self,
        x_pos: torch.Tensor,
        x_neg: torch.Tensor,
        dt: float = 1.0,
    ) -> Dict[str, float]:
        """One strictly local Wake (positive) vs. Sleep (negative) contrastive step per layer."""
        h_pos = x_pos
        h_neg = x_neg
        lr = float(self.cfg.lr)
        sep = float(self.cfg.sep_strength)
        th_rate = float(self.cfg.contrast_theta_rate)
        g_pos_acc = 0.0
        g_neg_acc = 0.0

        for idx, layer in enumerate(self.layers):
            bsz = max(1, int(h_pos.shape[0]))
            theta = self.thetas[idx]

            # Wake (Positive) local pass
            psi_p = layer.extract_psi(h_pos, dt=dt, stateless_eval=False)
            y_p = layer.forward_from_psi(psi_p, cache=True)
            g_p = (y_p * y_p).mean(dim=1)  # (B,)
            press_p = torch.sigmoid(theta - g_p).unsqueeze(1)  # push UP if below theta
            # Rule 3: Separation (decorrelate positive activations)
            if sep > 0.0 and y_p.shape[1] > 1 and bsz > 1:
                cp = (y_p.T @ y_p) / float(bsz)
                cp.fill_diagonal_(0.0)
                decorr_p = y_p @ cp
            else:
                decorr_p = 0.0
            soma_p = press_p * (2.0 / float(layer.d_out)) * y_p - sep * (decorr_p / float(layer.d_out))
            row_p = layer.local_soma_to_row_drive(soma_p)
            dw_p = (row_p.T @ psi_p) / float(bsz)

            # Sleep (Negative / Counterfactual) local pass
            psi_n = layer.extract_psi(h_neg, dt=dt, stateless_eval=False)
            y_n = layer.forward_from_psi(psi_n, cache=True)
            g_n = (y_n * y_n).mean(dim=1)  # (B,)
            press_n = torch.sigmoid(g_n - theta).unsqueeze(1)  # push DOWN if above theta
            soma_n = -press_n * (2.0 / float(layer.d_out)) * y_n
            row_n = layer.local_soma_to_row_drive(soma_n)
            dw_n = (row_n.T @ psi_n) / float(bsz)

            # Strictly local combined update
            dw = dw_p + dw_n
            dnorm = float(torch.linalg.norm(dw).item())
            if dnorm > 2.0:
                dw = dw * (2.0 / (dnorm + 1e-12))
            layer.W.add_(dw, alpha=lr)

            # Rule 4: Homeostasis (adaptive threshold & weight norm)
            mid_g = 0.5 * (g_p.mean() + g_n.mean())
            self.thetas[idx] = (1.0 - th_rate) * theta + th_rate * mid_g
            layer.regulate_weights(self.cfg.weight_norm_cap)

            g_pos_acc += float(g_p.mean().item())
            g_neg_acc += float(g_n.mean().item())

            # Pass normalized directions forward (no magnitude shortcut!)
            h_pos = self._layer_norm_pass(y_p.detach())
            h_neg = self._layer_norm_pass(y_n.detach())

        return {"g_pos": g_pos_acc, "g_neg": g_neg_acc, "margin": g_pos_acc - g_neg_acc}


class LocalDeltaReadout(nn.Module):
    """Strictly local single-layer linear delta-rule readout (zero backprop).

    Used identically across `Boids-3`, `PredBoids-4`, and `Untrained` feature controls
    to measure linear separability of self-organized representations.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        lr: float = 0.05,
        l2: float = 1e-4,
        seed: int = 42,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.lr = float(lr)
        self.l2 = float(l2)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        w = torch.randn((self.d_out, self.d_in + 1), generator=gen, dtype=dtype) * (
            0.1 / math.sqrt(float(max(1, self.d_in)))
        )
        w[:, -1] = 0.0
        self.register_buffer("W", w.to(device=device))

    @torch.no_grad()
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h_mat = h.reshape(1, -1) if h.ndim == 1 else h
        ones = torch.ones((h_mat.shape[0], 1), device=self.W.device, dtype=self.W.dtype)
        feat = torch.cat([h_mat.to(device=self.W.device, dtype=self.W.dtype), ones], dim=1)
        out = feat @ self.W.T
        return out[0] if h.ndim == 1 else out

    @torch.no_grad()
    def local_step(self, h: torch.Tensor, target: torch.Tensor) -> float:
        h_mat = h.reshape(1, -1) if h.ndim == 1 else h
        t_mat = target.reshape(h_mat.shape[0], self.d_out).to(device=self.W.device, dtype=self.W.dtype)
        ones = torch.ones((h_mat.shape[0], 1), device=self.W.device, dtype=self.W.dtype)
        feat = torch.cat([h_mat.to(device=self.W.device, dtype=self.W.dtype), ones], dim=1)
        pred = feat @ self.W.T
        err = t_mat - pred
        dw = (err.T @ feat) / float(max(1, h_mat.shape[0])) - self.l2 * self.W
        self.W.add_(dw, alpha=self.lr)
        return float((err * err).mean().item())


# =============================================================================
# Algorithm 5: HybridBioBoids-5 (Unified Local Predictive + Dual-Scalar DA/NE Boids)
# Rules: 1. Local Prediction  2. NE-Gated Babbling  3. Local Eligibility
#        4. Dual Scalar Broadcast (DA Valence + NE Surprise)  5. Separation & Homeostasis
# =============================================================================
class HybridBioBoids5Learner(nn.Module):
    """Unified strictly local learner combining local predictive coding with DA/NE scalar gating.

    Zero `.backward()`, zero autograd, zero weight transport across layers.
    - Dopamine scalar `M_DA`: task-outcome contrast gating local eligibility traces.
    - Noradrenaline scalar `M_NE`: local prediction surprise gating accommodation rate
      and exploratory babbling amplitude (high during disequilibrium/shocks, calm at mastery).
    """

    def __init__(
        self,
        dims: Sequence[int],
        cfg: BoidsLocalConfig,
        pred_dim_0: Optional[int] = None,
        is_classifier: bool = True,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.dims = [int(d) for d in dims]
        is_cls = bool(is_classifier)
        n_layers = len(self.dims) - 1
        self.layers = nn.ModuleList(
            [
                build_substrate_layer(
                    self.dims[i],
                    self.dims[i + 1],
                    cfg,
                    layer_idx=i,
                    is_readout=(is_cls and i == n_layers - 1),
                    device=device,
                    dtype=dtype,
                )
                for i in range(n_layers)
            ]
        )
        # Local generative predictive weights G_l for hidden/predictive layers
        self.n_pred_layers = max(1, n_layers - 1) if is_cls else n_layers
        self.gen_weights = nn.ParameterList()
        for i in range(self.n_pred_layers):
            layer = self.layers[i]
            gen = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + 6101 + i * 317)
            out_pred_dim = int(pred_dim_0) if (i == 0 and pred_dim_0 is not None) else layer.d_in
            g_mat = torch.randn((layer.d_out, out_pred_dim), generator=gen, dtype=dtype) * (
                0.5 / math.sqrt(float(max(1, layer.d_out)))
            )
            self.gen_weights.append(nn.Parameter(g_mat.to(device=device), requires_grad=False))

        self._gen_babble = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + 12347)
        self.surprise_ema = 0.0
        self.surprise_init = False
        self.reward_best_ema = -1.0
        self.reward_init = False

    @torch.no_grad()
    def reset_state(self) -> None:
        for layer in self.layers:
            layer.reset_temporal_state()
        self.surprise_ema = 0.0
        self.surprise_init = False
        self.reward_best_ema = -1.0
        self.reward_init = False

    @torch.no_grad()
    def forward(self, x: torch.Tensor, dt: float = 1.0, stateless_eval: bool = True) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h, dt=dt, stateless_eval=stateless_eval)
        return h

    @torch.no_grad()
    def predict_local_obs(
        self,
        x: torch.Tensor,
        dt: float = 1.0,
        stateless_eval: bool = True,
    ) -> torch.Tensor:
        """Causal single-pass prediction of layer-0's local observation BEFORE seeing target."""
        was_1d = x.ndim == 1
        x_mat = x.reshape(1, -1) if was_1d else x
        h0 = self.layers[0](x_mat, dt=dt, stateless_eval=stateless_eval)
        pred = h0 @ self.gen_weights[0]
        return pred[0] if was_1d else pred

    @torch.no_grad()
    def _update_ne_from_surprise(self, surprise_mag: float) -> float:
        """Compute strictly causal scalar Noradrenaline M_NE from prediction surprise."""
        if self.cfg.ablate_ne_surprise:
            return 1.0
        s = max(0.0, float(surprise_mag))
        if not self.surprise_init:
            self.surprise_ema = max(1e-4, s)
            self.surprise_init = True
            return 1.0
        # Compute ratio BEFORE updating EMA (strictly causal!)
        ratio = s / (self.surprise_ema + 1e-4)
        ne = 1.0 + float(self.cfg.ne_gain) * max(0.0, ratio - 1.15)
        ne = min(float(self.cfg.ne_max), max(1.0, ne))
        alpha = float(self.cfg.ne_ema)
        self.surprise_ema = (1.0 - alpha) * self.surprise_ema + alpha * s
        return ne

    @torch.no_grad()
    def online_predictive_step(
        self,
        x: torch.Tensor,
        target_next: torch.Tensor,
        dt: float = 1.0,
    ) -> Tuple[torch.Tensor, float, float]:
        """Online causal local predictive accommodation with Noradrenaline surprise gating."""
        h_in = x.reshape(1, -1) if x.ndim == 1 else x
        bsz = int(h_in.shape[0])
        targ0 = target_next.reshape(bsz, -1).to(device=self.layers[0].W.device, dtype=self.layers[0].W.dtype)

        # Measure strictly causal surprise BEFORE settling/updating
        pred0 = self.predict_local_obs(h_in, dt=dt, stateless_eval=True)
        err0 = targ0 - pred0
        surprise_mag = float(torch.sqrt((err0 * err0).mean() + 1e-12).item())
        ne = self._update_ne_from_surprise(surprise_mag)

        lr_w = float(self.cfg.lr) * ne
        lr_g = float(self.cfg.pred_lr_gen) * ne
        s_steps = int(self.cfg.pred_settle_steps)
        s_lr = float(self.cfg.pred_settle_lr)
        lam_sp = float(self.cfg.pred_sparsity)
        sep = float(self.cfg.sep_strength)

        for idx in range(self.n_pred_layers):
            layer = self.layers[idx]
            g_mat = self.gen_weights[idx]
            psi = layer.extract_psi(h_in, dt=dt, stateless_eval=False)
            h0 = layer.forward_from_psi(psi, cache=True)
            obs_local = targ0 if idx == 0 else h_in.to(device=h0.device, dtype=h0.dtype)

            h_star = h0.clone()
            for _ in range(s_steps):
                pred_obs = h_star @ g_mat
                err_obs = obs_local - pred_obs
                if sep > 0.0 and h_star.shape[1] > 1 and bsz > 1:
                    corr = (h_star.T @ h_star) / float(bsz)
                    corr.fill_diagonal_(0.0)
                    sep_force = h_star @ corr
                else:
                    sep_force = 0.0
                dh = err_obs @ g_mat.T - lam_sp * h_star - sep * sep_force
                h_star = torch.tanh(h_star + s_lr * dh)

            err_final = obs_local - (h_star @ g_mat)
            dg = (h_star.T @ err_final) / float(max(1, bsz))
            gnorm = float(torch.linalg.norm(dg).item())
            if gnorm > 2.0:
                dg = dg * (2.0 / (gnorm + 1e-12))
            g_mat.add_(dg, alpha=lr_g)

            if not self.cfg.ablate_predictive_term:
                soma_drive = h_star - h0
                row_drive = layer.local_soma_to_row_drive(soma_drive)
                dw = (row_drive.T @ psi) / float(max(1, bsz))
                dnorm = float(torch.linalg.norm(dw).item())
                if dnorm > 2.0:
                    dw = dw * (2.0 / (dnorm + 1e-12))
                layer.W.add_(dw, alpha=lr_w)

            layer.regulate_weights(self.cfg.weight_norm_cap)
            g_norms = torch.linalg.norm(g_mat, dim=1, keepdim=True).clamp(min=1e-6)
            g_mat.mul_(torch.clamp(self.cfg.weight_norm_cap / g_norms, max=1.0))
            h_in = h_star

        return pred0, float((err0 * err0).mean().item()), ne

    @torch.no_grad()
    def hybrid_scalar_batch_step(
        self,
        x: torch.Tensor,
        score_fn,
        dt: float = 1.0,
    ) -> Dict[str, float]:
        """Unified batch step combining local predictive coding (Rule 1) + NE-gated DA babbling (Rules 2-5)."""
        bsz = int(x.shape[0])

        # Compute NE-scaled exploration amplitude (calms down as scalar reward/confidence improves!)
        if self.cfg.ablate_ne_surprise or not self.reward_init:
            ne_scale = 1.0
        else:
            # Map negative log-likelihood reward in [-2.5, 0] smoothly to exploration factor [0.45, 1.35]
            uncertainty = max(0.0, min(2.5, -self.reward_best_ema))
            ne_scale = 0.45 + 0.45 * math.sqrt(uncertainty)

        # --- Part A: Gentle Local Predictive Self-Organization on Hidden Layers (Rule 1) ---
        pred_err_val = 0.0
        if (not self.cfg.ablate_predictive_term) and float(self.cfg.pred_aux_weight) > 0.0:
            h_in = x
            aux_w = float(self.cfg.pred_aux_weight)
            lr_p = float(self.cfg.lr) * aux_w
            lr_g = float(self.cfg.pred_lr_gen)
            for idx in range(self.n_pred_layers):
                layer = self.layers[idx]
                g_mat = self.gen_weights[idx]
                psi = layer.extract_psi(h_in, dt=dt, stateless_eval=True)
                h0 = layer.forward_from_psi(psi, cache=True)
                obs_loc = h_in.to(device=h0.device, dtype=h0.dtype)
                # 2-step local predictive settling
                h_star = h0.clone()
                for _ in range(2):
                    e_loc = obs_loc - (h_star @ g_mat)
                    h_star = torch.tanh(h_star + 0.2 * (e_loc @ g_mat.T - float(self.cfg.pred_sparsity) * h_star))
                e_fin = obs_loc - (h_star @ g_mat)
                if idx == 0:
                    pred_err_val = float((e_fin * e_fin).mean().item())
                g_mat.add_((h_star.T @ e_fin) / float(max(1, bsz)), alpha=lr_g)
                soma_d = h_star - h0
                row_d = layer.local_soma_to_row_drive(soma_d)
                dw_p = (row_d.T @ psi) / float(max(1, bsz))
                pnorm = float(torch.linalg.norm(dw_p).item())
                if pnorm > 1.0:
                    dw_p = dw_p * (1.0 / (pnorm + 1e-12))
                layer.W.add_(dw_p, alpha=lr_p)
                layer.regulate_weights(self.cfg.weight_norm_cap)
                g_norms = torch.linalg.norm(g_mat, dim=1, keepdim=True).clamp(min=1e-6)
                g_mat.mul_(torch.clamp(self.cfg.weight_norm_cap / g_norms, max=1.0))
                h_in = h_star

        # --- Part B: NE-Scaled Antithetic Local Babbling + Single Scalar DA Broadcast (Rules 2-5) ---
        mean_r = 0.0
        if not self.cfg.ablate_da_modulation:
            sigma = float(self.cfg.babble_std) * float(ne_scale)
            inv_2sigma2 = 0.5 / max(1e-6, sigma * sigma)

            noises: List[torch.Tensor] = []
            for layer in self.layers:
                xi = (
                    torch.randn((bsz, layer.n_rows), generator=self._gen_babble, dtype=layer.W.dtype)
                    .to(device=layer.W.device)
                    * sigma
                )
                noises.append(xi)

            h_pos = x
            psi_pos_list: List[torch.Tensor] = []
            for layer, xi in zip(self.layers, noises):
                psi = layer.extract_psi(h_pos, dt=dt, stateless_eval=True)
                psi_pos_list.append(psi)
                h_pos = layer.forward_from_psi(psi, noise_u=xi, cache=False)

            h_neg = x
            psi_neg_list: List[torch.Tensor] = []
            for layer, xi in zip(self.layers, noises):
                psi = layer.extract_psi(h_neg, dt=dt, stateless_eval=True)
                psi_neg_list.append(psi)
                h_neg = layer.forward_from_psi(psi, noise_u=-xi, cache=False)

            r_pos = score_fn(h_pos)
            r_neg = score_fn(h_neg)
            m_da = (r_pos - r_neg).reshape(bsz, 1)  # strictly ONE scalar per sample
            mean_r = float(0.5 * (r_pos.mean().item() + r_neg.mean().item()))

            if not self.reward_init:
                self.reward_best_ema = mean_r
                self.reward_init = True
            else:
                self.reward_best_ema = 0.92 * self.reward_best_ema + 0.08 * mean_r

            lr = float(self.cfg.lr)
            for layer, xi, psi_p, psi_n in zip(self.layers, noises, psi_pos_list, psi_neg_list):
                psi_mid = 0.5 * (psi_p + psi_n)
                dw = ((m_da * xi).T @ psi_mid) * (inv_2sigma2 / float(max(1, bsz)))
                dnorm = float(torch.linalg.norm(dw).item())
                if dnorm > 2.0:
                    dw = dw * (2.0 / (dnorm + 1e-12))
                layer.W.add_(dw, alpha=lr)
                layer.regulate_weights(self.cfg.weight_norm_cap)

        return {"reward": mean_r, "pred_mse": pred_err_val, "ne_scale": float(ne_scale)}


# =============================================================================
# Algorithm 6: BioBoids-v3 (Local Metaplasticity + Decoupled NE Reset + Consolidation)
# Improvements directly addressing measured v2 failure modes:
#   1. Per-synapse CaMKII momentum + homeostatic RMS scaling (cuts scalar cross-talk noise)
#   2. Decoupled Phasic NE Network-Reset Reflex (escapes wall-pinned inversion without LR spike)
#   3. Local Mushroom-Spine Consolidation Omega_ij (boundary-free continual learning resistance)
# =============================================================================
class BioBoidsV3Learner(nn.Module):
    """Strictly local v3 training algorithm (zero autograd, zero backprop, zero weight transport).

    Runs identically on `RegularPointSubstrate` and `DMCNv2DendriticSubstrate` without
    modifying neuron architecture code.
    """

    def __init__(
        self,
        dims: Sequence[int],
        cfg: BoidsLocalConfig,
        pred_dim_0: Optional[int] = None,
        is_classifier: bool = True,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.dims = [int(d) for d in dims]
        is_cls = bool(is_classifier)
        n_layers = len(self.dims) - 1
        self.layers = nn.ModuleList(
            [
                build_substrate_layer(
                    self.dims[i],
                    self.dims[i + 1],
                    cfg,
                    layer_idx=i,
                    is_readout=(is_cls and i == n_layers - 1),
                    device=device,
                    dtype=dtype,
                )
                for i in range(n_layers)
            ]
        )
        # Local generative predictive weights G_l
        self.n_pred_layers = max(1, n_layers - 1) if is_cls else n_layers
        self.gen_weights = nn.ParameterList()
        for i in range(self.n_pred_layers):
            layer = self.layers[i]
            gen = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + 7103 + i * 331)
            out_pred_dim = int(pred_dim_0) if (i == 0 and pred_dim_0 is not None) else layer.d_in
            g_mat = torch.randn((layer.d_out, out_pred_dim), generator=gen, dtype=dtype) * (
                0.5 / math.sqrt(float(max(1, layer.d_out)))
            )
            self.gen_weights.append(nn.Parameter(g_mat.to(device=device), requires_grad=False))

        # Per-synapse strictly local metaplasticity states (CaMKII momentum m, RMS v)
        self.meta_m: List[torch.Tensor] = [torch.zeros_like(l.W) for l in self.layers]
        self.meta_v: List[torch.Tensor] = [torch.zeros_like(l.W) for l in self.layers]
        self.meta_step: int = 0

        # Per-synapse strictly local mushroom-spine consolidation states (Omega, anchor)
        self.consol_omega: List[torch.Tensor] = [torch.zeros_like(l.W) for l in self.layers]
        self.consol_anchor: List[torch.Tensor] = [l.W.clone() for l in self.layers]

        self._gen_babble = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + 15101)
        self.surprise_ema = 0.0
        self.surprise_init = False
        self.surprise_streak = 0
        self.rebabble_remaining = 0
        self.reset_events = 0
        self.reward_ema = -1.0
        self.reward_init = False

    @torch.no_grad()
    def reset_state(self) -> None:
        for layer in self.layers:
            layer.reset_temporal_state()
        self.surprise_ema = 0.0
        self.surprise_init = False
        self.surprise_streak = 0
        self.rebabble_remaining = 0
        self.reset_events = 0
        self.reward_ema = -1.0
        self.reward_init = False

    @torch.no_grad()
    def forward(self, x: torch.Tensor, dt: float = 1.0, stateless_eval: bool = True) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h, dt=dt, stateless_eval=stateless_eval)
        return h

    @torch.no_grad()
    def predict_local_obs(
        self,
        x: torch.Tensor,
        dt: float = 1.0,
        stateless_eval: bool = True,
    ) -> torch.Tensor:
        was_1d = x.ndim == 1
        x_mat = x.reshape(1, -1) if was_1d else x
        h0 = self.layers[0](x_mat, dt=dt, stateless_eval=stateless_eval)
        pred = h0 @ self.gen_weights[0]
        return pred[0] if was_1d else pred

    @torch.no_grad()
    def _apply_local_synaptic_update(self, layer_idx: int, raw_grad: torch.Tensor, lr: float) -> None:
        """Apply strictly per-synapse metaplasticity + mushroom-spine consolidation to layer W."""
        layer = self.layers[layer_idx]
        if self.cfg.ablate_metaplasticity:
            step = raw_grad
            dnorm = float(torch.linalg.norm(step).item())
            if dnorm > 2.0:
                step = step * (2.0 / (dnorm + 1e-12))
            coh_signal = raw_grad * raw_grad
        else:
            b1 = float(self.cfg.meta_beta1)
            b2 = float(self.cfg.meta_beta2)
            eps = float(self.cfg.meta_eps)
            m = self.meta_m[layer_idx]
            v = self.meta_v[layer_idx]
            # Coherence between smoothed trace m and new local signal raw_grad (positive = consistent)
            coh_signal = torch.clamp(m * raw_grad, min=0.0)
            m.mul_(b1).add_(raw_grad, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(raw_grad, raw_grad, value=1.0 - b2)
            t = max(1, self.meta_step)
            m_hat = m / (1.0 - b1 ** t)
            v_hat = v / (1.0 - b2 ** t)
            step = m_hat / (torch.sqrt(v_hat) + eps)
            step = torch.clamp(step, -3.0, 3.0)

        if self.cfg.ablate_consolidation or float(self.cfg.consol_stiffness) <= 0.0:
            layer.W.add_(step, alpha=lr)
        else:
            omega = self.consol_omega[layer_idx]
            anchor = self.consol_anchor[layer_idx]
            stiff_term = float(self.cfg.consol_stiffness) * omega
            plasticity_gate = 1.0 / (1.0 + stiff_term)
            anchor_weight = stiff_term / (1.0 + stiff_term)
            pull = float(self.cfg.consol_anchor_pull) * anchor_weight * (layer.W - anchor)
            layer.W.add_(plasticity_gate * step - pull, alpha=lr)
            # Local online mushroom-spine consolidation (no task IDs, no replay!)
            omega.add_(coh_signal, alpha=float(self.cfg.consol_rate))
            omega.clamp_(max=50.0)
            anchor_lr = 0.04 / (1.0 + omega)
            anchor.add_(anchor_lr * (layer.W - anchor))

        layer.regulate_weights(self.cfg.weight_norm_cap)

    @torch.no_grad()
    def local_batch_step(
        self,
        x: torch.Tensor,
        score_fn,
        dt: float = 1.0,
    ) -> Dict[str, float]:
        """Strictly local training step: optional pred aux + NE-annealed scalar DA + metaplasticity."""
        bsz = int(x.shape[0])
        self.meta_step += 1

        # NE uncertainty-annealed babbling amplitude (calm near mastery, active when uncertain)
        if self.cfg.ablate_ne_surprise or not self.reward_init:
            ne_scale = 1.0
        else:
            uncertainty = max(0.0, min(2.5, -self.reward_ema))
            ne_scale = 0.45 + 0.45 * math.sqrt(uncertainty)

        # Optional gentle local predictive self-organization on hidden layers
        pred_err_val = 0.0
        if (not self.cfg.ablate_predictive_term) and float(self.cfg.pred_aux_weight) > 0.0:
            h_in = x
            aux_w = float(self.cfg.pred_aux_weight)
            lr_p = float(self.cfg.lr) * aux_w
            lr_g = float(self.cfg.pred_lr_gen)
            for idx in range(self.n_pred_layers):
                layer = self.layers[idx]
                g_mat = self.gen_weights[idx]
                psi = layer.extract_psi(h_in, dt=dt, stateless_eval=True)
                h0 = layer.forward_from_psi(psi, cache=True)
                obs_loc = h_in.to(device=h0.device, dtype=h0.dtype)
                h_star = h0.clone()
                for _ in range(2):
                    e_loc = obs_loc - (h_star @ g_mat)
                    h_star = torch.tanh(h_star + 0.2 * (e_loc @ g_mat.T - float(self.cfg.pred_sparsity) * h_star))
                e_fin = obs_loc - (h_star @ g_mat)
                if idx == 0:
                    pred_err_val = float((e_fin * e_fin).mean().item())
                g_mat.add_((h_star.T @ e_fin) / float(max(1, bsz)), alpha=lr_g)
                row_d = layer.local_soma_to_row_drive(h_star - h0)
                dw_p = (row_d.T @ psi) / float(max(1, bsz))
                pnorm = float(torch.linalg.norm(dw_p).item())
                if pnorm > 1.0:
                    dw_p = dw_p * (1.0 / (pnorm + 1e-12))
                layer.W.add_(dw_p, alpha=lr_p)
                layer.regulate_weights(self.cfg.weight_norm_cap)
                g_norms = torch.linalg.norm(g_mat, dim=1, keepdim=True).clamp(min=1e-6)
                g_mat.mul_(torch.clamp(self.cfg.weight_norm_cap / g_norms, max=1.0))
                h_in = h_star

        # Antithetic local babbling + SINGLE SCALAR Dopamine broadcast + local metaplasticity
        mean_r = 0.0
        if not self.cfg.ablate_da_modulation:
            sigma = float(self.cfg.babble_std) * float(ne_scale)
            inv_2sigma2 = 0.5 / max(1e-6, sigma * sigma)

            noises: List[torch.Tensor] = []
            for layer in self.layers:
                xi = (
                    torch.randn((bsz, layer.n_rows), generator=self._gen_babble, dtype=layer.W.dtype)
                    .to(device=layer.W.device)
                    * sigma
                )
                noises.append(xi)

            h_pos = x
            psi_pos_list: List[torch.Tensor] = []
            for layer, xi in zip(self.layers, noises):
                psi = layer.extract_psi(h_pos, dt=dt, stateless_eval=True)
                psi_pos_list.append(psi)
                h_pos = layer.forward_from_psi(psi, noise_u=xi, cache=False)

            h_neg = x
            psi_neg_list: List[torch.Tensor] = []
            for layer, xi in zip(self.layers, noises):
                psi = layer.extract_psi(h_neg, dt=dt, stateless_eval=True)
                psi_neg_list.append(psi)
                h_neg = layer.forward_from_psi(psi, noise_u=-xi, cache=False)

            r_pos = score_fn(h_pos)
            r_neg = score_fn(h_neg)
            m_da = (r_pos - r_neg).reshape(bsz, 1)  # strictly ONE scalar per sample
            mean_r = float(0.5 * (r_pos.mean().item() + r_neg.mean().item()))

            if not self.reward_init:
                self.reward_ema = mean_r
                self.reward_init = True
            else:
                self.reward_ema = 0.92 * self.reward_ema + 0.08 * mean_r

            lr = float(self.cfg.lr)
            for idx, (xi, psi_p, psi_n) in enumerate(zip(noises, psi_pos_list, psi_neg_list)):
                psi_mid = 0.5 * (psi_p + psi_n)
                raw_g = ((m_da * xi).T @ psi_mid) * (inv_2sigma2 / float(max(1, bsz)))
                self._apply_local_synaptic_update(idx, raw_g, lr=lr)

        return {"reward": mean_r, "pred_mse": pred_err_val, "ne_scale": float(ne_scale)}

    @torch.no_grad()
    def online_predictive_step(
        self,
        x: torch.Tensor,
        target_next: torch.Tensor,
        dt: float = 1.0,
        allow_reset_reflex: bool = True,
    ) -> Tuple[torch.Tensor, float, bool]:
        """Causal local predictive accommodation with decoupled phasic NE Network-Reset Reflex.

        Returns `(pred, mse, in_rebabble_reflex)`.
        """
        h_in = x.reshape(1, -1) if x.ndim == 1 else x
        bsz = int(h_in.shape[0])
        targ0 = target_next.reshape(bsz, -1).to(device=self.layers[0].W.device, dtype=self.layers[0].W.dtype)

        # 1. Causal surprise measurement BEFORE updating
        pred0 = self.predict_local_obs(h_in, dt=dt, stateless_eval=True)
        err0 = targ0 - pred0
        surprise_mag = float(torch.sqrt((err0 * err0).mean() + 1e-12).item())

        # 2. Decoupled Phasic NE Network-Reset Reflex (triggers re-babble, NOT 4x LR explosion!)
        lr_mult = 1.0
        if not self.cfg.ablate_ne_reset:
            if not self.surprise_init:
                self.surprise_ema = max(1e-4, surprise_mag)
                self.surprise_init = True
            else:
                ratio = surprise_mag / (self.surprise_ema + 1e-4)
                if self.rebabble_remaining > 0:
                    self.rebabble_remaining -= 1
                    lr_mult = float(self.cfg.ne_lr_cap)
                elif allow_reset_reflex and ratio > float(self.cfg.ne_reset_thresh):
                    self.surprise_streak += 1
                    if self.surprise_streak >= int(self.cfg.ne_reset_streak):
                        # Phasic LC-NE Network Reset: clear stale readout + trigger brief full re-babble
                        self.rebabble_remaining = int(self.cfg.ne_rebabble_steps)
                        self.surprise_streak = 0
                        self.reset_events += 1
                        self.gen_weights[0].mul_(float(self.cfg.ne_gen_decay))
                        self.surprise_ema = max(self.surprise_ema, 0.75 * surprise_mag)
                        lr_mult = float(self.cfg.ne_lr_cap)
                else:
                    self.surprise_streak = 0
                    # Gentle bounded modulation (never overshoots on 5x amplitude jumps!)
                    lr_mult = min(float(self.cfg.ne_lr_cap), 1.0 + 0.15 * max(0.0, ratio - 1.2))
                alpha = float(self.cfg.ne_ema)
                self.surprise_ema = (1.0 - alpha) * self.surprise_ema + alpha * surprise_mag

        lr_w = float(self.cfg.lr) * lr_mult
        lr_g = float(self.cfg.pred_lr_gen) * lr_mult
        self._run_predictive_settling_step(h_in, targ0, dt=dt, lr_w=lr_w, lr_g=lr_g)
        return pred0, float((err0 * err0).mean().item()), (self.rebabble_remaining > 0)

    @torch.no_grad()
    def _run_predictive_settling_step(
        self,
        h_in: torch.Tensor,
        targ0: torch.Tensor,
        dt: float,
        lr_w: float,
        lr_g: float,
    ) -> None:
        """Shared strictly local predictive settling & weight update across predictive layers."""
        bsz = int(h_in.shape[0])
        s_steps = int(self.cfg.pred_settle_steps)
        s_lr = float(self.cfg.pred_settle_lr)
        lam_sp = float(self.cfg.pred_sparsity)
        sep = float(self.cfg.sep_strength)

        for idx in range(self.n_pred_layers):
            layer = self.layers[idx]
            g_mat = self.gen_weights[idx]
            psi = layer.extract_psi(h_in, dt=dt, stateless_eval=False)
            h0 = layer.forward_from_psi(psi, cache=True)
            obs_local = targ0 if idx == 0 else h_in.to(device=h0.device, dtype=h0.dtype)

            h_star = h0.clone()
            for _ in range(s_steps):
                pred_obs = h_star @ g_mat
                err_obs = obs_local - pred_obs
                if sep > 0.0 and h_star.shape[1] > 1 and bsz > 1:
                    corr = (h_star.T @ h_star) / float(bsz)
                    corr.fill_diagonal_(0.0)
                    sep_force = h_star @ corr
                else:
                    sep_force = 0.0
                dh = err_obs @ g_mat.T - lam_sp * h_star - sep * sep_force
                h_star = torch.tanh(h_star + s_lr * dh)

            err_final = obs_local - (h_star @ g_mat)
            dg = (h_star.T @ err_final) / float(max(1, bsz))
            gnorm = float(torch.linalg.norm(dg).item())
            if gnorm > 2.0:
                dg = dg * (2.0 / (gnorm + 1e-12))
            g_mat.add_(dg, alpha=lr_g)

            if not self.cfg.ablate_predictive_term:
                row_drive = layer.local_soma_to_row_drive(h_star - h0)
                dw = (row_drive.T @ psi) / float(max(1, bsz))
                dnorm = float(torch.linalg.norm(dw).item())
                if dnorm > 2.0:
                    dw = dw * (2.0 / (dnorm + 1e-12))
                layer.W.add_(dw, alpha=lr_w)

            layer.regulate_weights(self.cfg.weight_norm_cap)
            g_norms = torch.linalg.norm(g_mat, dim=1, keepdim=True).clamp(min=1e-6)
            g_mat.mul_(torch.clamp(self.cfg.weight_norm_cap / g_norms, max=1.0))
            h_in = h_star


# =============================================================================
# Algorithm 7: BioBoids-v4 (Row-Wise Dendritic Metaplasticity + Efference NE Reset)
# Fixes the two exact failure modes measured in BioBoids-v3:
#   1. Row-wise RMS metaplasticity preserves within-branch dendritic ratios on deep nets.
#   2. Efference-copy normalized surprise prevents false-positive NE resets on target jumps.
# =============================================================================
class BioBoidsV4Learner(BioBoidsV3Learner):
    """Strictly local v4 training algorithm (zero autograd, zero backprop, zero weight transport)."""

    @torch.no_grad()
    def _apply_local_synaptic_update(self, layer_idx: int, raw_grad: torch.Tensor, lr: float) -> None:
        layer = self.layers[layer_idx]
        if self.cfg.ablate_metaplasticity:
            step = raw_grad
            dnorm = float(torch.linalg.norm(step).item())
            if dnorm > 2.0:
                step = step * (2.0 / (dnorm + 1e-12))
            coh_signal = raw_grad * raw_grad
        else:
            b1 = float(self.cfg.meta_beta1)
            b2 = float(self.cfg.meta_beta2)
            eps = float(self.cfg.meta_eps)
            m = self.meta_m[layer_idx]
            v = self.meta_v[layer_idx]
            coh_signal = torch.clamp(m * raw_grad, min=0.0)
            m.mul_(b1).add_(raw_grad, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(raw_grad, raw_grad, value=1.0 - b2)
            t = max(1, self.meta_step)
            m_hat = m / (1.0 - b1 ** t)
            v_hat = v / (1.0 - b2 ** t)
            if self.cfg.row_wise_rms:
                # Row-mean RMS: normalizes each neuron/dendritic branch uniformly,
                # preserving relative weight ratios across dCaAP/spine inputs!
                v_scale = v_hat.mean(dim=1, keepdim=True)
            else:
                v_scale = v_hat
            step = m_hat / (torch.sqrt(v_scale) + eps)
            step = torch.clamp(step, -3.0, 3.0)

        if self.cfg.ablate_consolidation or float(self.cfg.consol_stiffness) <= 0.0:
            layer.W.add_(step, alpha=lr)
        else:
            omega = self.consol_omega[layer_idx]
            anchor = self.consol_anchor[layer_idx]
            stiff_term = float(self.cfg.consol_stiffness) * omega
            plasticity_gate = 1.0 / (1.0 + stiff_term)
            anchor_weight = stiff_term / (1.0 + stiff_term)
            pull = float(self.cfg.consol_anchor_pull) * anchor_weight * (layer.W - anchor)
            layer.W.add_(plasticity_gate * step - pull, alpha=lr)
            omega.add_(coh_signal, alpha=float(self.cfg.consol_rate))
            omega.clamp_(max=50.0)
            anchor_lr = 0.04 / (1.0 + omega)
            anchor.add_(anchor_lr * (layer.W - anchor))

        layer.regulate_weights(self.cfg.weight_norm_cap)

    @torch.no_grad()
    def online_predictive_step(
        self,
        x: torch.Tensor,
        target_next: torch.Tensor,
        dt: float = 1.0,
        allow_reset_reflex: bool = True,
    ) -> Tuple[torch.Tensor, float, bool]:
        h_in = x.reshape(1, -1) if x.ndim == 1 else x
        bsz = int(h_in.shape[0])
        targ0 = target_next.reshape(bsz, -1).to(device=self.layers[0].W.device, dtype=self.layers[0].W.dtype)

        pred0 = self.predict_local_obs(h_in, dt=dt, stateless_eval=True)
        err0 = targ0 - pred0
        err_rms = float(torch.sqrt((err0 * err0).mean() + 1e-12).item())

        if self.cfg.ablate_efference_norm:
            surprise_mag = err_rms
        else:
            # Efference-copy normalized surprise: scales error by body-movement magnitude + floor
            targ_rms = float(torch.sqrt((targ0 * targ0).mean() + 1e-12).item())
            surprise_mag = err_rms / (targ_rms + float(self.cfg.efference_norm_floor))

        lr_mult = 1.0
        if not self.cfg.ablate_ne_reset:
            if not self.surprise_init:
                self.surprise_ema = max(0.05, surprise_mag)
                self.surprise_init = True
            else:
                ratio = surprise_mag / max(0.05, self.surprise_ema)
                if self.rebabble_remaining > 0:
                    self.rebabble_remaining -= 1
                    lr_mult = float(self.cfg.ne_lr_cap)
                elif allow_reset_reflex and ratio > float(self.cfg.ne_reset_thresh):
                    self.surprise_streak += 1
                    if self.surprise_streak >= int(self.cfg.ne_reset_streak):
                        self.rebabble_remaining = int(self.cfg.ne_rebabble_steps)
                        self.surprise_streak = 0
                        self.reset_events += 1
                        self.gen_weights[0].mul_(float(self.cfg.ne_gen_decay))
                        self.surprise_ema = max(self.surprise_ema, 0.75 * surprise_mag)
                        lr_mult = float(self.cfg.ne_lr_cap)
                else:
                    self.surprise_streak = 0
                    lr_mult = min(float(self.cfg.ne_lr_cap), 1.0 + 0.15 * max(0.0, ratio - 1.2))
                alpha = float(self.cfg.ne_ema)
                self.surprise_ema = (1.0 - alpha) * self.surprise_ema + alpha * surprise_mag

        lr_w = float(self.cfg.lr) * lr_mult
        lr_g = float(self.cfg.pred_lr_gen) * lr_mult
        self._run_predictive_settling_step(h_in, targ0, dt=dt, lr_w=lr_w, lr_g=lr_g)
        return pred0, float((err0 * err0).mean().item()), (self.rebabble_remaining > 0)

    @torch.no_grad()
    def _run_predictive_settling_step(
        self,
        h_in: torch.Tensor,
        targ0: torch.Tensor,
        dt: float,
        lr_w: float,
        lr_g: float,
    ) -> None:
        """Shared strictly local predictive settling & weight update across predictive layers."""
        bsz = int(h_in.shape[0])
        s_steps = int(self.cfg.pred_settle_steps)
        s_lr = float(self.cfg.pred_settle_lr)
        lam_sp = float(self.cfg.pred_sparsity)
        sep = float(self.cfg.sep_strength)

        for idx in range(self.n_pred_layers):
            layer = self.layers[idx]
            g_mat = self.gen_weights[idx]
            psi = layer.extract_psi(h_in, dt=dt, stateless_eval=False)
            h0 = layer.forward_from_psi(psi, cache=True)
            obs_local = targ0 if idx == 0 else h_in.to(device=h0.device, dtype=h0.dtype)

            h_star = h0.clone()
            for _ in range(s_steps):
                pred_obs = h_star @ g_mat
                err_obs = obs_local - pred_obs
                if sep > 0.0 and h_star.shape[1] > 1 and bsz > 1:
                    corr = (h_star.T @ h_star) / float(bsz)
                    corr.fill_diagonal_(0.0)
                    sep_force = h_star @ corr
                else:
                    sep_force = 0.0
                dh = err_obs @ g_mat.T - lam_sp * h_star - sep * sep_force
                h_star = torch.tanh(h_star + s_lr * dh)

            err_final = obs_local - (h_star @ g_mat)
            dg = (h_star.T @ err_final) / float(max(1, bsz))
            gnorm = float(torch.linalg.norm(dg).item())
            if gnorm > 2.0:
                dg = dg * (2.0 / (gnorm + 1e-12))
            g_mat.add_(dg, alpha=lr_g)

            if not self.cfg.ablate_predictive_term:
                row_drive = layer.local_soma_to_row_drive(h_star - h0)
                dw = (row_drive.T @ psi) / float(max(1, bsz))
                dnorm = float(torch.linalg.norm(dw).item())
                if dnorm > 2.0:
                    dw = dw * (2.0 / (dnorm + 1e-12))
                layer.W.add_(dw, alpha=lr_w)

            layer.regulate_weights(self.cfg.weight_norm_cap)
            g_norms = torch.linalg.norm(g_mat, dim=1, keepdim=True).clamp(min=1e-6)
            g_mat.mul_(torch.clamp(self.cfg.weight_norm_cap / g_norms, max=1.0))
            h_in = h_star




# =============================================================================
# Algorithm 8: BioBoids-v5 (CaMKII Coherence-Gated Metaplasticity + Floored NE Reset)
# Combines every proven gain from v1-v4 and fixes both remaining failure modes:
#   1. Per-synapse CaMKII Hill/Coherence Gate: step = c_ij^p * (m_hat / sqrt(v_hat))
#      -> Scale-invariant across 6x distractors AND suppresses cross-talk noise in deep/wide nets.
#   2. Absolute-Floored Efference-Copy NE Reset: requires BOTH ratio > thresh AND
#      surprise_mag > ne_min_abs_surprise -> zero false-positive pre-flip resets!
#   3. Coherence-Weighted Local Mushroom-Spine Consolidation: Omega_ij accrues via c_ij^2.
# =============================================================================
class BioBoidsV5Learner(BioBoidsV4Learner):
    """Strictly local v5 training algorithm (zero autograd, zero backprop, zero weight transport)."""

    @torch.no_grad()
    def _apply_local_synaptic_update(self, layer_idx: int, raw_grad: torch.Tensor, lr: float) -> None:
        layer = self.layers[layer_idx]
        if self.cfg.ablate_metaplasticity:
            step = raw_grad
            dnorm = float(torch.linalg.norm(step).item())
            if dnorm > 2.0:
                step = step * (2.0 / (dnorm + 1e-12))
            coh_signal = raw_grad * raw_grad
        else:
            b1 = float(self.cfg.meta_beta1)
            b2 = float(self.cfg.meta_beta2)
            eps = float(self.cfg.meta_eps)
            m = self.meta_m[layer_idx]
            v = self.meta_v[layer_idx]
            m.mul_(b1).add_(raw_grad, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(raw_grad, raw_grad, value=1.0 - b2)
            t = max(1, self.meta_step)
            m_hat = m / (1.0 - b1 ** t)
            v_hat = v / (1.0 - b2 ** t)
            rms = torch.sqrt(v_hat) + eps
            base_step = m_hat / rms  # per-synapse scale-invariant SNR direction in [-1, 1]
            coherence = torch.clamp(base_step.abs(), 0.0, 1.0)
            if self.cfg.ablate_camkii_gate or float(self.cfg.camkii_power) <= 0.0:
                step = base_step
            else:
                step = base_step * torch.pow(coherence, float(self.cfg.camkii_power))
            step = torch.clamp(step, -3.0, 3.0)
            coh_signal = coherence * coherence

        if self.cfg.ablate_consolidation or float(self.cfg.consol_stiffness) <= 0.0:
            layer.W.add_(step, alpha=lr)
        else:
            omega = self.consol_omega[layer_idx]
            anchor = self.consol_anchor[layer_idx]
            stiff_term = float(self.cfg.consol_stiffness) * omega
            plasticity_gate = 1.0 / (1.0 + stiff_term)
            anchor_weight = stiff_term / (1.0 + stiff_term)
            pull = float(self.cfg.consol_anchor_pull) * anchor_weight * (layer.W - anchor)
            layer.W.add_(plasticity_gate * step - pull, alpha=lr)
            omega.add_(coh_signal, alpha=float(self.cfg.consol_rate))
            omega.clamp_(max=50.0)
            anchor_lr = 0.04 / (1.0 + omega)
            anchor.add_(anchor_lr * (layer.W - anchor))

        layer.regulate_weights(self.cfg.weight_norm_cap)

    @torch.no_grad()
    def online_predictive_step(
        self,
        x: torch.Tensor,
        target_next: torch.Tensor,
        dt: float = 1.0,
        allow_reset_reflex: bool = True,
    ) -> Tuple[torch.Tensor, float, bool]:
        h_in = x.reshape(1, -1) if x.ndim == 1 else x
        bsz = int(h_in.shape[0])
        targ0 = target_next.reshape(bsz, -1).to(device=self.layers[0].W.device, dtype=self.layers[0].W.dtype)

        pred0 = self.predict_local_obs(h_in, dt=dt, stateless_eval=True)
        err0 = targ0 - pred0
        err_rms = float(torch.sqrt((err0 * err0).mean() + 1e-12).item())

        if self.cfg.ablate_efference_norm:
            surprise_mag = err_rms
        else:
            targ_rms = float(torch.sqrt((targ0 * targ0).mean() + 1e-12).item())
            surprise_mag = err_rms / (targ_rms + float(self.cfg.efference_norm_floor))

        min_abs = 0.0 if self.cfg.ablate_ne_abs_floor else float(self.cfg.ne_min_abs_surprise)
        lr_mult = 1.0
        if not self.cfg.ablate_ne_reset:
            if not self.surprise_init:
                self.surprise_ema = max(0.05, surprise_mag)
                self.surprise_init = True
            else:
                ratio = surprise_mag / max(0.05, self.surprise_ema)
                if self.rebabble_remaining > 0:
                    self.rebabble_remaining -= 1
                    lr_mult = float(self.cfg.ne_lr_cap)
                elif allow_reset_reflex and ratio > float(self.cfg.ne_reset_thresh) and surprise_mag > min_abs:
                    self.surprise_streak += 1
                    if self.surprise_streak >= int(self.cfg.ne_reset_streak):
                        self.rebabble_remaining = int(self.cfg.ne_rebabble_steps)
                        self.surprise_streak = 0
                        self.reset_events += 1
                        self.gen_weights[0].mul_(float(self.cfg.ne_gen_decay))
                        self.surprise_ema = max(self.surprise_ema, 0.75 * surprise_mag)
                        lr_mult = float(self.cfg.ne_lr_cap)
                else:
                    self.surprise_streak = 0
                    lr_mult = min(float(self.cfg.ne_lr_cap), 1.0 + 0.15 * max(0.0, ratio - 1.2))
                alpha = float(self.cfg.ne_ema)
                self.surprise_ema = (1.0 - alpha) * self.surprise_ema + alpha * surprise_mag

        lr_w = float(self.cfg.lr) * lr_mult
        lr_g = float(self.cfg.pred_lr_gen) * lr_mult
        self._run_predictive_settling_step(h_in, targ0, dt=dt, lr_w=lr_w, lr_g=lr_g)
        return pred0, float((err0 * err0).mean().item()), (self.rebabble_remaining > 0)


# =============================================================================
# Algorithm 9: BioBoids-v6 (Floor-Bounded CaMKII Momentum + Surprise-Gated Dynamic Spawning)
# Solves two core learning-algorithm bottlenecks measured in v5:
#   1. Physiological Layer-RMS Variance Floor: step = m_hat / (sqrt(v_hat) + alpha * RMS(sqrt(v_hat)))
#      -> Keeps 6x distractor equalization (Task A) WITHOUT amplifying dead zero-background pixels
#         on high-dimensional 784D vision (Task F) or deep DMCNv2 layers (Task B)!
#   2. Surprise-Gated Dynamic Neuron Recruitment ("Neurogenesis / Silent-Neuron Unsilencing")
#      + Mushroom-Spine Consolidation:
#      -> Breaks the Task E stability-plasticity ceiling by locking mature cohorts into mushroom
#         spines and recruiting dormant plastic neurons ONLY when mastery + disequilibrium both hold
#         (0 false spawns on stationary data or unlearnable white noise; zero task IDs!).
# =============================================================================
class BioBoidsV6Learner(BioBoidsV5Learner):
    """Strictly local v6 training algorithm (zero autograd, zero backprop, zero weight transport)."""

    def __init__(
        self,
        dims: Sequence[int],
        cfg: BoidsLocalConfig,
        pred_dim_0: Optional[int] = None,
        is_classifier: bool = True,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(
            dims=dims,
            cfg=cfg,
            pred_dim_0=pred_dim_0,
            is_classifier=is_classifier,
            device=device,
            dtype=dtype,
        )
        n_layers = len(self.layers)
        self.n_hidden_spawn = max(0, n_layers - 1) if is_classifier else 0
        self.active_counts: List[int] = []
        self.active_masks: List[torch.Tensor] = []

        use_spawn = (not cfg.ablate_dynamic_spawning) and (float(cfg.spawn_init_frac) < 0.999)
        for idx, layer in enumerate(self.layers):
            if idx < self.n_hidden_spawn and use_spawn:
                n_init = max(1, min(layer.d_out, int(round(layer.d_out * float(cfg.spawn_init_frac)))))
            else:
                n_init = layer.d_out
            self.active_counts.append(n_init)
            mask = torch.zeros(layer.d_out, device=layer.W.device, dtype=layer.W.dtype)
            mask[:n_init] = 1.0
            self.active_masks.append(mask)

        # Strictly causal cohort mastery & disequilibrium trackers for anti-timer spawning
        self.cohort_loss_ema: float = 0.0
        self.cohort_loss_init: bool = False
        self.cohort_best_loss: float = 1e9
        self.steps_since_spawn: int = 0
        self.spawn_streak: int = 0
        self.spawn_events: int = 0

    def _row_mask(self, layer_idx: int) -> torch.Tensor:
        """Expand neuron-level active mask `(d_out,)` to dendritic row mask `(n_rows,)`."""
        m = self.active_masks[layer_idx]
        n_br = self.layers[layer_idx].n_branches
        if n_br == 1:
            return m
        return m.repeat_interleave(n_br)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, dt: float = 1.0, stateless_eval: bool = True) -> torch.Tensor:
        h = x
        for idx, layer in enumerate(self.layers):
            h = layer(h, dt=dt, stateless_eval=stateless_eval)
            if idx < self.n_hidden_spawn:
                h = h * self.active_masks[idx]
        return h

    @torch.no_grad()
    def _maybe_recruit_cohort(self, batch_loss: float) -> bool:
        """Recruit fresh silent neurons ONLY when current cohort mastered a task AND surprise spikes."""
        if self.cfg.ablate_dynamic_spawning or self.n_hidden_spawn == 0:
            return False
        has_reserve = any(self.active_counts[i] < self.layers[i].d_out for i in range(self.n_hidden_spawn))
        if not has_reserve:
            return False

        self.steps_since_spawn += 1
        loss_f = float(batch_loss)
        if not self.cohort_loss_init:
            self.cohort_loss_ema = loss_f
            self.cohort_loss_init = True
        else:
            self.cohort_loss_ema = 0.85 * self.cohort_loss_ema + 0.15 * loss_f

        # Update converged best loss only after initial warm-up in current cohort
        if self.steps_since_spawn >= 25:
            if self.cohort_loss_ema < self.cohort_best_loss:
                self.cohort_best_loss = self.cohort_loss_ema

        # Anti-timer + Anti-white-noise gates:
        # 1) Current cohort must have actually mastered a learnable task (loss < mastery_thresh)
        # 2) Cooldown must have elapsed
        # 3) Instantaneous loss must jump sharply above converged best_loss for 3 consecutive steps
        mastered = self.cohort_best_loss < float(self.cfg.spawn_mastery_thresh)
        ready = self.steps_since_spawn >= int(self.cfg.spawn_cooldown_steps)
        surprised = loss_f > (self.cohort_best_loss + float(self.cfg.spawn_surprise_margin))

        if mastered and ready and surprised:
            self.spawn_streak += 1
        else:
            self.spawn_streak = 0

        if self.spawn_streak < 3:
            return False

        # --- Genuine Regime Shift Detected: Lock Mature Cohort & Unsilence Fresh Neurons! ---
        lock_val = float(self.cfg.spawn_lock_omega)
        for idx in range(self.n_hidden_spawn):
            layer = self.layers[idx]
            old_row_m = self._row_mask(idx).unsqueeze(1)  # (n_rows, 1)
            # Lock mature active hidden neurons into stiff mushroom spines
            if not self.cfg.ablate_consolidation:
                self.consol_omega[idx].add_(old_row_m * lock_val).clamp_(max=50.0)
                self.consol_anchor[idx] = torch.where(old_row_m > 0.5, layer.W, self.consol_anchor[idx])

            # Lock readout/next-layer columns fed by the mature hidden neurons!
            next_idx = idx + 1
            if next_idx < len(self.layers) and (not self.cfg.ablate_consolidation):
                old_col_m = self.active_masks[idx]  # (d_in_next,)
                next_d_psi = self.layers[next_idx].d_psi
                col_lock = torch.zeros((1, next_d_psi), device=layer.W.device, dtype=layer.W.dtype)
                # First d_in columns of next layer's psi correspond directly to previous layer's h
                col_lock[0, : old_col_m.shape[0]] = old_col_m
                self.consol_omega[next_idx].add_(col_lock * lock_val).clamp_(max=50.0)
                self.consol_anchor[next_idx] = torch.where(
                    col_lock > 0.5, self.layers[next_idx].W, self.consol_anchor[next_idx]
                )

            # Unsilence next batch of dormant neurons (fresh thin plastic spines, Omega=0!)
            n_add = max(1, int(round(layer.d_out * float(self.cfg.spawn_step_frac))))
            old_c = self.active_counts[idx]
            new_c = min(layer.d_out, old_c + n_add)
            if new_c > old_c:
                self.active_counts[idx] = new_c
                self.active_masks[idx][old_c:new_c] = 1.0
                # Ensure newly unsilenced rows start with clean metaplasticity & zero stiffness
                new_rows_start = old_c * layer.n_branches
                new_rows_end = new_c * layer.n_branches
                self.meta_m[idx][new_rows_start:new_rows_end].zero_()
                self.meta_v[idx][new_rows_start:new_rows_end].zero_()
                self.consol_omega[idx][new_rows_start:new_rows_end].zero_()
                self.consol_anchor[idx][new_rows_start:new_rows_end].copy_(layer.W[new_rows_start:new_rows_end])

        self.spawn_events += 1
        self.cohort_best_loss = 1e9
        self.cohort_loss_ema = loss_f
        self.steps_since_spawn = 0
        self.spawn_streak = 0
        return True

    @torch.no_grad()
    def _apply_local_synaptic_update(self, layer_idx: int, raw_grad: torch.Tensor, lr: float) -> None:
        layer = self.layers[layer_idx]
        # Restrict updates strictly to currently active neurons
        if layer_idx < self.n_hidden_spawn:
            rm = self._row_mask(layer_idx).unsqueeze(1)
            raw_grad = raw_grad * rm
        else:
            rm = None

        if self.cfg.ablate_metaplasticity:
            step = raw_grad
            dnorm = float(torch.linalg.norm(step).item())
            if dnorm > 2.0:
                step = step * (2.0 / (dnorm + 1e-12))
            coh_signal = raw_grad * raw_grad
        else:
            b1 = float(self.cfg.meta_beta1)
            b2 = float(self.cfg.meta_beta2)
            eps = float(self.cfg.meta_eps)
            m = self.meta_m[layer_idx]
            v = self.meta_v[layer_idx]
            coh_pos = torch.clamp(m * raw_grad, min=0.0)
            m.mul_(b1).add_(raw_grad, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(raw_grad, raw_grad, value=1.0 - b2)
            t = max(1, self.meta_step)
            m_hat = m / (1.0 - b1 ** t)
            v_hat = v / (1.0 - b2 ** t)
            rms_syn = torch.sqrt(v_hat)

            if self.cfg.ablate_floor_momentum or float(self.cfg.meta_floor_alpha) <= 0.0:
                denom = rms_syn + eps
            else:
                # Physiological layer-RMS variance floor: never amplifies dead zero-background pixels,
                # while still damping 6x loud distractors relative to informative channels!
                layer_rms = torch.sqrt(v_hat.mean() + 1e-12)
                denom = rms_syn + float(self.cfg.meta_floor_alpha) * layer_rms + eps

            step = torch.clamp(m_hat / denom, -3.0, 3.0)
            if rm is not None:
                step = step * rm
            # Scale-invariant coherence signal for mushroom-spine consolidation
            coh_signal = torch.clamp((m_hat / (rms_syn + eps)).abs(), 0.0, 1.0) ** 2
            if rm is not None:
                coh_signal = coh_signal * rm
            # Zero out coherence where raw gradient is near-silent (dead background pixels)
            coh_signal = coh_signal * (coh_pos > 0.0).to(dtype=layer.W.dtype)

        if self.cfg.ablate_consolidation or float(self.cfg.consol_stiffness) <= 0.0:
            layer.W.add_(step, alpha=lr)
        else:
            omega = self.consol_omega[layer_idx]
            anchor = self.consol_anchor[layer_idx]
            stiff_term = float(self.cfg.consol_stiffness) * omega
            plasticity_gate = 1.0 / (1.0 + stiff_term)
            anchor_weight = stiff_term / (1.0 + stiff_term)
            pull = float(self.cfg.consol_anchor_pull) * anchor_weight * (layer.W - anchor)
            if rm is not None:
                pull = pull * rm
            layer.W.add_(plasticity_gate * step - pull, alpha=lr)
            omega.add_(coh_signal, alpha=float(self.cfg.consol_rate))
            omega.clamp_(max=50.0)
            anchor_lr = 0.04 / (1.0 + omega)
            delta_anc = anchor_lr * (layer.W - anchor)
            if rm is not None:
                delta_anc = delta_anc * rm
            anchor.add_(delta_anc)

        layer.regulate_weights(self.cfg.weight_norm_cap)

    @torch.no_grad()
    def local_batch_step(
        self,
        x: torch.Tensor,
        score_fn,
        dt: float = 1.0,
    ) -> Dict[str, float]:
        """Strictly local training step with active-cohort masking, dynamic recruitment & floor-momentum."""
        bsz = int(x.shape[0])
        self.meta_step += 1

        if self.cfg.ablate_ne_surprise or not self.reward_init:
            ne_scale = 1.0
        else:
            uncertainty = max(0.0, min(2.5, -self.reward_ema))
            ne_scale = 0.45 + 0.45 * math.sqrt(uncertainty)

        sigma = float(self.cfg.babble_std) * float(ne_scale)
        inv_2sigma2 = 0.5 / max(1e-6, sigma * sigma)

        noises: List[torch.Tensor] = []
        for idx, layer in enumerate(self.layers):
            xi = (
                torch.randn((bsz, layer.n_rows), generator=self._gen_babble, dtype=layer.W.dtype)
                .to(device=layer.W.device)
                * sigma
            )
            if idx < self.n_hidden_spawn:
                xi = xi * self._row_mask(idx).unsqueeze(0)
            noises.append(xi)

        h_pos = x
        psi_pos_list: List[torch.Tensor] = []
        for idx, (layer, xi) in enumerate(zip(self.layers, noises)):
            psi = layer.extract_psi(h_pos, dt=dt, stateless_eval=True)
            psi_pos_list.append(psi)
            h_pos = layer.forward_from_psi(psi, noise_u=xi, cache=False)
            if idx < self.n_hidden_spawn:
                h_pos = h_pos * self.active_masks[idx]

        h_neg = x
        psi_neg_list: List[torch.Tensor] = []
        for idx, (layer, xi) in enumerate(zip(self.layers, noises)):
            psi = layer.extract_psi(h_neg, dt=dt, stateless_eval=True)
            psi_neg_list.append(psi)
            h_neg = layer.forward_from_psi(psi, noise_u=-xi, cache=False)
            if idx < self.n_hidden_spawn:
                h_neg = h_neg * self.active_masks[idx]

        r_pos = score_fn(h_pos)
        r_neg = score_fn(h_neg)
        m_da = (r_pos - r_neg).reshape(bsz, 1)
        mean_r = float(0.5 * (r_pos.mean().item() + r_neg.mean().item()))

        if not self.reward_init:
            self.reward_ema = mean_r
            self.reward_init = True
        else:
            self.reward_ema = 0.92 * self.reward_ema + 0.08 * mean_r

        # Check surprise-gated dynamic neuron recruitment BEFORE updating weights on shifted batch!
        spawned = self._maybe_recruit_cohort(-mean_r)

        lr = float(self.cfg.lr)
        for idx, (xi, psi_p, psi_n) in enumerate(zip(noises, psi_pos_list, psi_neg_list)):
            psi_mid = 0.5 * (psi_p + psi_n)
            raw_g = ((m_da * xi).T @ psi_mid) * (inv_2sigma2 / float(max(1, bsz)))
            self._apply_local_synaptic_update(idx, raw_g, lr=lr)

        return {
            "reward": mean_r,
            "ne_scale": float(ne_scale),
            "spawned": 1.0 if spawned else 0.0,
            "spawn_events": float(self.spawn_events),
        }


# =============================================================================
# Algorithm 10: BioBoids-v7 (Unified 5-Rule Local Learning Law — Pure CaMKII Momentum)
# Distills every validated discovery from v1-v6 into one minimal, strictly local law:
#   1. Local Antithetic Babbling + Single-Scalar Dopamine Broadcast (M_DA)
#   2. Pure CaMKII Synaptic Momentum (m_ij = beta * m_ij + (1-beta) * raw_g_ij;
#      ZERO 1/sqrt(v_ij) division -> never amplifies dead background pixels on 784D vision
#      and never shrinks step size, while cutting scalar cross-talk variance ~3.5x!)
#   3. Distributed Local Mushroom-Spine Consolidation (scale-normalized local Omega_ij)
#   4. Absolute-Floored Efference-Copy Phasic NE Reset + Local Predictive Coding
#   5. Homeostatic Per-Neuron Synaptic Weight-Norm Scaling
# =============================================================================
class BioBoidsV7Learner(BioBoidsV5Learner):
    """Unified, strictly local v7 training algorithm (zero autograd, zero backprop, zero weight transport)."""

    @torch.no_grad()
    def _apply_local_synaptic_update(self, layer_idx: int, raw_grad: torch.Tensor, lr: float) -> None:
        layer = self.layers[layer_idx]
        if self.cfg.ablate_momentum:
            step = raw_grad
            # Layer-level clip only for numerical safety (preserves exact sparse foreground/background ratio)
            dnorm = float(torch.linalg.norm(step).item())
            if dnorm > 2.0:
                step = step * (2.0 / (dnorm + 1e-12))
            coh_signal = raw_grad * raw_grad
            g_scale = float(coh_signal.mean().item()) + 1e-8
            coh_norm = torch.clamp(coh_signal / g_scale, max=4.0)
        else:
            beta = float(self.cfg.camkii_momentum)
            m = self.meta_m[layer_idx]
            # Strictly local synaptic consistency BEFORE updating m (positive = coherent direction)
            coh_pos = torch.clamp(m * raw_grad, min=0.0)
            m.mul_(beta).add_(raw_grad, alpha=1.0 - beta)
            t = max(1, self.meta_step)
            m_hat = m / (1.0 - beta ** t)
            step = m_hat
            snorm = float(torch.linalg.norm(step).item())
            if snorm > 2.0:
                step = step * (2.0 / (snorm + 1e-12))
            # Scale-invariant local coherence normalized by layer mean energy (zero dead-pixel drift!)
            g_scale = float((raw_grad * raw_grad).mean().item()) + 1e-8
            coh_norm = torch.clamp(coh_pos / g_scale, max=4.0)

        if self.cfg.ablate_consolidation or float(self.cfg.consol_stiffness) <= 0.0:
            layer.W.add_(step, alpha=lr)
        else:
            omega = self.consol_omega[layer_idx]
            anchor = self.consol_anchor[layer_idx]
            stiff_term = float(self.cfg.consol_stiffness) * omega
            plasticity_gate = 1.0 / (1.0 + stiff_term)
            anchor_weight = stiff_term / (1.0 + stiff_term)
            pull = float(self.cfg.consol_anchor_pull) * anchor_weight * (layer.W - anchor)
            layer.W.add_(plasticity_gate * step - pull, alpha=lr)
            omega.add_(coh_norm, alpha=float(self.cfg.consol_rate))
            omega.clamp_(max=50.0)
            anchor_lr = 0.04 / (1.0 + omega)
            anchor.add_(anchor_lr * (layer.W - anchor))

        layer.regulate_weights(self.cfg.weight_norm_cap)


# =============================================================================
# Reusable Causal Efference-Copy Phasic NE Reset Controller (used identically
# by BioBoidsFinalLearner AND the fair Online-Backprop+NE baseline!)
# =============================================================================
class EfferenceNEResetController:
    """Strictly causal absolute-floored efference-copy Noradrenaline surprise detector."""

    def __init__(
        self,
        efference_norm_floor: float = 0.30,
        ne_reset_thresh: float = 2.2,
        ne_reset_streak: int = 2,
        ne_rebabble_steps: int = 22,
        ne_min_abs_surprise: float = 0.35,
        ne_lr_cap: float = 1.25,
        ne_ema: float = 0.08,
        ablate_ne_reset: bool = False,
    ) -> None:
        self.efference_norm_floor = float(efference_norm_floor)
        self.ne_reset_thresh = float(ne_reset_thresh)
        self.ne_reset_streak = int(ne_reset_streak)
        self.ne_rebabble_steps = int(ne_rebabble_steps)
        self.ne_min_abs_surprise = float(ne_min_abs_surprise)
        self.ne_lr_cap = float(ne_lr_cap)
        self.ne_ema = float(ne_ema)
        self.ablate_ne_reset = bool(ablate_ne_reset)
        self.surprise_ema = 0.0
        self.surprise_init = False
        self.surprise_streak = 0
        self.rebabble_remaining = 0
        self.reset_events = 0

    def reset(self) -> None:
        self.surprise_ema = 0.0
        self.surprise_init = False
        self.surprise_streak = 0
        self.rebabble_remaining = 0
        self.reset_events = 0

    def step(
        self,
        err_rms: float,
        targ_rms: float,
        allow_reset_reflex: bool = True,
    ) -> Tuple[float, bool, bool]:
        """Return `(lr_mult, fired_new_reset, in_rebabble_reflex)` strictly causally."""
        if self.ablate_ne_reset:
            return 1.0, False, False

        surprise_mag = float(err_rms) / (float(targ_rms) + self.efference_norm_floor)
        fired = False
        lr_mult = 1.0
        if not self.surprise_init:
            self.surprise_ema = max(0.05, surprise_mag)
            self.surprise_init = True
        else:
            ratio = surprise_mag / max(0.05, self.surprise_ema)
            if self.rebabble_remaining > 0:
                self.rebabble_remaining -= 1
                lr_mult = self.ne_lr_cap
            elif (
                allow_reset_reflex
                and ratio > self.ne_reset_thresh
                and surprise_mag > self.ne_min_abs_surprise
            ):
                self.surprise_streak += 1
                if self.surprise_streak >= self.ne_reset_streak:
                    self.rebabble_remaining = self.ne_rebabble_steps
                    self.surprise_streak = 0
                    self.reset_events += 1
                    self.surprise_ema = max(self.surprise_ema, 0.75 * surprise_mag)
                    fired = True
                    lr_mult = self.ne_lr_cap
            else:
                self.surprise_streak = 0
                lr_mult = min(self.ne_lr_cap, 1.0 + 0.15 * max(0.0, ratio - 1.2))
            self.surprise_ema = (1.0 - self.ne_ema) * self.surprise_ema + self.ne_ema * surprise_mag

        return lr_mult, fired, (self.rebabble_remaining > 0)


# =============================================================================
# Paper-Ready Unified Trainer: BioBoidsFinalLearner (v8)
# Unifies every validated discovery from v1-v7 into ONE clean strictly local class:
#   1. Local Antithetic Babbling + Single-Scalar Dopamine Broadcast (M_DA)
#   2. Decoupled Step vs. Importance Statistics:
#      - Step uses `step_mode="raw"` (sparse-vision & depth optimal) or `"adam"` (dense distractors)
#      - Consolidation ALWAYS uses per-synapse local SNR^2 `c_ij^2 = (m_hat / sqrt(v_hat))^2`
#        (selective mushroom-spine stiffening without distorting weight step sizes!)
#   3. Shared EfferenceNEResetController + Local Predictive Coding for embodied/stream tasks
#   4. Per-neuron Homeostatic Weight-Norm Regulation
# =============================================================================
class BioBoidsFinalLearner(BioBoidsV5Learner):
    """Final unified paper-ready strictly local learning algorithm (zero autograd, zero backprop)."""

    def __init__(
        self,
        dims: Sequence[int],
        cfg: BoidsLocalConfig,
        pred_dim_0: Optional[int] = None,
        is_classifier: bool = True,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(
            dims=dims,
            cfg=cfg,
            pred_dim_0=pred_dim_0,
            is_classifier=is_classifier,
            device=device,
            dtype=dtype,
        )
        self.ne_ctrl = EfferenceNEResetController(
            efference_norm_floor=cfg.efference_norm_floor,
            ne_reset_thresh=cfg.ne_reset_thresh,
            ne_reset_streak=cfg.ne_reset_streak,
            ne_rebabble_steps=cfg.ne_rebabble_steps,
            ne_min_abs_surprise=cfg.ne_min_abs_surprise,
            ne_lr_cap=cfg.ne_lr_cap,
            ne_ema=cfg.ne_ema,
            ablate_ne_reset=cfg.ablate_ne_reset,
        )

    @torch.no_grad()
    def reset_state(self) -> None:
        super().reset_state()
        self.ne_ctrl.reset()

    @torch.no_grad()
    def _apply_local_synaptic_update(self, layer_idx: int, raw_grad: torch.Tensor, lr: float) -> None:
        layer = self.layers[layer_idx]
        b1 = float(self.cfg.meta_beta1)
        b2 = float(self.cfg.meta_beta2)
        eps = float(self.cfg.meta_eps)
        m = self.meta_m[layer_idx]
        v = self.meta_v[layer_idx]
        coh_pos = (m * raw_grad) > 0.0
        m.mul_(b1).add_(raw_grad, alpha=1.0 - b1)
        v.mul_(b2).addcmul_(raw_grad, raw_grad, value=1.0 - b2)
        t = max(1, self.meta_step)
        m_hat = m / (1.0 - b1 ** t)
        v_hat = v / (1.0 - b2 ** t)
        rms_syn = torch.sqrt(v_hat) + eps

        # Strictly local dimensionless synaptic SNR^2 in [0, 1] for selective consolidation
        snr = torch.clamp((m_hat / rms_syn).abs(), 0.0, 1.0)
        coh_snr2 = (snr * snr) * coh_pos.to(dtype=layer.W.dtype)

        if self.cfg.step_mode == "adam":
            step = torch.clamp(m_hat / rms_syn, -3.0, 3.0)
        elif self.cfg.step_mode == "raw":
            step = raw_grad
            dnorm = float(torch.linalg.norm(step).item())
            if dnorm > 2.0:
                step = step * (2.0 / (dnorm + 1e-12))
        else:
            raise ValueError(f"Unknown step_mode: {self.cfg.step_mode}")

        if self.cfg.ablate_consolidation or float(self.cfg.consol_stiffness) <= 0.0:
            layer.W.add_(step, alpha=lr)
        else:
            omega = self.consol_omega[layer_idx]
            anchor = self.consol_anchor[layer_idx]
            stiff_term = float(self.cfg.consol_stiffness) * omega
            plasticity_gate = 1.0 / (1.0 + stiff_term)
            anchor_weight = stiff_term / (1.0 + stiff_term)
            pull = float(self.cfg.consol_anchor_pull) * anchor_weight * (layer.W - anchor)
            layer.W.add_(plasticity_gate * step - pull, alpha=lr)
            omega.add_(coh_snr2, alpha=float(self.cfg.consol_rate))
            omega.clamp_(max=50.0)
            anchor_lr = 0.04 / (1.0 + omega)
            anchor.add_(anchor_lr * (layer.W - anchor))

        layer.regulate_weights(self.cfg.weight_norm_cap)

    @torch.no_grad()
    def online_predictive_step(
        self,
        x: torch.Tensor,
        target_next: torch.Tensor,
        dt: float = 1.0,
        allow_reset_reflex: bool = True,
    ) -> Tuple[torch.Tensor, float, bool]:
        h_in = x.reshape(1, -1) if x.ndim == 1 else x
        bsz = int(h_in.shape[0])
        targ0 = target_next.reshape(bsz, -1).to(device=self.layers[0].W.device, dtype=self.layers[0].W.dtype)

        pred0 = self.predict_local_obs(h_in, dt=dt, stateless_eval=True)
        err0 = targ0 - pred0
        err_rms = float(torch.sqrt((err0 * err0).mean() + 1e-12).item())
        targ_rms = float(torch.sqrt((targ0 * targ0).mean() + 1e-12).item())

        lr_mult, fired, in_rb = self.ne_ctrl.step(err_rms, targ_rms, allow_reset_reflex=allow_reset_reflex)
        if fired:
            self.gen_weights[0].mul_(float(self.cfg.ne_gen_decay))
            self.reset_events = self.ne_ctrl.reset_events

        lr_w = float(self.cfg.lr) * lr_mult
        lr_g = float(self.cfg.pred_lr_gen) * lr_mult
        self._run_predictive_settling_step(h_in, targ0, dt=dt, lr_w=lr_w, lr_g=lr_g)
        return pred0, float((err0 * err0).mean().item()), in_rb
