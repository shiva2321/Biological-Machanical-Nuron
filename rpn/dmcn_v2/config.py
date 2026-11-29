"""Unified configuration and causal ablation switches for DMCN/PDNC v2.

One compact configuration (`UnifiedDMCNv2Config`) parameterizes the entire
`dmcn_v2` architecture and local learning algorithm without task-specific
mode flags. Every biological/algorithmic mechanism has a matching switch in
`DMCNv2Ablation` for falsifiable ablation testing (GEMINI.md §5, §8).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DMCNv2Ablation:
    """Per-mechanism ablation switches for causal falsification."""

    ablate_sensory_conditioning: bool = False
    ablate_scale_gate: bool = False
    ablate_spine_bank: bool = False
    ablate_multiplicative: bool = False
    ablate_dcaap: bool = False
    ablate_lateral_competition: bool = False
    ablate_weight_mirror: bool = False
    ablate_kolen_pollack: bool = False
    shuffle_apical: bool = False
    ablate_prospective: bool = False
    ablate_burst_oja: bool = False
    ablate_orthogonal_projector: bool = False
    ablate_rewiring: bool = False
    ablate_eligibility: bool = False


@dataclass
class UnifiedDMCNv2Config:
    """Single frozen configuration for `UnifiedDendriticLayer` and `PDNCv2`.

    Dimensionless defaults are shared across temporal streaming, continual
    learning, chaotic forecasting, compositional binding, and delayed-reward RL.
    """

    # Dendritic & temporal structure
    n_branches: int = 2
    n_spine_scales: int = 4
    tau_min: float = 2.0
    tau_max: float = 24.0
    alpha_rms: float = 0.02
    eps_rms: float = 1e-6
    tau_transient: float = 2.0

    # Active dendritic nonlinearity & competition
    gamma_mul: float = 0.5
    dcaap_mix: float = 0.25
    dcaap_beta: float = 4.0
    dcaap_theta_on: float = 0.4
    dcaap_theta_off: float = 1.6
    lateral_strength: float = 0.15

    # Coordinate-free sparse connectivity & Correlation-Guided SET rewiring
    connectivity_density: float = 0.25
    sparse_threshold: int = 64
    rewire_interval: int = 200
    rewire_fraction: float = 0.05
    alpha_corr: float = 0.05

    # Block-Diagonal OWM + MESU bounded plasticity floor (zero unprojected decay)
    owm_blocks: int = 4
    owm_ridge: float = 1.0
    mesu_floor: float = 0.02
    use_gram_cholesky_readout: bool = False

    # Local PDNCv2 learning, Weight Mirroring, Kolen-Pollack & TD(lambda) traces
    eta: float = 0.02
    eta_fb: float = 0.02
    eta_wm: float = 0.05
    eta_oja: float = 0.002
    eta_scale_gate: float = 0.05
    lambda_kp: float = 0.005
    beta_mom: float = 0.90
    beta_rms: float = 0.98
    eps_opt: float = 1e-6
    prospective_beta: float = 0.5
    gamma_elig: float = 0.95
    lambda_elig: float = 0.90
    grad_clip: float = 5.0

    # Initialization & reproducibility
    weight_init_scale: float = 0.8
    fb_init_scale: float = 0.25
    seed: int = 42

    ablation: DMCNv2Ablation = field(default_factory=DMCNv2Ablation)

    def __post_init__(self) -> None:
        if self.n_branches < 2 or self.n_branches % 2 != 0:
            raise ValueError(f"n_branches must be an even integer >= 2, got {self.n_branches}")
        if self.n_spine_scales < 0:
            raise ValueError(f"n_spine_scales must be >= 0, got {self.n_spine_scales}")
        if not (0.0 < self.connectivity_density <= 1.0):
            raise ValueError(f"connectivity_density must be in (0, 1], got {self.connectivity_density}")
        if not (0.0 <= self.mesu_floor <= 1.0):
            raise ValueError(f"mesu_floor must be in [0, 1], got {self.mesu_floor}")
        if self.owm_blocks < 1:
            raise ValueError(f"owm_blocks must be >= 1, got {self.owm_blocks}")
