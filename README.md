# Biological-Mechanical Neuron (`DMCN` · `PDNC` · `BioBoids`)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](rpn/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-059669)](LICENSE)
[![Backprop-Free](https://img.shields.io/badge/autograd-0%20.backward()-0F4C81)](rpn/dmcn_v2/network.py)
[![Pre-Registered](https://img.shields.io/badge/protocol-20--seed%20pre--registered-D97706)](GEMINI.md)

**Stateful multi-compartment dendritic neuron architectures (`DMCN` / `DMCNv2`) and strictly local, backpropagation-free learning algorithms (`PDNCv2` & `BioBoids`)** — engineered, ablated, and evaluated under a pre-registered 20-seed research integrity protocol with mandatory null controls and explicit failure reporting.

> **Companion Preprints:** [DMCN & PDNC v1–v2 (PDF)](docs/preprint_dmcn_v2_researchgate.pdf) · [BioBoids Local Learning (PDF)](docs/preprint_bioboids_researchgate.pdf) · [DMCN v1 (PDF)](docs/preprint_dmcn_researchgate.pdf)  
> **Research Integrity:** [GEMINI.md](GEMINI.md) · [Legacy Claim Ledger](docs/CLAIMS.md) · **Gate:** `python .integrity/run_gates.py --fast`

---

## Why This Project Exists

Standard artificial neural networks pair stateless point neurons ($y = \phi(Wx + b)$) with global backpropagation. That combination scales exceptionally well for offline pretraining, and **this project does not claim to replace backpropagation on frontier vision backbones or large language models**.

Instead, this repository investigates the complementary **online, non-stationary regime** where stateless point neurons and global gradient pipelines routinely break down:

- **Sudden `50×`–`100×` sensor gain shocks** without access to future normalization statistics.
- **Blank temporal distractor delays** without storing raw frame buffers.
- **Boundary-free, replay-free continual learning** (`0` replay buffers, `0` task IDs).
- **Raw-pixel reinforcement learning and abrupt motor inversions** with `requires_grad=False`, zero `.backward()`, and zero reverse weight transport ($W^\top$).

To avoid confounding neuron design with credit assignment, the project cleanly separates **two companion research tracks** inside `rpn/dmcn_v2/`:

| Track | Primary Modules | Core Question | Companion Preprint |
|---|---|---|---|
| **Track I: Neuron Architecture & `PDNCv2`** | `UnifiedDendriticLayer`, `UnifiedDMCNv2Network`, `UnifiedDMCNv2ActorCritic`, `BlockOWMProjector`, `CheckpointedGramHead` | Can a single stateful multi-compartment neuron + local prospective orthogonal credit assignment handle temporal delays, `100×` gain shocks, replay-free CL, and raw-pixel RL under one frozen config? | [Preprint I — DMCN & PDNC v1–v2](docs/preprint_dmcn_v2_researchgate.pdf) |
| **Track II: `BioBoids` Local Learning** | `BioBoidsFinalLearner`, `EfferenceNEResetController`, `RegularPointSubstrate`, `DMCNv2DendriticSubstrate` | What minimal set of strictly local rules (with zero `.backward()` and zero weight transport) is required for credit assignment, motor-inversion recovery, and continual consolidation across *both* point and dendritic neurons? | [Preprint II — BioBoids Local Learning](docs/preprint_bioboids_researchgate.pdf) |

---

## Architecture at a Glance

<p align="center">
  <img src="docs/figures_v2/fig_v2_0_architecture.png" alt="DMCNv2 and PDNCv2 Architecture Overview" width="92%">
</p>

### 1. `DMCNv2` — Unified Stateful Dendritic Neuron (`rpn/dmcn_v2/neuron.py`)

Rather than collapsing a unit into $y = \phi(Wx + b)$, each `UnifiedDendriticLayer` integrates four causal, ablation-switchable biophysical primitives in one forward path (`DMCNv2Ablation` exposes 14 per-mechanism toggles):

1. **Causal Divisive Gain Control + Gated Log-Energy Channel:** Normalizes incoming streams using strictly causal running RMS statistics (exact invariance to positive scale shocks $g > 0$) while preserving a single gated log-energy channel when magnitude itself is informative.
2. **Complex Zero-Order-Hold (ZOH) Spine Oscillators:** Uncoupled damped oscillators $z_k[t] = r_k e^{i\omega_k} z_k[t-1] + (1 - r_k)\tilde{x}_t$ encode elapsed stimulus age in phase using constant $O(K d_{\text{in}})$ memory independent of stream length $T$.
3. **Paired Active Dendritic Branches & Lateral Competition:** Pairs saturating `tanh` branches with human cortical `dCaAP`-inspired non-monotonic conductance plateaus and multiplicative coincidence gates, followed by divisive lateral competition.
4. **Coordinate-Free Sparse Topology (`SET`):** Optional sparse connectivity with correlation-guided prune-and-regrow (`SparseTopologyManager`), eliminating hardcoded spatial patch masks.

### 2. `PDNCv2` — Local Prospective Orthogonal Credit (`rpn/dmcn_v2/network.py`, `plasticity.py`)

- **Zero `.backward()`, Zero Weight Transport:** All parameters run with `requires_grad=False`. Separate reciprocal feedback wires $B_{\text{fb}}$ align locally to forward Jacobians via antithetic **Weight Mirroring** and symmetric **Kolen–Pollack** updates ($\cos(B_{\text{fb}}, J^\top) = 0.9996$ observed in Pixel Pong).
- **Two-Pass Prospective Settling:** Hidden dendritic layers settle on top-down apical targets before consolidating the readout.
- **Block-Diagonal OWM + MESU Floor & Checkpointed Gram–Cholesky:** Projects hidden updates into unused input subspaces with null-space-only decay (preventing hidden-feature drift from staling readout precision), paired with exact batch-order-invariant `CheckpointedGramHead` readouts and constant-memory $\text{TD}(\lambda)$ eligibility traces for RL.

### 3. `BioBoids` — Local Learning Algorithm Track (`rpn/dmcn_v2/local_boids.py`)

Evaluates strictly local Boids-inspired learning rules identically on standard point neurons (`RegularPointSubstrate`) and stateful dendritic neurons (`DMCNv2DendriticSubstrate`):

- **Decoupled Variance Normalization:** Exposes the *Variance-Division Dichotomy* between dense low-dimensional distractors (`step_mode="adam"`) and sparse high-dimensional images (`step_mode="raw"`).
- **Efference-Copy Phasic Noradrenaline Reset (`EfferenceNEResetController`):** Dual-gated causal surprise reflex that triggers brief motor re-babbling and stale-readout decay upon abrupt motor-polarity inversions while keeping tonic surprise gain capped ($\le 1.25$) on gain shocks.
- **Scale-Matched Local $\text{SNR}^2$ Mushroom-Spine Consolidation:** Dimensionless synaptic signal-to-noise importance anchors weights without task boundaries or replay buffers.

---

## Key 20-Seed Empirical Results

All headline experiments below were **pre-registered** (`results/<exp_id>/PREREG.md`), tuned on disjoint validation seeds only, and evaluated once on **`n = 20` held-out test seeds (`2000–2019`)** with `mean ± 95% CI`, matched baselines, and mandatory null controls (`Untrained`, `Blind`, `Shuffled`, `Majority`, `Random`, `ShuffleApical`, `Decoupled`). Every figure below is copied directly from its tracked `results.json` artifact.

### Track I — DMCN & PDNC v2 (`rpn/dmcn_v2/`)

| Benchmark / Milestone | Primary Observed Result (`mean ± 95% CI`, `n=20`) | Baselines & Null Controls | Falsifiers | Artifact |
|---|---|---|---|---|
| **M1: Plastic-L1 `Split-FashionMNIST`** (`d=256`, 1 pass, `0` replay, `0` task IDs) | **DMCNv2 Plastic L1:** `80.54% ± 0.18%` (`P0 ret: 86.05%`, drift `0.0163`) | Frozen L1: `80.84%`; v1 PDNC: `67.12%`; Ablate OWM: `19.94%`; BP Adam/EWC: `19.88%–19.89%`; Nulls: `9.1%–10.0%` | **4 / 4 passed** | [results.json](results/dmcn_v2_m1_plastic_fmnist_v2/results.json) |
| **M2: Coordinate-Free `16×16` Pixel Pong RL** (`0` `.backward()`, `0` spatial masks) | **DMCNv2 Std:** `81.40% ± 3.42%` (`SD=7.80%`)<br>**Permuted Pixels:** `82.05% ± 3.28%`<br>**Alignment:** $\cos = 0.9996$ | BP A2C Std: `72.30% ± 3.05%` (`Perm: 71.95%`); Frozen L1: `43.55%`; Ablate Elig: `54.35%`; Nulls (`Blind`/`ShuffleApical`/`Random`): `20.1%–25.7%` | **5 / 5 passed** | [results.json](results/dmcn_v2_m2_pong_rl_v3/results.json) |
| **Phase 3: Single-Config Multi-Domain Gauntlet** (1 frozen `UnifiedDMCNv2Config` across 6 domains) | • D1 `50×`-Shock Delayed `Split-MNIST`: **`85.85% ± 0.07%`**<br>• D2 10-Task `Split-CIFAR-100` (`MobileNetV2`): **`66.18% ± 0.07%`**<br>• D3 Conflicting Dynamics: `100×` Shock **`0.0732`**, 4-Step Delay **`100.00%`**, Lorenz **`0.0112`**<br>• D4 `Rule × Operand` Composition: **`80.42% ± 4.72%`** *(miss)*<br>• D5 Pixel Pong RL: **`87.00% ± 4.04%`** (`Perm: 85.50%`)<br>• D6 Depth-3 24D Noisy XOR: **`94.61% ± 0.62%`** *(ShuffleApical miss)* | • D1 Pooled ACIL+RMS: `65.47%` (Nulls `10.0%–10.5%`)<br>• D2 Linear-RLS: `64.99%`; BP Adam: `1.17%`<br>• D3 BP MLP `100×` Shock: `0.2018`; Lorenz Persistence: `0.0097`<br>• D4 BP Adam: `97.42%`; Ridge: `18.00%`<br>• D5 BP A2C: `72.30%` (Nulls `22.2%–28.7%`)<br>• D6 BP Depth-3: `95.95%`; `ShuffleApical`: `81.09%` | **4 / 6 passed** *(2 honest misses)* | [results.json](results/dmcn_v2_phase3_gauntlet/results.json) |

<details>
<summary><strong>v1 Track Highlights (<code>rpn/neuron_v2/dmcn/</code> — Specialized Classes &amp; GPU Efficiency)</strong></summary>

- **Streaming Delayed-Cue + `50×` Gain-Shock `Split-MNIST`:** `90.32% ± 0.06%` (`P0 ret: 97.77%`) vs. `CausalRMS`-armed `Pooled ACIL` (`68.66%`) and `GRU + ER-200` (`30.88%`) — [results.json](results/dmcn_reviewer_controls_v1/results.json).
- **10-Task RGB `Split-CIFAR-100` (`MobileNetV2`, 1 pass, `0` replay):** `68.65% ± 0.09%` (within `0.0035%` of joint FP64 ridge) vs. `Linear-RLS` (`64.99%`) and `10-ep MLP + ER-500` (`33.54%`) — [results.json](results/dmcn_reviewer_controls_v1/results.json).
- **GPU Checkpointed Gram–Cholesky & `95%` Sparse Ternary (RTX 3060):** `81.9k` samples/s (`3.86×` speedup over Woodbury on MNIST), `2.58s` on CIFAR-100 (`2.62×`), and `68.65%` preserved with `95%` sparse ternary L1 weights (`20×` fewer nonzeros) — [results.json](results/dmcn_v4_efficiency_and_patch_pdnc_v1/results.json).
- **Zero-Shot `Rule × Operand` Composition (Factorized Bilinear DMCN):** `99.58% ± 0.82%` vs. Backprop Adam (`83.75%`) and ablated bilinear (`10.83%`) — [results.json](results/dmcn_compositional_v1/results.json).

</details>

### Track II — `BioBoids` Local Learning (`rpn/dmcn_v2/local_boids.py`)

<p align="center">
  <img src="docs/figures/boids_paper/fig1_variance_division_dichotomy.png" alt="BioBoids Variance-Division Dichotomy across Dense Distractor XOR and Sparse 60k Fashion-MNIST" width="88%">
</p>

| Benchmark / Finding | Primary Observed Result (`mean ± 95% CI`, `n=20`) | Baselines & Null Controls | Artifact |
|---|---|---|---|
| **Null Finding: Pure 3-Rule Flocking (`Boids-3`)** | 8D Distractor XOR: `50.18% ± 1.22%` (chance)<br>10-Class Digits: `84.61% ± 0.89%` *(below untrained)* | Untrained `DMCNv2` readout: `86.94% ± 0.88%`; `NeuroBoids-4`: `95.83% ± 0.39%` | [v1 results.json](results/boids_local_learning_v1/results.json) |
| **Task A: 8D `6×`-Distractor XOR** (Variance-Division Dichotomy — Dense) | **DMCNv2 (`adam`):** `99.65% ± 0.31%`<br>**Regular (`adam`):** `99.43% ± 0.42%` | DMCNv2 (`raw`): `81.80% ± 7.22%`; Regular (`raw`): `75.13% ± 8.33%`; BP MLP: `99.95%`; Blind/Majority: `49.6%–50.5%` | [v8 results.json](results/boids_local_learning_v8_paper/results.json) |
| **Task F: Full `60k`/`10k` `28×28` Fashion-MNIST** (`404k` params — Sparse) | **DMCNv2 (`raw`):** `83.15% ± 0.11%`<br>**Regular (`raw`):** `83.40% ± 0.11%` | DMCNv2 (`adam`): `71.10% ± 0.56%` *(−12.05 pp collapse)*; Linear Delta: `81.16%`; Untrained Readout: `77.71%`; BP MLP: `88.81%` | [v8 results.json](results/boids_local_learning_v8_paper/results.json) |
| **Task B: Depth-4 10-Class Digits** (4 layers, `0` `.backward()`) | **DMCNv2 (`raw`):** `95.35% ± 0.50%`<br>**Regular (`adam`):** `94.79% ± 0.61%` | Depth-4 BP MLP: `96.79% ± 0.30%`; Blind/Majority: `10.1%–10.2%` | [v8 results.json](results/boids_local_learning_v8_paper/results.json) |
| **Tasks C1 & C2: 1D Polarity Flip & 2D `180°` Motor Inversion** | **1D Steady MAE (`DMCNv2`):** `0.146 ± 0.026` (`20/20`)<br>**2D Steady Err (`DMCNv2`):** `0.318 ± 0.273` (`Imm: 0.600`) | Ablate NE Reset: `1.747` (1D), `3.172` (2D); Tuned Online BP 2D + NE Reset: `0.330` steady (`Imm: 1.036`); BP 2D no NE: `0.784` | [v8b results.json](results/boids_local_learning_v8b_cl_and_control/results.json) |
| **Task D: Non-Stationary `5×` Gain Shock** (Immediate Post-Shock NMSE) | **DMCNv2 (`lr_mult <= 1.25`):** `0.0298 ± 0.0062` (`Post: 0.0233`) | Online AR(8) RLS: `0.0520 ± 0.0348` (`Post: 0.0077`); Regular: `0.1405`; Persistence: `0.0784` | [v8 results.json](results/boids_local_learning_v8_paper/results.json) |
| **Task E: Boundary-Free 3-Task Rotated Digits CL** (`0° → 90° → 180°`, `0` replay) | **DMCNv2 (`raw`, scale-matched $\text{SNR}^2$):** `67.88% ± 0.64%` (`T0: 65.42%`) | No Consolidation: `62.82%`; BP Adam: `56.48%`; Boundary-Free BP SI: `66.11% ± 0.71%`; Oracle-Boundary BP EWC: `76.69% ± 0.58%` | [v8b results.json](results/boids_local_learning_v8b_cl_and_control/results.json) |

---

## Explicit Negative Results & Honest Limitations

In accordance with [GEMINI.md](GEMINI.md), failures, missed thresholds, and boundaries are reported with the same prominence as successes:

1. **Phase 3 Single-Config Gauntlet Misses (4/6 Passed):** Under one frozen `UnifiedDMCNv2Config`, two pre-registered falsifiers failed: zero-shot `Rule × Operand` composition scored `80.42% ± 4.72%` (below the `85%` bar and Backprop Adam's `97.42%`), and Depth-3 24D Noisy XOR's `ShuffleApical` control reached `81.09%` (exceeding the `60%` ceiling because the dendritic readout alone can partially separate the active-branch features). On chaotic Lorenz forecasting, `DMCNv2` (`0.0112`) also slightly trailed the Persistence baseline (`0.0097`).
2. **Pure Unsupervised Flocking Fails Credit Assignment:** Unsupervised 3-rule `Boids-3` stayed at chance on 8D Distractor XOR (`50.18%`) and degraded 10-class Digits below untrained random features (`84.61%` vs. `86.94%`). Likewise, in v1, unsupervised Motion-Oja Layer-1 plasticity on Pixel Pong degraded hit rate below a frozen random Layer 1 (`39.05%` vs. `45.30%`; [results/dmcn_pong_pixel_unsup_v1/](results/dmcn_pong_pixel_unsup_v1/results.json)).
3. **The Variance-Division Dichotomy Remains a Trade-Off:** Per-synapse RMS division (`step_mode="adam"`) is essential for dense distractor XOR (`99.65%` vs. `81.80%` raw) but amplifies sparse border noise on full `60k` Fashion-MNIST (`71.10%` vs. `83.15%` raw). Resolving both regimes simultaneously without a mode toggle remains an open problem.
4. **Scope & Hardware Boundaries:** This framework does not replace backpropagation for large-scale vision pretraining (`Split-CIFAR-100` uses frozen `MobileNetV2` features) or frontier language models. On GPUs, standard `torch.mm` executes dense FP32 multiply-adds even on `95%` sparse ternary matrices — realizing physical energy/latency gains requires bit-packed sparse kernels.
5. **Legacy `2026-10-16` Audit Transparency:** Earlier historical tracks (`rpn/neuron_v2/core/`, `crfn/`, cards `B-0`..`B-48`) are audited in [docs/CLAIMS.md](docs/CLAIMS.md), where multiple legacy claims are marked `REFUTED` or `UNAUDITED`. Those modules remain pinned solely for traceability and integrity-gate parity and are not cited as findings.

---

## Companion Preprints & Documentation

| Document | Format | Description |
|---|---|---|
| **Companion Paper I: DMCN & PDNC (v1–v2)** | [PDF](docs/preprint_dmcn_v2_researchgate.pdf) · [LaTeX](docs/preprint_dmcn_v2_researchgate.tex) | Full v1–v2 neuron architecture, `PDNCv2` local credit assignment, M1/M2/Phase-3 20-seed results, and JSON-backed vector figures (`docs/figures_v2/`). |
| **Companion Paper II: BioBoids Local Learning** | [PDF](docs/preprint_bioboids_researchgate.pdf) · [LaTeX](docs/preprint_bioboids_researchgate.tex) | `v1`–`v8b` local learning study across point vs. dendritic substrates, Variance-Division Dichotomy, NE reset reflex, and mushroom-spine CL (`docs/figures/boids_paper/`). |
| **v1 Preprint: DMCN & PDNC (v1)** | [PDF](docs/preprint_dmcn_researchgate.pdf) · [Markdown](docs/PAPER_DRAFT_DMCN.md) | Original v1 study covering GPU Gram–Cholesky, `95%` ternary encoders, causal self-gating, bilinear composition, and decentralized swarm control. |
| **Architecture & Research Plans** | [v2 Plan](docs/v2/ARCHITECTURE_V2_PLAN.md) · [Emergent Local Learning Notes](docs/RESEARCH_EMERGENT_LOCAL_LEARNING.md) | Design blueprints, ablation tables, and theoretical notes. |
| **Integrity Protocol & Audit Ledger** | [GEMINI.md](GEMINI.md) · [docs/CLAIMS.md](docs/CLAIMS.md) | Mandatory SOP, claim ladder (`IMPLEMENTED` → `GENERALIZES` / `REFUTED`), and legacy audit record. |

---

## Quickstart

### 1. Environment Setup

Requires **Python ≥ 3.11**, `numpy >= 1.26`, and `torch` (CPU or CUDA). Install the package in editable mode:

```bash
pip install -e ./rpn[dev]
# Install PyTorch for your platform (CPU or CUDA): https://pytorch.org/get-started/locally/
```

### 2. Minimal Backprop-Free Example (`DMCNv2` + `PDNCv2`)

```python
import torch
from dmcn_v2 import UnifiedDMCNv2Config, UnifiedDMCNv2Network

# One frozen config — zero .backward(), zero autograd graphs, zero weight transport
cfg = UnifiedDMCNv2Config(seed=42)
net = UnifiedDMCNv2Network([16, 64, 4], cfg)

# Align reciprocal apical feedback wires B_fb locally via antithetic Weight Mirroring
cosines = net.warmup_weight_mirrors(n_steps=20)

x = torch.randn(8, 16)
y_target = torch.randn(8, 4)

# Forward pass + two-pass prospective dendritic settling + Block-OWM plasticity
y_pred, mse = net.learn_step(x, y_target)
assert all(not p.requires_grad for p in net.parameters())
print(f"Alignment cos={cosines[0]:.3f} | output={tuple(y_pred.shape)} | MSE={mse:.4f}")
```

### 3. Run Tests, Integrity Gates & Benchmarks

```bash
# 1. Run active DMCN v1, DMCN/PDNC v2, and BioBoids unit tests (50 tests)
python -m pytest rpn/tests/test_dmcn.py rpn/tests/test_dmcn_v2.py rpn/tests/test_local_boids.py -q

# 2. Run static mechanical integrity gates (lint, results metadata, claims ledger, lock)
python .integrity/run_gates.py --fast

# 3. Reproduce 20-seed pre-registered benchmarks
python rpn/benchmarks/dmcn_v2_m1_plastic_fmnist_benchmark.py --mode test
python rpn/benchmarks/dmcn_v2_m2_pong_rl_v3_benchmark.py --mode test
python rpn/benchmarks/dmcn_v2_phase3_gauntlet_benchmark.py --mode test
python rpn/benchmarks/boids_local_learning_v8_paper_benchmark.py --mode test
python rpn/benchmarks/boids_local_learning_v8b_benchmark.py --mode test
```

---

## Repository Structure

```text
Neuron_v2/
├── rpn/
│   ├── dmcn_v2/                  # Active v2 package: DMCNv2, PDNCv2 & BioBoids
│   │   ├── config.py             #   UnifiedDMCNv2Config & 14 DMCNv2Ablation toggles
│   │   ├── neuron.py             #   UnifiedDendriticLayer (RMS, ZOH spines, dCaAP, lateral comp)
│   │   ├── network.py            #   UnifiedDMCNv2Network & UnifiedDMCNv2ActorCritic
│   │   ├── plasticity.py         #   BlockOWMProjector & CheckpointedGramHead
│   │   ├── topology.py           #   SparseTopologyManager (coordinate-free SET rewiring)
│   │   └── local_boids.py        #   BioBoidsFinalLearner, EfferenceNEResetController & substrates
│   ├── neuron_v2/
│   │   ├── dmcn/                 # v1 DMCN & PDNC reference modules (NumPy + PyTorch)
│   │   ├── core/, crfn/          # Historical / integrity-gate-pinned tracks (see docs/CLAIMS.md)
│   │   └── substrate/            # Complex unit phasor utilities
│   ├── benchmarks/               # Pre-registered 20-seed benchmark & figure generation scripts
│   ├── tests/
│   │   ├── test_dmcn.py          # v1 DMCN/PDNC unit tests
│   │   ├── test_dmcn_v2.py       # v2 DMCN/PDNC unit tests
│   │   ├── test_local_boids.py   # BioBoids local learning unit tests
│   │   └── integrity/            # Locked domain null-control gate tests
│   └── pyproject.toml
├── docs/
│   ├── preprint_dmcn_v2_researchgate.{pdf,tex}   # Companion Paper I
│   ├── preprint_bioboids_researchgate.{pdf,tex}  # Companion Paper II
│   ├── preprint_dmcn_researchgate.{pdf,tex}      # v1 Preprint
│   ├── figures/, figures_v2/                     # JSON-backed publication figures (PNG/SVG/PDF)
│   ├── v2/ARCHITECTURE_V2_PLAN.md                # Unified v2 architectural blueprint
│   └── CLAIMS.md                                 # Legacy audit claim ledger
├── results/                      # Immutable PREREG.md, tuning_log.json & results.json artifacts
├── .integrity/                   # Locked mechanical integrity gates (run_gates.py)
├── .githooks/                    # Pre-commit integrity hook
├── archive/                      # Retired Stage-0 prototype & archived v1 tracks
├── GEMINI.md                     # Research & engineering integrity protocol
├── LICENSE                       # MIT License
└── README.md
```

---

## Research Integrity Framework

Every experiment in this repository is governed by [GEMINI.md](GEMINI.md) and checked mechanically by `.integrity/run_gates.py`:

- **Pre-registration before test runs:** Every benchmark writes `results/<exp_id>/PREREG.md` with frozen protocols, explicit falsifiers, and disjoint validation vs. held-out test seeds (`2000–2019`).
- **Mandatory null controls:** Every claim is evaluated alongside applicable `Untrained`, `Blind`, `Shuffled`, `Majority`, `Random`, `ShuffleApical`, or `Decoupled` controls and unit-tested baselines in the same script.
- **Metadata & tamper locks:** Every `results.json` records git commit, dirty flag, seeds, config, command, and UTC timestamp (`_meta`), and `.integrity/LOCK.sha256` verifies that the gate scripts, rules, and integrity tests remain unmodified.

---

## Citation

If you build on this code, architecture, or empirical benchmarks, please cite the relevant companion preprint:

```bibtex
@misc{prajapati2026dmcnv2,
  title  = {DMCN and PDNC (v1--v2): A Unified Stateful Dendritic Neuron Architecture and Backpropagation-Free Local Learning Framework},
  author = {Prajapati, Shivam},
  year   = {2026},
  url    = {https://github.com/shiva2321/Biological-Machanical-Nuron}
}

@misc{prajapati2026bioboids,
  title  = {BioBoids: Strictly Local, Backpropagation-Free Learning with Decoupled Variance Normalization, Mushroom-Spine Consolidation, and Efference-Copy Resets},
  author = {Prajapati, Shivam},
  year   = {2026},
  url    = {https://github.com/shiva2321/Biological-Machanical-Nuron}
}
```

## License

Released under the [MIT License](LICENSE).
