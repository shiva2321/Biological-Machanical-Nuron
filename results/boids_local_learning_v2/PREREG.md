# Pre-registration: boids_local_learning_v2

Written BEFORE any run. Changing anything below after seeing results = a NEW experiment ID (GEMINI.md section 2.2).
Builds directly on findings and failures of `boids_local_learning_v1` (which remains unmodified on record).

- **Claim (one sentence):** Unifying local predictive coding with dual-scalar neuromodulation (`HybridBioBoids-5`: Dopamine task-valence gating + Noradrenaline prediction-surprise gating) within one strictly local, backpropagation-free neuron law enables a single architecture to (a) solve Distractor Noisy XOR and 10-class Digits near Backprop levels, (b) rapidly recover from a mid-episode polarity flip in a damped embodied sensorimotor loop via infant motor babbling + surprise-triggered accommodation, and (c) accelerate post-shock recovery on non-stationary temporal streams—with `DMCNv2` stateful dendritic neurons outperforming regular point neurons across domains.
- **Headline task metrics (and direction):**
  1. **Task 1 (Distractor Noisy XOR, identical to `v1`):** Held-out test accuracy (`%`, higher is better) and cross-seed SD.
  2. **Task 2 (Real `load_digits` 10-class Vision, identical to `v1`):** Held-out test accuracy (`%`, higher is better).
  3. **Task 3v2 (Damped Embodied Baby-Loop Sensorimotor Tracking + Unannounced Polarity Flip):** Pre-shock MAE (`t=100..250`), immediate post-flip recovery MAE (`t=250..330`), and steady post-flip MAE (`t=330..500`, `lower is better`).
  4. **Task 4 (Non-Stationary Stream + 5x Gain & Frequency Shock, identical to `v1`):** Immediate post-shock recovery NMSE (`t=305..360`) and steady post-shock NMSE (`t=360..600`, `lower is better`).
- **Falsifiers (results that would refute specific claims):**
  - **V2-H1 (Distractor XOR + NE annealing):** Refuted if `HybridBioBoids-5 + DMCNv2` fails to reach >= 88% accuracy OR fails to beat `HybridBioBoids-5 + Regular` by >= +5.0 pp on Task 1.
  - **V2-H2 (10-Class Vision unification):** Refuted if `HybridBioBoids-5 + DMCNv2` fails to reach >= 95.0% accuracy on Task 2 OR if `ablate_da_modulation` matches it.
  - **V2-H3 (Embodied Baby-Loop Polarity-Flip Accommodation):** Refuted if `HybridBioBoids-5` fails to achieve BOTH pre-shock MAE < 0.35 AND steady post-flip MAE < 0.40 (beating `ZeroAction`, `Random`, `Blind`, and post-flip `Fixed P-Controller` by >2x), OR if `ablate_ne_surprise` achieves equal or better immediate post-flip recovery (`t=250..330`).
  - **V2-H4 (Surprise-Gated Shock Recovery on Task 4):** Refuted if `HybridBioBoids-5 + DMCNv2` fails to beat `PredBoids-4 + DMCNv2` (`ablate_ne_surprise`) on immediate post-shock NMSE (`t=305..360`) OR fails to beat Persistence (`< 0.0764`) on steady post-shock NMSE (`t=360..600`).

## Frozen protocol
- **Data / environment / constants:**
  - **Task 1 (Distractor Noisy XOR):** Identical to `boids_local_learning_v1` (`N_train=400, N_test=200, d=8`, 2 XOR signal + 6 distractors with std 2.5, global train-only RMS scaling, hidden width 24, 150 epochs, batch 64).
  - **Task 2 (`load_digits` 10-Class Vision):** Identical to `boids_local_learning_v1` (80/20 stratified split per seed, train-only mean centering, hidden dims `[64, 32]`, 40 epochs, batch 64).
  - **Task 3v2 (Damped Embodied Baby-Loop Sensorimotor Tracking + Polarity Flip):**
    - Episode length $T = 500$ steps.
    - Target trajectory: $g_t = 0.85 \cdot \text{sign}(\sin(0.04 t + \phi)) + 0.35 \sin(0.11 t)$ with per-seed random phase $\phi \sim U[0, 2\pi)$ (`ZeroAction` yields MAE ~0.85).
    - Viscoelastic damped 1D limb dynamics:
      $v_{t+1} = 0.45 v_t - 0.15 p_t + 0.95 s(t) \text{clip}(a_t, -1, 1)$,
      $p_{t+1} = \text{clip}(p_t + 0.40 v_{t+1}, -2.2, 2.2)$,
      with unannounced polarity flip $s(t) = +1$ for $t < 250$ and $s(t) = -1$ for $t \ge 250$.
    - Local proprioceptive + target observation: $o_t = [p_t, v_t, g_t - p_t, g_t] \in \mathbb{R}^4$.
    - Infant Motor Babbling protocol (shared identically by `HybridBioBoids-5`, `PredBoids-4`, and `Online Backprop Forward-Model` baseline): for $t < 50$, gentle motor babbling $a_t \sim U[-0.8, 0.8]$; for $t \ge 50$, active inference selects $a \in \{-1.0, -0.5, 0.0, 0.5, 1.0\}$ minimizing predicted $|\hat{p}_{t+1} - g_t|$ plus NE-scaled exploratory babbling $\mathcal{N}(0, (\sigma_0 \cdot \text{ne\_scale})^2)$ so disequilibrium triggers re-probing.
    - Local forward model learns strictly from observed body transition $([p_t, v_t, a_t] \to [p_{t+1}, v_{t+1}])$ — ZERO oracle target action!
  - **Task 4 (Non-Stationary Stream + 5x Gain & Frequency Shock):** Identical to `boids_local_learning_v1` ($T = 600$, shock at $t = 300$: amplitude $1 \to 5$, frequencies shifted $1.35\times, 0.75\times$). Reports pre-shock ($t \in [150, 300)$), immediate post-shock recovery ($t \in [305, 360)$), and steady post-shock ($t \in [360, 600)$) causal NMSE.
- **Seeds:**
  - Tuning / validation seeds: `[100, 101, 102]` (3 seeds, disjoint from test).
  - Held-out test seeds: `[2000, 2001, ..., 2019]` (20 independent seeds).

## Controls, ablations, and baselines (run in the same script)
- **Null controls:**
  - Task 1 & 2: Majority, Blind, Untrained, plus `HybridBioBoids-5` causal ablations (`ablate_predictive_term`, `ablate_ne_surprise`, `ablate_da_modulation`).
  - Task 3v2: `ZeroAction`, `Random`, `Blind_Hybrid5`, `Fixed_P_Controller` ($a = \text{clip}(1.8(g-p), -1, 1)$), `abl_hybrid5_no_ne_surprise`, `abl_hybrid5_dmcn_no_spines`.
  - Task 4: `PredictZero`, `Persistence`, `ShuffledTime`, `abl_hybrid5_no_ne_surprise`, `abl_hybrid5_dmcn_no_spines`, `abl_hybrid5_dmcn_no_rms`.
- **Strong baselines:**
  - Task 1 & 2: Matched `Backprop Adam MLP` + `v1 NeuroBoids-4` (run in the same script!).
  - Task 3v2: Matched `Online Backprop Adam Forward-Model Active Inference` (identical 50-step babbling + active inference action selection, Adam optimizer on `[3, 16, 2]` MLP).
  - Task 4: `Online AR(8) RLS` (forgetting factor `0.985`).

## Tuning budget
- Maximum **4 hyperparameter configurations** per task on validation seeds `[100, 101, 102]` only.
- All tried validation configs logged to `results/boids_local_learning_v2/tuning_log.json` with compliant `_meta`.

## Reporting
- Results file with run metadata: `results/boids_local_learning_v2/results.json` (written via `.integrity/results_meta.py`).
- All positive, negative, ablation, and null-control results reported alongside `v1` findings.
