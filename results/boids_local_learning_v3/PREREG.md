# Pre-registration: boids_local_learning_v3

Written BEFORE any run. Changing anything below after seeing results = a NEW experiment ID (GEMINI.md section 2.2).
Dedicated to the **learning/training algorithm track** (`BioBoids-v3`): zero edits to `DMCNv2` neuron architecture; `v1` and `v2` results remain untouched on record.

- **Claim (one sentence):** Upgrading our strictly local, backpropagation-free training algorithm with (1) per-synapse local metaplasticity (CaMKII momentum + homeostatic RMS scaling), (2) a decoupled phasic Noradrenaline Network-Reset Reflex, and (3) boundary-free local mushroom-spine synaptic consolidation (`BioBoids-v3`) directly resolves the measured failure modes of `v2`—improving noisy relational credit assignment, depth-4 visual scaling, 1D and 2D embodied polarity-flip recovery, shock-stream stability, and replay-free continual learning on both Regular Point Neurons and `DMCNv2` Dendritic Neurons.
- **Headline task metrics (and direction):**
  1. **Task A (Distractor Noisy XOR, identical to `v1`/`v2`):** Held-out test accuracy (`%`, higher better) and cross-seed SD.
  2. **Task B (Depth-4 `load_digits` 10-Class Vision, `[64, 64, 48, 32, 10]`):** Held-out test accuracy (`%`, higher better).
  3. **Task C1 (1D Damped Embodied Polarity Flip, identical to `v2` Task 3v2):** Steady post-flip MAE (`t=330..500`, lower better) and recovery rate (`seeds < 0.35 / 20`).
  4. **Task C2 (2D Embodied Reaching + Unannounced 180° Motor Inversion):** Pre-flip (`t=100..250`) and steady post-flip (`t=330..500`) 2D Euclidean tracking error (`lower better`) and recovery rate (`seeds < 0.45 / 20`).
  5. **Task D (Non-Stationary Stream + 5x Gain & Frequency Shock, identical to `v1`/`v2`):** Immediate post-shock (`t=305..360`) and steady post-shock (`t=360..600`) causal NMSE (`lower better`).
  6. **Task E (3-Task Rotated Digits Continual Learning: `0° -> 90° -> 180°`, 0 replay, 0 task IDs):** Final Task 0 Retention (`%`) and 3-Task Average Accuracy (`%`, higher better).
- **Falsifiers (results that would refute specific learning-algorithm claims):**
  - **V3-H1 (Local Metaplasticity on Task A & Depth-4 Task B):** Refuted if `BioBoids-v3` fails to beat `ablate_metaplasticity` on BOTH Task A (`DMCNv2`) AND Depth-4 Task B (`DMCNv2` or `Regular`), OR fails to reach `>= 96.0%` on Task A (`DMCNv2`) or `>= 93.0%` on Depth-4 Task B (`DMCNv2`).
  - **V3-H2 (Phasic NE Network-Reset Reflex on Task C1 1D & Task C2 2D):** Refuted if `BioBoids-v3 + DMCNv2` fails to achieve steady post-flip MAE `< 0.30` and `>= 18/20` recoveries on Task C1 (1D), OR fails to achieve steady post-flip 2D error `< 0.45` and `>= 16/20` recoveries on Task C2 (2D), OR fails to beat `ablate_ne_reset` by `> 2x`.
  - **V3-H3 (Decoupled NE Regression Stability on Task D):** Refuted if `BioBoids-v3 + DMCNv2` fails to achieve `imm-shock NMSE < 0.045` (fixing `v2`'s `0.0835` overshoot) AND `steady-shock NMSE < 0.035`.
  - **V3-H4 (Local Mushroom-Spine Consolidation on Task E Continual Learning):** Refuted if `BioBoids-v3` fails to improve Task 0 Retention by `>= +3.0 pp` over `ablate_consolidation` without collapsing 3-Task Average Accuracy below `ablate_consolidation`.

## Frozen protocol
- **Task A (Distractor Noisy XOR):** Identical to `v1`/`v2` (`N_train=400, N_test=200, d=8`, 2 XOR + 6 noise std 2.5, train-only scalar RMS, `[8, 24, 2]`, 150 epochs, batch 64).
- **Task B (Depth-4 10-Class Digits):** Same stratified 80/20 split of `load_digits` per seed, train-only mean centering, 4 weight layers `[64, 64, 48, 32, 10]`, 40 epochs, batch 64.
- **Task C1 (1D Damped Embodied Polarity Flip):** Identical to `v2` Task 3v2 ($T=500$, flip at $t=250$, 50-step infant babbling, hidden width 16). When `BioBoids-v3` fires its phasic NE reset reflex (`in_rebabble=True`), the agent executes full-range exploratory motor babbling $a_t \sim U[-0.85, 0.85]$ for `ne_rebabble_steps` steps.
- **Task C2 (2D Embodied Reaching + 180° Motor Inversion):**
  - Episode length $T=500$. Target $g_t = (0.85 \sin(0.05 t + \phi_x), 0.85 \cos(0.07 t + \phi_y))$ with random phases $\phi_x, \phi_y \sim U[0, 2\pi)$.
  - 2D damped limb: $v_{t+1} = 0.45 v_t - 0.15 p_t + 0.95 s(t) \text{clip}(a_t, -1, 1)$, $p_{t+1} = \text{clip}(p_t + 0.40 v_{t+1}, -2.2, 2.2)$, with $s(t)=+1$ for $t<250$ and $s(t)=-1$ for $t\ge 250$.
  - 60-step initial 2D motor babbling $a_t \sim U[-0.8, 0.8]^2$; active inference chooses among 9 discrete 2D actions $\{-1, 0, +1\}^2$ using strictly local forward model (`[6, 24]`, `pred_dim_0=4`); NE reset triggers full-range 2D re-babbling. Zero oracle actions!
- **Task D (Non-Stationary Stream + 5x Shock):** Identical to `v1`/`v2` ($T=600$, shock at $t=300$, `allow_reset_reflex=False` or bounded `ne_lr_cap` for continuous regression—explicitly tested with `allow_reset_reflex=False` for pure signal observation vs embodied action!).
- **Task E (3-Task Rotated Digits Continual Learning):**
  - Stratified 80/20 split per seed of `load_digits` reshaped to `8x8`.
  - Task 0: `0°` rotation; Task 1: `90°` CCW (`np.rot90(..., k=1)`); Task 2: `180°` (`np.rot90(..., k=2)`). Train-only mean centering computed on Task 0 train split (zero future/test leakage!).
  - Architecture: `[64, 64, 10]`, trained sequentially 15 epochs per task (batch 64), ZERO replay buffer, ZERO task IDs at test time.
- **Seeds:**
  - Tuning / validation seeds: `[100, 101, 102]` (3 seeds, disjoint from test).
  - Held-out test seeds: `[2000, 2001, ..., 2019]` (20 independent seeds).

## Controls, ablations, and baselines (all run in the same script)
- **Null controls:** Majority, Blind, ZeroAction, Random, Fixed-P (1D & 2D), Persistence, PredictZero, ShuffledTime.
- **Causal ablations:** `ablate_metaplasticity` (Tasks A, B), `ablate_ne_reset` (Tasks C1, C2, D), `ablate_consolidation` (Task E).
- **Strong baselines:** Matched `Backprop Adam MLP` (Tasks A, B, E), `Online Backprop Active Inference` (Tasks C1, C2), `Online AR(8) RLS` (Task D), and `v2 HybridBioBoids-5` reference (Tasks A, B).

## Tuning budget
- Maximum **4 hyperparameter configurations** per task on validation seeds `[100, 101, 102]` only, logged to `results/boids_local_learning_v3/tuning_log.json`.

## Reporting
- Compliant 20-seed results file: `results/boids_local_learning_v3/results.json` (via `.integrity/results_meta.py`).
- All positive, negative, ablation, and null-control outcomes reported plainly.
