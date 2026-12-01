# Pre-registration: boids_local_learning_v7

Written BEFORE any run. Changing anything below after seeing results = a NEW experiment ID (GEMINI.md section 2.2).
Grand unified evaluation of **`BioBoids-v7`** (the distilled 5-rule strictly local, backpropagation-free learning algorithm using **Pure CaMKII Synaptic Momentum** without `1/sqrt(v)` division, **Distributed Local Mushroom-Spine Consolidation**, and **Absolute-Floored Efference-Copy NE Reset**), strictly on the learning-algorithm track (zero edits to `DMCNv2` neuron architecture).

- **Claim (one sentence):** Removing `1/sqrt(v_ij)` variance division in favor of **Pure CaMKII Synaptic Momentum** (`m_ij = beta * m_ij + (1-beta) * raw_g_ij`), unified with Distributed Local Mushroom-Spine Consolidation and Absolute-Floored Efference NE Reset (`BioBoids-v7`), achieves a single backpropagation-free local learning law that simultaneously excels across 8D Distractor XOR, Depth-4 10-Class Digits, 1D & 2D Embodied Motor Inversions, 5x Gain-Shock Forecasting, Replay-Free 3-Task Continual Learning, and real `784D` (`28x28`, `404k`-synapse) Fashion-MNIST vision—with `DMCNv2` dendritic neurons outperforming regular point neurons across domains.
- **Headline task metrics (and direction):**
  1. **Task A (Distractor Noisy XOR):** Held-out test accuracy (`%`, higher better).
  2. **Task B (Depth-4 `load_digits` 10-Class, `[64, 64, 48, 32, 10]`):** Held-out test accuracy (`%`, higher better).
  3. **Task C1 (1D Damped Square-Wave Polarity Flip):** Steady post-flip MAE (`lower better`) & recovery count (`<0.35 / 20`).
  4. **Task C2 (2D Embodied Reaching + 180° Motor Inversion):** Steady post-flip 2D error (`lower better`) & recovery count (`<0.45 / 20`).
  5. **Task D (Non-Stationary Stream + 5x Gain & Frequency Shock):** Immediate (`305..360`) and steady (`360..600`) post-shock causal NMSE (`lower better`).
  6. **Task E (Parameter-Matched 96-Neuron 3-Task Rotated Digits CL, 0 replay, 0 task IDs):** Final Task 0 Retention (`%`) & 3-Task Average Accuracy (`%`, higher better).
  7. **Task F (Real `28x28 = 784D` Fashion-MNIST 10-Class, `[784, 128, 10]`, `404k` synapses, ZERO backprop):** Held-out test accuracy (`%`, higher better).
- **Falsifiers:**
  - **V7-H1 (Pure CaMKII Momentum Fixes Depth-4 & Preserves Distractor XOR):** Refuted if `BioBoids-v7 + DMCNv2` fails to reach `>= 95.5%` on Depth-4 Digits (Task B) OR fails to reach `>= 96.0%` on Distractor XOR (Task A) OR fails to beat `abl_v7_dmcn_no_momentum` on Task A or Task B.
  - **V7-H2 (Real 784D Fashion-MNIST Scaling Breakthrough — Task F):** Refuted if `BioBoids-v7 + DMCNv2` fails to reach `>= 81.0%` on 10-class 784D Fashion-MNIST (1 scalar Dopamine per sample, zero backprop) OR fails to beat BOTH `abl_v7_dmcn_no_momentum` (`~79.9%`) AND `base_linear_delta` (`~79.1%`) AND `ctrl_untrained_dmcn_readout` (`~76.7%`).
  - **V7-H3 (Unified Embodied & Shock Preservation — Tasks C1, C2, D):** Refuted if `BioBoids-v7 + DMCNv2` drops below `19/20` recoveries on Task C1 (`steady < 0.25`), drops below `19/20` on Task C2 (`steady < 0.25`), or exceeds `imm NMSE 0.040` / `steady NMSE 0.030` on Task D.
  - **V7-H4 (Continual Learning Without Replay — Task E):** Refuted if `BioBoids-v7 + DMCNv2` (`96` hidden neurons, 0 replay, 0 task IDs) fails to reach `>= 71.0%` 3-Task Average Accuracy OR fails to beat `base_backprop_adam_cl_96` by `>= +14.0 pp` AND beat `abl_v7_dmcn_no_consolidation_96` by `>= +20.0 pp`.

## Frozen protocol
- Identical frozen datasets, splits, architectures, training budgets, null controls, and strong baselines to `v3`–`v6` across all 7 tasks (`A, B, C1, C2, D, E, F`), run in one unified script.
- **Seeds:** Validation tuning `seeds = [100, 101, 102]` (<= 4 configs per tuned task); Held-out test `seeds = [2000..2019]` (20 independent seeds).
- **Outputs:** `results/boids_local_learning_v7/tuning_log.json` and `results/boids_local_learning_v7/results.json` via `.integrity/results_meta.py`.
