# Pre-registration: boids_local_learning_v5

Written BEFORE any run. Changing anything below after seeing results = a NEW experiment ID (GEMINI.md section 2.2).
Strictly on the **learning/training algorithm track** (zero edits to `DMCNv2` neuron architecture; `v1`–`v4` results remain untouched on record).

- **Claim (one sentence):** Combining (1) **CaMKII Coherence-Gated Metaplasticity** (`step = c_ij^p * m_hat / sqrt(v_hat)`), (2) **Absolute-Floored Efference-Copy Phasic NE Reset** (`surprise_mag > ne_min_abs_surprise`), and (3) **Coherence-Weighted Local Mushroom-Spine Consolidation** (`BioBoids-v5`) resolves both remaining `v3`/`v4` weaknesses (Depth-4 `DMCNv2` noise amplification and 1D pre-flip false NE triggers) AND scales single-scalar backpropagation-free learning to real `28x28` (`784D`, `100k–400k` synapse) Fashion-MNIST vision.
- **Headline task metrics (and direction):**
  1. **Task A (Distractor Noisy XOR):** Held-out test accuracy (`%`, higher better).
  2. **Task B (Depth-4 `load_digits` 10-Class, `[64, 64, 48, 32, 10]`):** Held-out test accuracy (`%`, higher better).
  3. **Task C1 (1D Damped Square-Wave Polarity Flip):** Pre-flip MAE (`t=100..250`), steady post-flip MAE (`t=330..500`, lower better), and recovery count (`<0.35 / 20`).
  4. **Task C2 (2D Embodied Reaching + 180° Motor Inversion):** Steady post-flip 2D error (`t=330..500`, lower better) and recovery count (`<0.45 / 20`).
  5. **Task E (3-Task Rotated Digits Continual Learning, 0 replay, 0 task IDs):** Final Task 0 Retention (`%`) and 3-Task Average Accuracy (`%`, higher better).
  6. **Task F (NEW — Real `28x28 = 784D` Fashion-MNIST 10-Class Scaling Stress Test, `[784, 128, 10]`):** Held-out test accuracy (`%`, higher better).
- **Falsifiers:**
  - **V5-H1 (CaMKII Coherence Gate on Depth-4 Task B & Task A):** Refuted if `BioBoids-v5 + DMCNv2` fails to beat `abl_v5_dmcn_no_camkii_gate` (`v3` ungated) on Depth-4 Task B OR fails to reach `>= 94.5%` on Task B (`DMCNv2`) OR drops below `98.5%` on Task A (`DMCNv2`).
  - **V5-H2 (Absolute-Floored NE Reset on 1D Task C1 & 2D Task C2):** Refuted if `BioBoids-v5 + DMCNv2` fails to keep `pre_mae < 0.14` AND achieve `steady_mae < 0.30` with `>= 18/20` recoveries on Task C1, OR drops below `19/20` recoveries on Task C2.
  - **V5-H3 (Coherence-Weighted Consolidation on Task E):** Refuted if `BioBoids-v5 + DMCNv2` fails to beat `abl_v5_dmcn_no_consolidation` by `>= +5.0 pp` on T0 Retention AND achieve `>= 60.0%` 3-Task Average Accuracy.
  - **V5-H4 (Real 784D Fashion-MNIST Scaling Stress Test — Task F):** Refuted if single-scalar `BioBoids-v5` (`DMCNv2` or `Regular`) fails to reach `>= 78.0%` test accuracy on 10-class `28x28` Fashion-MNIST OR fails to beat `ctrl_untrained_dmcn_readout` by `>= +5.0 pp` OR if `BioBoids-v5 + DMCNv2` fails to beat `abl_v5_dmcn_no_camkii_gate`.

## Frozen protocol
- **Tasks A, B, C1, C2, E:** Identical datasets, splits, budgets, and physics to `v3`/`v4`.
- **Task F (Real 784D Fashion-MNIST Scaling Stress Test):**
  - Source: official `torchvision.datasets.FashionMNIST` cached locally (`28x28 = 784` grayscale pixels scaled to `[0, 1]`).
  - Per seed: stratified draw of `N_train = 10,000` samples from the 60,000 official train split, evaluated on a disjoint stratified draw of `N_test = 2,000` samples from the 10,000 official test split. Centered using train-split pixel mean only (zero leakage).
  - Architecture: `[784, 128, 10]` (Regular: `~102k` params; `DMCNv2`: `~404k` params), 25 epochs, batch size `128`, executed on CUDA (RTX 3060) with deterministic seeding per seed.
  - Controls & Baselines: `ctrl_majority`, `ctrl_blind`, `ctrl_untrained_dmcn_readout`, `base_linear_delta`, `base_backprop_mlp` (matched `[784, 128, 10]`, 25 epochs, Adam `lr=1e-3`), `abl_v5_dmcn_no_camkii_gate`, `abl_v5_dmcn_no_metaplasticity`.
- **Seeds:** Validation tuning `seeds = [100, 101, 102]` (<= 4 configs per tuned task); Held-out test `seeds = [2000..2019]` (20 independent seeds).
- **Outputs:** `results/boids_local_learning_v5/tuning_log.json` and `results/boids_local_learning_v5/results.json` via `.integrity/results_meta.py`.
