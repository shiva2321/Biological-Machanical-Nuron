# Pre-registration: boids_local_learning_v6

Written BEFORE any run. Changing anything below after seeing results = a NEW experiment ID (GEMINI.md section 2.2).
Strictly on the **learning/training algorithm track** (zero edits to `DMCNv2` neuron architecture; `v1`–`v5` results remain untouched on record).

- **Claim (one sentence):** Adding (1) **Floor-Bounded CaMKII Momentum** (`denom = sqrt(v_hat) + alpha * RMS(sqrt(v_hat))`) and (2) **Surprise-Gated Dynamic Neuron Recruitment ("Neurogenesis / Silent-Neuron Unsilencing") + Local Mushroom-Spine Consolidation** (`BioBoids-v6`) resolves the `v5` high-dimensional `1/sqrt(v)` background-noise failure across 784D Fashion-MNIST and Depth-4 `DMCNv2` Digits, AND breaks the replay-free continual learning stability-plasticity ceiling at matched capacity (`96` hidden neurons) with zero false-positive spawns on stationary or white-noise controls.
- **Headline task metrics (and direction):**
  1. **Task A (Distractor Noisy XOR):** Held-out test accuracy (`%`, higher better).
  2. **Task B (Depth-4 `load_digits` 10-Class, `[64, 64, 48, 32, 10]`):** Held-out test accuracy (`%`, higher better).
  3. **Task E-v6 (Parameter-Matched `96`-Neuron 3-Task Rotated Digits Continual Learning, 0 replay, 0 task IDs):** Final Task 0 Retention (`%`), Task 2 Accuracy (`%`), and 3-Task Average Accuracy (`%`, higher better), plus **Task G Anti-Timer Spawning Controls** (`0` false spawns on stationary & white noise, adaptive spawns on shift).
  4. **Task F (Real `28x28 = 784D` Fashion-MNIST 10-Class Scaling Stress Test, `[784, 128, 10]`, `404k` synapses, ZERO backprop):** Held-out test accuracy (`%`, higher better).
- **Falsifiers:**
  - **V6-H1 (Floor-Bounded Momentum Fixes Depth-4 & Preserves XOR):** Refuted if `BioBoids-v6 + DMCNv2` fails to reach `>= 95.0%` on Depth-4 Digits (Task B) OR fails to beat `abl_v6_dmcn_no_floor` (`v3` Adam) on Task B OR drops below `98.5%` on Task A (Distractor XOR).
  - **V6-H2 (Real 784D Fashion-MNIST Scaling Breakthrough — Task F):** Refuted if `BioBoids-v6 + DMCNv2` fails to beat BOTH `abl_v6_dmcn_no_floor` (`v3` Adam) by `>= +10.0 pp` AND `abl_v6_dmcn_no_metaplasticity` (raw babbling) AND reach `>= 80.5%` on 10-class 784D Fashion-MNIST using only 1 scalar Dopamine signal per sample.
  - **V6-H3 (Dynamic Spawning + Consolidation Breaks Stability-Plasticity Ceiling — Task E-v6):** Refuted if `BioBoids-v6 + DMCNv2` (starting at `32/96` neurons, recruiting dynamically with zero task IDs) fails to beat BOTH parameter-matched `abl_v6_dmcn_no_spawning_96` AND `base_backprop_adam_cl_96` on 3-Task Average Accuracy, OR fails to achieve `>= 68.0%` 3-Task Average with T2 accuracy `>= 70.0%` (fixing `v5`'s `49.58%` T2 plasticity bottleneck).
  - **V6-H4 (Zero False-Positive Spawning Integrity — Task G):** Refuted if `BioBoids-v6 + DMCNv2` triggers `> 0` false-positive spawns across 20 seeds on Stationary Task 0 OR `> 0` false-positive spawns across 20 seeds on Unlearnable White Noise, OR triggers `< 1.0` mean adaptive spawns on the genuine 3-task shifted stream.

## Frozen protocol
- **Task A (Distractor Noisy XOR):** Identical to `v1`–`v5` (`[8, 24, 2]`, 150 epochs, batch 64).
- **Task B (Depth-4 10-Class Digits):** Identical to `v3`–`v5` (`[64, 64, 48, 32, 10]`, 40 epochs, batch 64).
- **Task E-v6 (Parameter-Matched `96`-Neuron 3-Task Rotated Digits CL: `0° -> 90° -> 180°`, 0 replay, 0 task IDs):**
  - Architecture: `[64, 96, 10]` across ALL methods (Backprop Adam CL, `abl_no_consolidation`, `abl_no_spawning`, and `BioBoids-v6` which starts at `32` active and can recruit up to `96`).
  - Budget: 15 epochs per task (45 epochs total), batch size 64.
- **Task G (Anti-Timer Dynamic Spawning Null Controls):**
  - Identical `BioBoids-v6` hyperparameters and 45-epoch budget evaluated on: (1) Stationary Task 0 digits (`45` epochs, 0 shifts), (2) Pure Gaussian white noise with random uniform labels (`45` epochs), and (3) Genuine 3-task shifted stream (`0° -> 90° -> 180°`).
- **Task F (Real 784D Fashion-MNIST Scaling Test):** Identical to `v5` (`10,000` stratified train / `2,000` disjoint stratified test per seed, `[784, 128, 10]`, 25 epochs, batch 128, GPU).
- **Seeds:** Validation tuning `seeds = [100, 101, 102]` (<= 4 configs per tuned task); Held-out test `seeds = [2000..2019]` (20 independent seeds).
- **Outputs:** `results/boids_local_learning_v6/tuning_log.json` and `results/boids_local_learning_v6/results.json` via `.integrity/results_meta.py`.
