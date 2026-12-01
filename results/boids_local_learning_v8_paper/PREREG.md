# Pre-registration: boids_local_learning_v8_paper

Written BEFORE any run. Changing anything below after seeing results = a NEW experiment ID (GEMINI.md section 2.2).
Paper-readiness consolidation experiment evaluating **ONE unified final strictly local trainer (`BioBoidsFinalLearner`)** across all 7 domains with all three reviewer-critical upgrades:
1. **Dedicated Continual-Learning Backprop Baselines on Task E:** Boundary-free **Synaptic Intelligence (SI)** AND task-boundary-oracle **Online EWC** alongside naive Backprop Adam.
2. **Fair Embodied Control Baseline on Tasks C1 & C2:** **Online Backprop Adam armed with the EXACT SAME `EfferenceNEResetController`** (cleanly separating the general NE Reset Reflex gain from local predictive coding + `DMCNv2` spines).
3. **Full Official `60,000`-Train / `10,000`-Test `28x28` Fashion-MNIST (`Task F`)** on GPU, evaluating both `step_mode="raw"` and `step_mode="adam"` side-by-side inside the exact same unified trainer!

- **Claim (one sentence):** A single unified backpropagation-free local trainer (`BioBoidsFinalLearner`) decouples raw/variance-normalized step modes from selective per-synapse `SNR^2` mushroom-spine consolidation and efference-copy phasic NE reset—achieving competitive performance across 7 domains (including full 60k Fashion-MNIST), matching or beating dedicated Continual-Learning Backprop baselines (SI & EWC) without replay or task boundaries, and demonstrating that its Phasic NE Reset Reflex rescues both local predictive and Online Backprop controllers during unannounced 1D/2D motor inversions while `DMCNv2` spines retain a decisive stability/speed edge.
- **Falsifiers:**
  - **P-H1 (Unified Trainer Preserves Variance-Division Dichotomy on Tasks A, B, F):** Refuted if `BioBoidsFinal (adam)` fails to beat `BioBoidsFinal (raw)` on 8D Distractor XOR (`>= 98.5%`) OR if `BioBoidsFinal (raw)` fails to beat `BioBoidsFinal (adam)` by `>= +8.0 pp` on full `60,000`-sample Fashion-MNIST AND reach `>= 81.0%` on full `60k` Fashion-MNIST (`DMCNv2`) AND `>= 95.0%` on Depth-4 Digits (`DMCNv2`).
  - **P-H2 (Embodied Decomposition — NE Reset vs. Substrate on Tasks C1 & C2):** Refuted if `BioBoidsFinal + DMCNv2` drops below `19/20` recoveries on Task C1 (`steady < 0.25`) or `19/20` on Task C2 (`steady < 0.25`), OR fails to beat `Online Backprop + NE Reset` on steady post-flip tracking error on Task C2 (2D).
  - **P-H3 (Continual Learning vs. Dedicated SI & EWC Baselines on Task E):** Refuted if boundary-free `BioBoidsFinal + DMCNv2` (`96` hidden neurons, `step_mode="raw"` + `SNR^2` consolidation, 0 replay, 0 task IDs) fails to reach `>= 68.0%` 3-Task Average Accuracy OR fails to beat boundary-free `Backprop SI (96)` (and we report plainly how it compares to task-boundary-oracle `Backprop EWC`).
  - **P-H4 (Shock Forecasting Preservation on Task D):** Refuted if `BioBoidsFinal + DMCNv2` exceeds `imm NMSE 0.038` or `steady NMSE 0.028`.

## Frozen protocol
- **Tasks A, B, C1, C2, D, E:** Identical datasets, splits, architectures, and budgets to `v7`.
  - On **Task C1 & C2**, `base_online_backprop_with_ne` uses the EXACT SAME `EfferenceNEResetController` instance configuration (`efference_norm_floor=0.30, ne_reset_thresh=2.2, ne_reset_streak=2, ne_rebabble_steps=22/24, ne_min_abs_surprise=0.35`) and decays its readout layer by `0.55` upon NE reset fire (100% matched to `BioBoidsFinal`!).
  - On **Task E (`[64, 96, 10]`, 15 epochs/task, 0 replay, 0 task IDs):**
    - `base_backprop_adam_cl_96`: Adam `lr=3e-3`.
    - `base_backprop_si_cl_96`: Boundary-free online Synaptic Intelligence (Zenke et al. 2017), path integral $\omega_k$ updated continuously and consolidated into $\Omega_k$ every epoch (zero task boundary oracle!), tuned `c_si` on validation seeds `[100, 101, 102]`.
    - `base_backprop_ewc_oracle_boundary_96`: Online EWC (Kirkpatrick et al. 2017) WITH **declared task-boundary oracle** (computes empirical diagonal Fisher on current task at exact task boundaries `t=0->1, 1->2`), tuned `lambda_ewc` on validation seeds `[100, 101, 102]`.
- **Task F (FULL Official `60,000`-Train / `10,000`-Test Fashion-MNIST, `[784, 128, 10]`, GPU):**
  - Full `60,000` training images (`28x28 = 784`), evaluated on full `10,000` official test images, centered by train-split mean only.
  - `25` epochs, batch size `256`, 20 independent initialization/shuffle seeds `[2000..2019]`.
  - Evaluated methods: `ctrl_majority`, `ctrl_blind`, `ctrl_untrained_dmcn_readout`, `base_linear_delta`, `base_backprop_mlp` (Adam `1e-3`), `bioboids_final_dmcn_v2_raw`, `bioboids_final_regular_raw`, `bioboids_final_dmcn_v2_adam`.
- **Seeds:** Validation tuning `seeds = [100, 101, 102]` (<= 4 configs per tuned method, including SI & EWC baselines!); Held-out test `seeds = [2000..2019]` (20 independent seeds).
- **Outputs:** `results/boids_local_learning_v8_paper/tuning_log.json` and `results/boids_local_learning_v8_paper/results.json` via `.integrity/results_meta.py`.
