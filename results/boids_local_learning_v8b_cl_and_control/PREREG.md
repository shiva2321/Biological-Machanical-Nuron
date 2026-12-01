# Pre-registration: boids_local_learning_v8b_cl_and_control

Written BEFORE any run. Changing anything below after seeing results = a NEW experiment ID (GEMINI.md section 2.2).
Targeted paper-readiness follow-up to `boids_local_learning_v8_paper` addressing the exact two loose ends exposed in `v8`:
1. **Task E (`96`-neuron 3-Task Rotated Digits CL, 0 replay, 0 task IDs):** Run `BioBoidsFinalLearner` with **`step_mode="adam"`** (where normalized $O(1)$ steps match the mushroom-spine consolidation spring scale) AND a scale-matched **`step_mode="raw"`** consolidation config directly in the same script against fairly tuned `Backprop Adam`, boundary-free `Backprop SI` (Zenke et al. 2017), and task-boundary-oracle exact-Fisher `Backprop EWC` (Kirkpatrick et al. 2017).
2. **Tasks C1 (1D Polarity Flip) & C2 (2D 180° Motor Inversion):** Fairly validation-tune `Online Backprop (no NE)` and `Online Backprop + EXACT SAME EfferenceNEResetController` over `lr in [0.005, 0.01, 0.02, 0.04]` on validation seeds `[100, 101, 102]` so the backprop embodied baselines are demonstrably well-tuned (not handicapped by a fixed `lr=0.04`).

- **Claim (one sentence):** Inside the exact same unified `BioBoidsFinalLearner` class without modifying any neuron architecture, (1) matching consolidation spring scale to the step mode (`step_mode="adam"` on dense 64D Task E, and RMS-scaled pull on `step_mode="raw"`) recovers `>= 68%` 3-task Continual Learning accuracy—outperforming fairly tuned boundary-free `Backprop SI` without replay or task boundaries—and (2) `BioBoidsFinal + DMCNv2` continues to decisively outperform fairly LR-tuned `Online Backprop + NE Reset` on both 1D and 2D embodied motor inversions.
- **Falsifiers:**
  - **V8B-H1 (Task E Scale-Matched Consolidation vs. SI & EWC):** Refuted if boundary-free `BioBoidsFinal + DMCNv2 (adam)` (`96` hidden neurons, 0 replay, 0 task IDs) fails to reach `>= 68.0%` 3-task average accuracy OR fails to beat boundary-free `Backprop SI (96)` by `>= +5.0 pp` in the same script (and we report plainly how it compares to task-boundary-oracle `Backprop EWC`).
  - **V8B-H2 (Task E Root-Cause Verification on `step_mode="raw"`):** Refuted if scale-matching `consol_stiffness` & `consol_anchor_pull` for `step_mode="raw"` fails to recover `>= +20.0 pp` over `v8`'s collapsed `39.62%` (i.e. `>= 60.0%`) and beat `abl_no_consol` (`~63.7%`) on Task E.
  - **V8B-H3 (Embodied Control vs. Fairly LR-Tuned Online Backprop + NE Reset):** Refuted if `BioBoidsFinal + DMCNv2` fails to beat LR-tuned `Online Backprop + NE Reset` on BOTH Task C1 (`steady MAE` and recovery count) AND Task C2 (`steady err` and recovery count).

## Frozen protocol
- **Task E (`[64, 96, 10]`, 15 epochs/task, 0 replay, 0 task IDs, Rotated Digits `0° -> 90° -> 180°`):**
  - Baselines (same exact implementations unit-tested in `test_local_boids.py`):
    - `base_backprop_adam_cl_96`: Adam `lr=3e-3`, `c_si=0.0`.
    - `base_backprop_si_cl_96`: Boundary-free online SI, `c_si` tuned over `[0.1, 0.5, 2.0, 8.0]` on validation seeds `[100, 101, 102]`.
    - `base_backprop_ewc_oracle_boundary_96`: Exact per-sample Fisher Online EWC WITH **declared task-boundary oracle**, `lam_ewc` tuned over `[20.0, 100.0, 400.0, 1500.0]` on validation seeds `[100, 101, 102]`.
  - Unified local learner (`BioBoidsFinalLearner`, zero autograd, zero backprop, zero task boundaries):
    - `bioboids_final_dmcn_v2_adam_96` & `bioboids_final_regular_adam_96`: `step_mode="adam"` + `SNR^2` consolidation (`lr, stiffness, pull` tuned over 4 configs on `[100..102]`).
    - `bioboids_final_dmcn_v2_raw_scaled_96`: `step_mode="raw"` + `SNR^2` consolidation with small raw-scale `stiffness, pull` tuned over 4 configs on `[100..102]`.
    - Ablations: `abl_final_dmcn_adam_no_consol_96` and `abl_final_dmcn_raw_no_consol_96`.
- **Tasks C1 (1D Polarity Flip) & C2 (2D 180° Motor Inversion):**
  - `base_online_backprop_no_ne` & `base_online_backprop_with_ne`: Adam LR tuned independently on validation seeds `[100, 101, 102]` over `lr in [0.005, 0.01, 0.02, 0.04]` (maximizing pre+post stability / minimizing post-flip steady error).
  - `bioboids_final_dmcn_v2`, `bioboids_final_regular`, `abl_final_dmcn_no_ne_reset`, `ctrl_fixed_p`, `ctrl_zero_action`: exact same frozen configs as `v8`.
- **Seeds:** Validation tuning `[100, 101, 102]`; Held-out test `[2000..2019]` (20 independent seeds).
- **Outputs:** `results/boids_local_learning_v8b_cl_and_control/tuning_log.json` and `results/boids_local_learning_v8b_cl_and_control/results.json` via `.integrity/results_meta.py`.
