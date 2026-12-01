# Pre-registration: boids_local_learning_v4

Written BEFORE any run. Changing anything below after seeing results = a NEW experiment ID (GEMINI.md section 2.2).
Directly tests the two algorithmic fixes to `BioBoids-v3` (`boids_local_learning_v3`):
1. **Row-wise dendritic metaplasticity** (`row_wise_rms=True`) to fix `DMCNv2` Depth-4 Digit regression (`92.43%` in `v3`).
2. **Efference-copy normalized surprise** (`efference_norm_floor=0.30`) to eliminate false-positive NE resets on 1D square-wave jumps (`pre_mae 0.310`, `6/20` recovery in `v3`).

- **Claim (one sentence):** Row-wise dendritic metaplasticity and efference-copy normalized Noradrenaline surprise (`BioBoids-v4`) resolve both remaining `v3` failure modes—restoring Depth-4 `DMCNv2` classification (`>= 95.0%`) and 1D square-wave polarity-flip recovery (`pre < 0.16`, `steady < 0.35`, `>= 16/20` recoveries)—while preserving `v3`'s Distractor XOR (`>= 98.5%`), 2D inversion (`>= 19/20`), and replay-free Continual Learning gains.
- **Falsifiers:**
  - **V4-H1 (Depth-4 Metaplasticity Fix on Task B):** Refuted if `BioBoids-v4 + DMCNv2` fails to reach `>= 95.0%` OR fails to beat `abl_v4_per_synapse_rms` (`v3` style) on Depth-4 Digits (`[64, 64, 48, 32, 10]`).
  - **V4-H2 (1D Efference-Normalized NE Reset on Task C1):** Refuted if `BioBoids-v4 + DMCNv2` fails to keep `pre_mae < 0.16` OR fails to achieve steady post-flip `MAE < 0.35` with `>= 16/20` recoveries (`< 0.35`), OR fails to beat `abl_v4_no_efference_norm` (`v3` style) and `abl_v4_no_ne_reset`.
  - **V4-H3 (Preserved Gains on Task A, C2, E):** Refuted if `BioBoids-v4 + DMCNv2` drops below `98.5%` on Task A (Distractor XOR), drops below `19/20` recoveries on Task C2 (2D Inversion), or fails to beat `abl_v4_no_consolidation` by `>= +4.0 pp` T0 Retention on Task E.

## Frozen protocol
- Identical datasets, splits, architectures, budgets, controls, and baselines to `boids_local_learning_v3` on Tasks A, B, C1, C2, and E.
- **Seeds:** Validation tuning `seeds = [100, 101, 102]` (<= 4 configs per tuned task); Held-out test `seeds = [2000..2019]` (20 independent seeds).
- **Outputs:** `results/boids_local_learning_v4/tuning_log.json` and `results/boids_local_learning_v4/results.json` via `.integrity/results_meta.py`.
