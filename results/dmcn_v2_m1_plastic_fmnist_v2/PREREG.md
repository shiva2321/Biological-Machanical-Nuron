# Pre-registration: dmcn_v2_m1_plastic_fmnist_v2

Written BEFORE running `dmcn_v2_m1_plastic_fmnist_v2`. Follow-up to `dmcn_v2_m1_plastic_fmnist` (immutable at `results/dmcn_v2_m1_plastic_fmnist/results.json`), fixing the sole null-control bug where `null_shuffled_labels` previously permuted labels *within* each class pair `{c0, c1}` (leaking 5-pair identity and giving `39.85%`). Here `null_shuffled_labels` permutes `y_tr` globally across all 10 classes prior to task streaming. Uses the already validation-selected `c4_dense_1blk_owm` (`val seed = 999`, zero additional tuning) and the post-fix `dmcn_v2` codebase (elementwise `grad_clip`).

- **Claim (one sentence):** On boundary-free, replay-free 5-pair `Split-FashionMNIST` (`d_hid = 256`, 1 pass/pair, 0 task IDs, 0 `.backward()`), `UnifiedDMCNv2Network` with plastic hidden Layer 1 (`c4_dense_1blk_owm`) achieves `>= 80.5%` 10-class accuracy, matches its frozen-L1 counterpart within `0.5 pp`, retains `>= 75.0%` on Pair 0, and keeps all 4 null controls (including globally shuffled labels) `<= 15.0%`.
- **Headline task metric (and direction):** 10-class held-out test accuracy (%) after sequential streaming over all 5 class pairs (higher is better).
- **Falsifier:** Across 20 held-out test seeds `[2000..2019]`, **REFUTED** if:
  1. `dmcn_v2_plastic_l1_acc` mean `< 80.5%`, OR
  2. `dmcn_v2_plastic_l1_acc` mean `< dmcn_v2_frozen_l1_acc` mean `- 0.5` pp, OR
  3. `dmcn_v2_plastic_l1_p0_ret` mean `< 75.0%`, OR
  4. Any null control (`untrained`, `blind`, `shuffled_labels`, `majority`) mean `> 15.0%`.

## Frozen protocol
- Identical to `dmcn_v2_m1_plastic_fmnist` except `null_shuffled_labels` permutes `y_tr` globally across all 10 classes.
- Fixed configuration: `c4_dense_1blk_owm` (selected on disjoint `val seed = 999`; zero new tuning).
- Held-out test seeds: `[2000..2019]` (`n = 20`).

## Reporting
- Results file: `results/dmcn_v2_m1_plastic_fmnist_v2/results.json` (original `dmcn_v2_m1_plastic_fmnist/results.json` preserved unmodified).
