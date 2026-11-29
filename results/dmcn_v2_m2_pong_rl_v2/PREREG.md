# Pre-registration: dmcn_v2_m2_pong_rl_v2

Written BEFORE any run of `dmcn_v2_m2_pong_rl_v2`. Replaces `dmcn_v2_m2_pong_rl` (whose validation failed at `24%–36%` due to 4 diagnosed code bugs in `dmcn_v2`: Frobenius `grad_clip` `28x–72x` shrinkage on RMS steps, running-mean shift injecting positive TD error on zero-reward frames, `stateless_eval=True` disabling transient motion during greedy rollouts, and scalar branch RMS starving `1.5%`-duty-cycle ball pixels; original failure log preserved at `results/dmcn_v2_m2_pong_rl/tuning_log.json`).

- **Claim (one sentence):** On raw `16x16` Pixel Pong RL (`256` pixels, zero coordinates, zero hardcoded 2D spatial masks, zero `.backward()`, zero reward shaping, sparse `+1/-1` terminal reward only), coordinate-free `UnifiedDMCNv2ActorCritic` reaches `>= 65.0%` held-out hit rate on both standard and pixel-permuted screens, beats frozen-L1 by `>= 20 pp`, achieves cross-seed SD `<= 9.5%`, and passes all null controls.
- **Headline task metric (and direction):** Held-out ID hit rate (%) over `100` unseen serves after `2,000` training serves on standard `16x16` Pixel Pong (higher is better), alongside permuted-pixel hit rate (%), OOD hit rate, and cross-seed SD (%).
- **Falsifier (result that would refute the claim):** Across 20 held-out test seeds `[2000..2019]`, the claim is **REFUTED** if ANY of the following holds:
  1. `dmcn_v2_std_hit_rate` mean `< 65.0%`, OR
  2. `dmcn_v2_perm_hit_rate` mean `< 63.0%` (coordinate-invariance check), OR
  3. `dmcn_v2_std_hit_rate` mean `< dmcn_v2_frozen_l1_hit_rate` mean `+ 20.0` pp, OR
  4. `dmcn_v2_std_hit_rate` cross-seed SD `> 9.5%`, OR
  5. Any null control (`untrained`, `blind`, `shuffled_reward`, `random`, `shuffle_apical`) mean `> 38.0%`.

## Frozen protocol
- **Data / environment / constants:** Deterministic 2D `PongEnv` (`16x16` grayscale pixel screen = `256` dims, actions `{0: Down, 1: Stay, 2: Up}`, max `40` frames/serve, terminal reward `+1.0` hit / `-1.0` miss, `0.0` intermediate frames). OOD test uses narrower paddle (`0.09` vs `0.12`) and faster ball (`vx in [0.075, 0.095]` vs `[0.055, 0.075]`). Permuted screen applies a fixed random permutation of the `256` pixels per seed.
- **Inputs / sensors / features:** Raw 256-D pixel frame ONLY; zero coordinate features, zero velocity oracle, zero 2D spatial mask.
- **Training budget:** `2,000` training serves per seed; `DMCNv2` performs `40` zero-data antithetic Weight Mirror probe steps prior to serve 0.
- **Evaluation size:** `100` held-out ID serves + `100` OOD serves per seed (greedy policy).
- **Seeds:** validation=`[997, 998, 999]` (disjoint); test=`[2000..2019]` (`n = 20`).

## Controls and baselines (same script, same serves, same 20 seeds)
- **Null controls:** `null_untrained`, `null_blind`, `null_shuffled_reward`, `null_random`, `null_shuffle_apical`
- **Mechanism ablations:** `dmcn_v2_frozen_l1`, `ablate_weight_mirror`, `ablate_rewiring`, `ablate_eligibility`
- **Strong baseline:** `baseline_bp_a2c_flat` (PyTorch Backprop `512 -> 128 -> {3, 1}`, Adam `lr=1.5e-3`) on both standard and permuted pixels.

## Tuning budget
- Up to `6` configurations on validation seeds `[997, 998, 999]`, logged to `results/dmcn_v2_m2_pong_rl_v2/tuning_log.json`.

## Reporting
- Results file with run metadata: `results/dmcn_v2_m2_pong_rl_v2/results.json`
- Ledger row to update (upon human approval): `docs/CLAIMS.md` -> `V2-M2`
