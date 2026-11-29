# Pre-registration: dmcn_v2_m2_pong_rl_v3

Written BEFORE any run of `dmcn_v2_m2_pong_rl_v3`. Follow-up to `dmcn_v2_m2_pong_rl_v2` (preserved at `results/dmcn_v2_m2_pong_rl_v2/results.json`: `64.70% ± 5.57%`, `SD = 12.72%`, `cos = 0.981`), testing the targeted architectural hypothesis that removing redundant second-stage sensory conditioning/transient on the Actor/Critic readouts and initializing Critic/Actor readouts near zero (`0.03x` / `0.12x`) reduces early bootstrap variance and closes the gap to Flat Backprop A2C (`72.30%`, `SD = 6.97%`) **without** any hardcoded 2D spatial patch masks.

- **Claim (one sentence):** On raw `16x16` Pixel Pong RL (`256` pixels, zero coordinates, zero hardcoded 2D spatial masks, zero `.backward()`, sparse `+1/-1` terminal reward only), `UnifiedDMCNv2ActorCritic` with clean linear readouts and near-zero Critic/Actor initialization reaches `>= 68.0%` held-out hit rate on standard pixels and `>= 66.0%` on pixel-permuted screens, beats frozen-L1 by `>= 20 pp`, achieves cross-seed `SD <= 9.5%`, and passes all 5 null controls.
- **Headline task metric (and direction):** Held-out ID hit rate (%) over `100` unseen serves after `2,000` training serves on standard `16x16` Pixel Pong (higher is better), alongside permuted-pixel hit rate (%), OOD hit rate, and cross-seed SD (%).
- **Falsifier (result that would refute the claim):** Across 20 held-out test seeds `[2000..2019]`, the claim is **REFUTED** if ANY of the following holds:
  1. `dmcn_v2_std_hit_rate` mean `< 68.0%`, OR
  2. `dmcn_v2_perm_hit_rate` mean `< 66.0%`, OR
  3. `dmcn_v2_std_hit_rate` mean `< dmcn_v2_frozen_l1_hit_rate` mean `+ 20.0` pp, OR
  4. `dmcn_v2_std_hit_rate` cross-seed SD `> 9.5%`, OR
  5. Any null control (`untrained`, `blind`, `shuffled_reward`, `random`, `shuffle_apical`) mean `> 38.0%`.

## Frozen protocol
- Identical environment (`PongEnv`, `16x16` grayscale pixels, `2,000` training serves, `100` ID + `100` OOD eval serves), controls, and `TorchA2CBaseline` as `dmcn_v2_m2_pong_rl_v2`.
- **Seeds:** validation=`[995, 996, 997, 998, 999]` (`n = 5`, strictly disjoint from test); test=`[2000..2019]` (`n = 20`).

## Tuning budget
- Up to `6` pre-registered candidates on validation seeds `[995..999]`, logged to `results/dmcn_v2_m2_pong_rl_v3/tuning_log.json`.

## Reporting
- Results file: `results/dmcn_v2_m2_pong_rl_v3/results.json` (written via `.integrity/results_meta.py`).
- Prior `dmcn_v2_m2_pong_rl` and `dmcn_v2_m2_pong_rl_v2` records remain untouched on disk.
