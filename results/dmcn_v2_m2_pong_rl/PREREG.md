# Pre-registration: dmcn_v2_m2_pong_rl

Written BEFORE any run. Changing anything below after seeing results = a NEW experiment ID (GEMINI.md section 2.2).

- **Claim (one sentence):** On raw `16x16` Pixel Pong RL (`256` pixels, zero coordinates, zero hardcoded 2D spatial masks, zero `.backward()`, zero reward shaping, sparse `+1/-1` terminal reward only), coordinate-free `UnifiedDMCNv2ActorCritic` (Erdős-Rényi sparse dendrites + Correlation-Guided SET rewiring + antithetic Weight Mirroring + causal transient + TD($\lambda$) eligibility traces) reaches `>= 70.0%` held-out hit rate on both standard and pixel-permuted screens, beats frozen-L1 by `>= 20 pp`, reduces cross-seed SD below `v1`'s `10.69%`, and passes all null controls.
- **Headline task metric (and direction):** Held-out ID hit rate (%) over `100` unseen serves after `2,000` training serves on standard `16x16` Pixel Pong (higher is better), alongside permuted-pixel hit rate (%), OOD hit rate (faster ball + narrower paddle), and cross-seed standard deviation (%).
- **Falsifier (result that would refute the claim):** Across 20 held-out test seeds `[2000..2019]`, the claim is **REFUTED** if ANY of the following holds:
  1. `dmcn_v2_std_hit_rate` mean `< 70.0%`, OR
  2. `dmcn_v2_perm_hit_rate` mean `< 68.0%` (coordinate-invariance check), OR
  3. `dmcn_v2_std_hit_rate` mean `< dmcn_v2_frozen_l1_hit_rate` mean `+ 20.0` pp, OR
  4. `dmcn_v2_std_hit_rate` cross-seed SD `> 9.5%`, OR
  5. Any null control (`untrained`, `blind`, `shuffled_reward`, `random`, `shuffle_apical`) mean `> 38.0%`.

## Frozen protocol
- **Data / environment / constants:** Deterministic 2D `PongEnv` (`16x16` grayscale pixel screen = `256` dims, actions `{0: Down, 1: Stay, 2: Up}`, max `40` frames/serve, terminal reward `+1.0` hit / `-1.0` miss, `0.0` all intermediate frames). OOD test uses narrower paddle (`half_h = 0.09` vs `0.12`) and faster ball (`vx in [0.075, 0.095]` vs `[0.055, 0.075]`). Permuted screen applies a fixed random permutation of the `256` pixels per seed.
- **Inputs / sensors / features (and which are oracles):** Raw 256-D pixel frame ONLY; zero coordinate features, zero velocity oracle, zero 2D spatial mask.
- **Reward / loss / objective:** Sparse terminal `+1/-1` reward only; local TD($\lambda$) Actor-Critic for `DMCNv2`, Monte Carlo A2C for Backprop baseline.
- **Training budget:** `2,000` training serves per seed (`~30,000` frames); `DMCNv2` performs `40` zero-data antithetic Weight Mirror probe steps prior to serve 0.
- **Evaluation size and success criterion:** `100` held-out ID serves + `100` OOD serves per seed (greedy policy), averaged across `20` held-out test seeds.
- **Seeds:** validation=`[999]` (plus quick sanity seeds `997, 998` if needed — strictly `< 1000`, disjoint from test); test=`[2000..2019]` (`n = 20`).

## Controls and baselines (run BEFORE/alongside the headline in the same script)
- **Null controls:**
  - `null_untrained`: untrained `UnifiedDMCNv2ActorCritic`
  - `null_blind`: trained `DMCNv2` evaluated with zeroed observations
  - `null_shuffled_reward`: `DMCNv2` trained with random `{-1, +1}` terminal rewards
  - `null_random`: uniform random action policy
- **Mechanism ablations:**
  - `ablate_frozen_l1`: identical `UnifiedDMCNv2ActorCritic` with encoder Layer 1 frozen
  - `ablate_weight_mirror`: `ablate_weight_mirror=True` (tests cold-start variance hypothesis!)
  - `ablate_rewiring`: `ablate_rewiring=True` (tests Correlation-Guided SET contribution)
  - `ablate_eligibility`: `ablate_eligibility=True`
  - `ablate_shuffle_apical`: `shuffle_apical=True`
- **Strong baseline (same script, same 2,000 serves, same seeds):**
  - `baseline_bp_a2c_flat`: PyTorch Backprop `TorchA2CMLP` (`512 -> 128 -> {3, 1}`, Adam `lr=1.5e-3`, frame+diff input) on both standard and permuted pixels.

## Tuning budget
- Configurations allowed on validation seeds (`< 1000`): at most `6` configurations of `UnifiedDMCNv2Config` (`eta`, `connectivity_density`, `rewire_interval`, `lambda_elig`, `beta_rms`).
- Log file: `results/dmcn_v2_m2_pong_rl/tuning_log.json`

## Reporting
- Results file with run metadata: `results/dmcn_v2_m2_pong_rl/results.json` (written via `.integrity/results_meta.py`)
- Ledger row to update (upon human approval): `docs/CLAIMS.md` -> `V2-M2`
