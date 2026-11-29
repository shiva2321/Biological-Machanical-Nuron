# Pre-registration: dmcn_v2_phase3_gauntlet

Written BEFORE any run. Changing anything below after seeing test results = a NEW experiment ID (GEMINI.md section 2.2).

- **Claim (one sentence):** **One single frozen `UnifiedDMCNv2Config` instance** (identical constructor hyperparameters across all tasks, zero per-domain subclasses, zero task-ID oracles, zero 2D coordinate masks, zero `.backward()`, zero weight transport) simultaneously passes absolute pre-registered task bars across all 6 distinct domains — Streaming `50x`-Shock Delayed-Cue `Split-MNIST` (D1), 10-Task RGB `Split-CIFAR-100` (D2), Conflicting Chaotic Lorenz + `100x` Gain-Shock + 4-Step Delay (D3), Zero-Shot `Rule x Operand` Compositional Generalization (D4), Coordinate-Free Raw `16x16` Pixel Pong RL (D5), and Depth-3 `24D Noisy XOR` (D6) — while every null control fails at chance.
- **Headline task metrics (and directions):**
  - D1: Streaming `50x`-Shock Delayed-Cue `Split-MNIST` 10-class test accuracy (%) ($\uparrow$)
  - D2: 10-Task RGB `Split-CIFAR-100` 100-class test accuracy (%) ($\uparrow$)
  - D3a: Unseen Chaotic Lorenz 1-step forecasting NMSE ($\downarrow$)
  - D3b: `100x` Gain-Shock nonlinear regression NMSE ($\downarrow$)
  - D3c: 4-Step Delayed-Cue classification accuracy (%) ($\uparrow$)
  - D4: Zero-Shot `Rule x Operand` unseen-pair accuracy (%) ($\uparrow$)
  - D5: Raw `16x16` Pixel Pong RL held-out standard & pixel-permuted hit rates (%) ($\uparrow$)
  - D6: Depth-3 (`L=3`) `24D Noisy XOR` held-out accuracy (%) ($\uparrow$)
- **Falsifiers (absolute, fixed in advance across 20 held-out test seeds `[2000..2019]`):**
  - `F1_d1_temporal_mnist`: D1 acc mean `>= 82.0%` AND all D1 nulls `<= 15.0%`
  - `F2_d2_cifar100`: D2 acc mean `>= 64.0%` AND all D2 nulls `<= 5.0%`
  - `F3_d3_conflicting_dynamics`: D3a Lorenz NMSE `<= 0.05` AND D3b `100x`-Shock NMSE `<= 0.20` AND D3c Delay acc `>= 90.0%` AND D3c nulls `<= 60.0%`
  - `F4_d4_compositional`: D4 unseen-pair acc mean `>= 85.0%` AND all D4 nulls `<= 25.0%`
  - `F5_d5_pixel_pong_rl`: D5 std hit mean `>= 68.0%` AND perm hit mean `>= 65.0%` AND all D5 nulls `<= 38.0%`
  - `F6_d6_depth3_noisy_xor`: D6 depth-3 acc mean `>= 80.0%` AND all D6 nulls `<= 60.0%`

## Frozen protocol
- **Single-Config Rule:** One exact `UnifiedDMCNv2Config` parameter tuple is constructed identically for every domain (only layer widths `dims` and `seed` vary). Readout plasticity uses `use_gram_cholesky_readout=True` on supervised/continual networks (`UnifiedDMCNv2Network`) and local TD($\lambda$) eligibility on RL (`UnifiedDMCNv2ActorCritic`) — zero `SelfGatingDMCNLayer`, zero `FactorizedBilinearDMCNLayer`, zero 2D spatial masks, zero manual ablation switches.
- **D1 (Streaming Delayed-Cue + `50x` Shock `Split-MNIST`):** `60,000` train / `10,000` test, 5 sequential pairs `{0,1}..{8,9}`, `7` image strips (`112`-D) + `4` Gaussian noise delay frames (`T=11`), random per-sequence gain log-uniform in `[0.2, 10.0]` (`50x`), 1 pass, `0` replay, `0` task IDs. Architecture: `[112, 1024, 10]`.
- **D2 (10-Task RGB `Split-CIFAR-100`):** Cached frozen ImageNet `MobileNetV2` (`1280`-D L2-normalized × `sqrt(1280)`), 10 sequential 10-class tasks, 1 pass, `0` replay, `0` task IDs. Architecture: `[1280, 2048, 100]` (with skip-concatenated readout `[x, h]` or pure `[1280, 2048, 100]` — strictly pure `UnifiedDMCNv2Network([1280, 2048, 100])`!).
- **D3 (Conflicting Continuous Regimes):**
  - D3a Lorenz: `500` train / `300` unseen test steps (`dt = 0.02`, scaled by `1/20`), 1-step ahead prediction, `[3, 64, 3]`.
  - D3b `100x` Gain-Shock: `400` train (`gains in {1, 20, 0.2, 10}`) / `150` unseen test (`log-uniform [0.2, 20.0]`), target `tanh(W_true @ x_unit)`, `[6, 64, 2]`.
  - D3c 4-Step Delay: cue at `t = 0`, 4 Gaussian noise frames `t = 1..4`, random gain `[0.2, 10.0]`, decide at `t = 4`, `160` train / `80` test episodes, `[4, 32, 1]`.
- **D4 (Zero-Shot `Rule x Operand`):** `4` linear operators (`I, -I, roll1, roll2`) × `12` unit 4D operands (`36` seen train pairs × `15` noisy samples = `540` train; `12` NEVER-SEEN test pairs × `10` samples = `120` test), randomly permuted 8D input columns per seed. Architecture: `[8, 128, 4]`.
- **D5 (Raw `16x16` Pixel Pong RL):** `PongEnv`, `2,000` training serves, `100` ID + `100` permuted eval serves, zero coords, zero 2D masks, sparse `+1/-1` terminal reward. Architecture: `UnifiedDMCNv2ActorCritic(256, [64], 3)`.
- **D6 (Depth-3 `24D Noisy XOR`):** `1,600` train / `400` test (`x ~ N(0, I_24)`, `y = sign(x_0 * x_1)`), 15 epochs online mini-batches (`batch_size = 32`), `L = 3` (`[24, 64, 32, 1]`), zero `.backward()`, zero weight transport.
- **Seeds:** validation=`[999]` (disjoint); test=`[2000..2019]` (`n = 20`).

## Controls and baselines (run in the same script on the same 20 seeds)
- **D1:** `Pooled ACIL + CausalRMS`, `Static ACIL`, `Untrained`, `Blind`, `Shuffled Labels`
- **D2:** `Linear-RLS / ACIL`, `BP MLP Adam (0 replay)`, `Untrained`, `Blind`, `Shuffled Labels`
- **D3:** `Persistence` (Lorenz), `BP MLP Adam` (`100x` Shock), `Shuffled Targets` (D3a/D3b/D3c), `Blind` (D3c)
- **D4:** `BP MLP Adam`, `Linear Ridge`, `Untrained`, `Blind`, `Shuffled Targets`
- **D5:** `Flat BP A2C` (std & perm), `Untrained`, `Blind`, `Shuffled Reward`, `Random`
- **D6:** `Depth-3 BP MLP Adam`, `Linear Ridge`, `Untrained`, `Blind`, `Shuffle Apical`, `Shuffled Labels`

## Tuning budget
- Up to `4` candidate single-config tuples evaluated across all 6 domains on disjoint validation `seed = 999`, logged to `results/dmcn_v2_phase3_gauntlet/tuning_log.json`.

## Reporting
- Results file: `results/dmcn_v2_phase3_gauntlet/results.json` (written via `.integrity/results_meta.py`).
- Ledger row to update (upon human approval): `docs/CLAIMS.md` -> `V2-P3`.
