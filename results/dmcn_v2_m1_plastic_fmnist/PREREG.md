# Pre-registration: dmcn_v2_m1_plastic_fmnist

Written BEFORE any run. Changing anything below after seeing results = a NEW experiment ID (GEMINI.md section 2.2).

- **Claim (one sentence):** On boundary-free, replay-free 5-pair `Split-FashionMNIST` (`d_hid = 256`, zero task IDs, zero `.backward()`), `UnifiedDMCNv2Network` with plastic hidden Layer 1 (`Block-OWM` + MESU floor + null-space-only weight decay + subspace-preserving per-branch RMS + Weight Mirroring) achieves `>= 80.5%` 10-class accuracy and matches or exceeds its matched frozen-Layer-1 `DMCNv2` counterpart (within `0.5 pp`), eliminating the `-10.6 pp` plastic-L1 drift collapse observed in `v1`.
- **Headline task metric (and direction):** 10-class held-out test accuracy (%) after sequential streaming over all 5 class pairs (higher is better). Secondary metric: Pair-0 (`{0, 1}`) retention accuracy (%).
- **Falsifier (result that would refute the claim):** Across 20 held-out test seeds `[2000..2019]`, the claim is **REFUTED** if ANY of the following holds:
  1. `dmcn_v2_plastic_l1_acc` mean `< 80.5%`, OR
  2. `dmcn_v2_plastic_l1_acc` mean `< dmcn_v2_frozen_l1_acc` mean `- 0.5` percentage points, OR
  3. `dmcn_v2_plastic_l1_p0_ret` mean `< 75.0%`, OR
  4. Any null control (`untrained`, `blind`, `shuffled_labels`, `majority`) mean `> 15.0%`.

## Frozen protocol
- **Data / environment / constants:** Standard `torchvision.datasets.FashionMNIST` (`60,000` train / `10,000` test, `784` flat grayscale pixels scaled to `[0, 1]`). Streamed strictly sequentially in 5 disjoint class pairs: `{0, 1} -> {2, 3} -> {4, 5} -> {6, 7} -> {8, 9}`. Batch size `256`, `1` pass per pair (single-pass online streaming), `0` replay buffer, `0` task IDs, `0` task-boundary notifications to `DMCNv2` or boundary-free baselines.
- **Inputs / sensors / features (and which are oracles):** Raw 784-D pixel vectors; one-hot 10-D class targets during training. **Oracles:** `BP MLP + EWC` explicitly receives task-boundary notifications to compute Fisher diagonal snapshots (clearly declared as an oracle-assisted reference baseline); all other methods receive zero task boundaries.
- **Reward / loss / objective:** Supervised MSE regression onto 10-D one-hot targets for `DMCNv2`, `v1 PDNC`, and `Linear-RLS`; cross-entropy loss for PyTorch Backprop MLP baselines (`SGD`, `Adam`, `EWC`).
- **Training budget:** `1` pass per class pair (`batch_size = 256`, `~235` total mini-batches across all `60,000` samples) for all models; `DMCNv2` also performs `40` local probe ticks of Weight Mirror warmup prior to streaming (zero training data used).
- **Evaluation size and success criterion:** Full `10,000`-sample held-out `FashionMNIST` test set (`2,000` samples for Pair-0 `{0, 1}` retention). Success requires passing all 4 falsifiers above on `20` held-out seeds.
- **Seeds:** validation=`[999]` (disjoint); test=`[2000..2019]` (`n = 20`, disjoint from validation).

## Controls and baselines (run BEFORE/alongside the headline in the same script)
- **Null controls:**
  - `untrained`: untrained `UnifiedDMCNv2Network([784, 256, 10])`
  - `blind`: trained `DMCNv2` Plastic-L1 evaluated on zeroed test inputs
  - `shuffled_labels`: `DMCNv2` Plastic-L1 trained with randomly permuted labels
  - `majority`: constant majority-class predictor
- **Mechanism ablations:**
  - `dmcn_v2_frozen_l1`: identical `UnifiedDMCNv2Network([784, 256, 10])` with Layer 1 frozen (`eta = 0`) and identical Gram–Cholesky readout
  - `dmcn_v2_ablate_owm`: `UnifiedDMCNv2Network` Plastic-L1 with `ablate_orthogonal_projector=True`
  - `dmcn_v2_shuffle_apical`: `UnifiedDMCNv2Network` Plastic-L1 with `shuffle_apical=True`
- **Strong baselines (same script, same data, same `d_hid = 256`, same 20 seeds):**
  - `v1_pdnc_subspace`: live `v1` `PDNCTorchNetwork([784, 256, 10])` (`precision_mode="subspace"`) on identical 1-pass stream
  - `linear_rls_acil`: exact ridge regression directly on `784` raw pixels (`ridge=20.0`, 0 replay)
  - `bp_mlp_sgd`: PyTorch `MLP(784 -> 256 -> 10, tanh)` trained with SGD (`lr=0.05`, 0 replay)
  - `bp_mlp_adam`: PyTorch `MLP(784 -> 256 -> 10, tanh)` trained with Adam (`lr=1e-3`, 0 replay)
  - `bp_mlp_ewc`: PyTorch `MLP(784 -> 256 -> 10, tanh)` trained with Adam + EWC (`lambda=500`, oracle task boundaries)

## Tuning budget
- Configurations allowed on validation `seed = 999`: at most `6` configurations of `UnifiedDMCNv2Config` (`eta`, `owm_ridge`, `mesu_floor`, `connectivity_density`, `readout_solve_every`).
- Log file: `results/dmcn_v2_m1_plastic_fmnist/tuning_log.json`

## Reporting
- Results file with run metadata: `results/dmcn_v2_m1_plastic_fmnist/results.json` (written via `.integrity/results_meta.py`)
- Ledger row to update (upon human approval): `docs/CLAIMS.md` -> `V2-M1`
