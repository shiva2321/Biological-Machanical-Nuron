# DMCN / PDNC `v2` — Cross-Field Research Synthesis & Unified Architecture Plan (Option A)

**Status:** `[PROPOSED ARCHITECTURE — UNAUDITED]`  
**Branch:** `v2` (forked from `main` @ `8f53cf4`)  
**Goal:** Replace the four fragmented, task-specialized `v1` modules (`DMCNTorchLayer`, `SelfGatingDMCNLayer`, `FactorizedBilinearDMCNLayer`, `PDNCLayer`) and per-benchmark flag switching with **one general-purpose stateful neuron architecture (`DMCNv2`)** trained by **one unified local, `.backward()`-free learning algorithm (`PDNCv2`)** under **one frozen configuration**.

---

## 1. Honest Diagnosis of Why `v1` Felt Task-Specific

Inspecting the actual `v1` codebase (`rpn/neuron_v2/dmcn/`) alongside the 20-seed test outcomes identifies **five structural fractures** that prevented `v1` from being one general system:

1. **Four Separate Layer Classes Instead of One Universal Neuron Cell:**
   - `DMCNTorchLayer` (`torch_module.py`) did continual learning on fixed/random bases (`Woodbury` / `gram_cholesky`), with no adaptive self-gating and no multi-layer credit.
   - `SelfGatingDMCNLayer` (`adaptive_v3.py`) created **4 duplicate mini-networks** (`raw`, `homeo`, `spine`, `transient`) just to switch between Lorenz chaos and `100x` gain shocks.
   - `FactorizedBilinearDMCNLayer` (`adaptive_v3.py`) lived in a separate class using top-$k$ competitive Oja + all $\binom{N}{2}$ branch products just for compositional tasks.
   - `PDNCLayer` (`pdnc.py`) stripped away complex spines, self-gating, non-monotonic dCaAP dendrites, and bilinear branch coincidence in order to train hidden layers, leaving only `tanh` + an optional single transient EMA.

2. **Empirical Bug + Theoretical Conflict Between Hidden Plasticity and Orthogonal Readouts:**
   - On compact `d=256` `Split-FashionMNIST`, plastic Layer-1 `PDNC Subspace` (`70.13%`) underperformed *frozen* Layer 1 (`80.72%`).
   - Code inspection of `rpn/neuron_v2/dmcn/pdnc.py` (lines 338–359) reveals two direct causes:
     1. **Unprojected isotropic weight decay (`self.W[:, :self.d_psi] *= 1 - wd_w`, line 358) ran even in `subspace` mode**, shrinking already-learned Layer-1 weights inside previously visited task subspaces on every step.
     2. **Elementwise Adam/BONG preconditioning happened *before* subspace projection (`step_w = (m_w / sqrt(v_rms)) @ P_prec`, lines 340–353)**, mixing stale momentum directions across tasks and disturbing the tangent orthogonal invariance $\Delta W_1 x_{\text{old}} \approx 0$.
   - Deeper algebraic truth: if Layer 1 moves on old inputs without Layer 2 re-centering or rotating its precision state, readout curvature goes stale.

3. **Unsupervised Plasticity Capture Without Top-Down Modulatory Gating:**
   - In `dmcn_pong_pixel_unsup_v1`, pure unsupervised `Unsup-Oja` concentrated receptive field weight energy (`0.0898` vs. `0.0640` frozen) yet *degraded* held-out Pixel Pong hit rate (`39.05%` vs. `45.30%` frozen) because unsupervised variance maximization locked onto the bright slow paddles and discarded the dim 1-pixel ball.

4. **Hardcoded Domain Inductive Biases:**
   - `Local-Patch PDNC` reached `72.25%` on `16x16` Pixel Pong only by passing a hardcoded 2D spatial mask (`make_patch_receptive_field_mask(16, 16, patch_size=4, stride=2)`), which cannot work on arbitrary audio, tabular, robotic, or permuted vectors.

5. **Cold-Start Feedback Alignment Variance in Sparse-Reward RL:**
   - Even with `4x4` patches, Pixel Pong `PDNC` showed wider seed spread (`SD = 10.69%`, worst seed `36.0%`) than Flat Backprop A2C (`SD = 6.97%`), because random $B_{\text{fb}}$ starts unaligned (`cos ~ 0`) while sparse terminal `+1/-1` rewards arrive slowly.

---

## 2. Cross-Field Literature Synthesis: What Works & How to Combine It

Rather than patching one benchmark at a time, we pull **seven verified principles** across neuroscience, dynamical systems, Bayesian metaplasticity, and bio-plausible deep learning:

| Field / Paper | Core Principle Discovered | Direct Role in `v2` Synthesis |
|---|---|---|
| **Two-Compartment Pyramidal Credit** (Guerguiev et al., 2017; Sacramento et al., 2018; Payeur et al., 2021; Mikulasch et al., 2023) | Segregate feedforward **basal** drive from top-down **apical** expectation/error inside the same neuron; apical burst deviation $[p(t) - p_{\text{base}}]$ gates pre/post plasticity rather than separate gradient graphs. | Eliminates `.backward()` uniformly at arbitrary depth $L \ge 2$ and allows **burst-gated Hebbian/Oja** instead of blind unsupervised Oja. |
| **Weight Mirrors & Symmetric KP** (Kolen & Pollack, 1994; Akrout et al., 2019; Kohan et al. SigProp) | Local zero-mean forward probes $\xi_l \to y_l$ align feedback $B_{\text{fb}} \to W^\top$ *before* sparse rewards arrive (`Weight Mirrors`), while endpoint KP updates maintain alignment online. | Eliminates RL cold-start unaligned epochs (high `SD = 10.69%` / worst seed `36%`) without reading forward $W^\top$. |
| **Prospective Configuration** (Song, Bogacz, et al., 2024) & **Lifelong Predictive Coding** (Ororbia et al.) | Let hidden neural activities settle locally toward apical targets *before* committing synaptic updates; enforce **sparse lateral competition** (`SoftHebb` / soft-WTA) so hidden subsets partition cleanly. | Prevents upper layers from updating on stale representations and reduces representation collision in task-free CL. |
| **Orthogonal Weight Modification (OWM) + Bayesian Synaptic Uncertainty (MESU)** (Zeng et al., 2019; Aitchison et al.; Bonnet et al. MESU; Dohare et al., 2024) | Every layer $l$ maintains its own orthogonal projector $P_l$ (with **zero unprojected decay** in protected subspace!) + bounded uncertainty-modulated forgetting (`MESU` / selective meta-plasticity to prevent `Dohare` loss of plasticity). | Fixes the `v1` hidden-drift vs. continual-memory clash **across all layers**, not just frozen L1 + top RLS! |
| **Linear Recurrent Units (LRU) & Gated DeltaNet** (Gu; Orvieto et al.; Yang/DeltaNet-2) | Complex eigenvalues near the unit circle encode history as phase rotation in $O(K d)$ state; decoupled **erase** ($\alpha_t$) + **write** ($\beta_t$) delta-rule fast weights edit state without matrix pollution. | Replaces ad-hoc `tau`/`omega` arrays with normalized complex oscillatory banks + gated fast-weight associative state inside every layer. |
| **Divisive Contrast + Dual Log-Scale Coding** (Carandini & Heeger; Weber–Fechner) | Separate input direction contrast $\tilde{x}_t = x_t / \sqrt{e_t+\epsilon}$ (shock-invariant) from a single scalar log-energy channel $\log(e_t+\epsilon)$ moderated by adaptive gating. | Eliminates `SelfGatingDMCNLayer`'s 4 duplicate networks; ONE neuron handles both Lorenz magnitude and `100x` shocks. |
| **Dendritic Multiplication + SoftHebb + Sparse Evolutionary Rewiring** (Poirazi et al., 2003; Gidon et al., 2020; SoftHebb; Mocanu et al. SET) | Dendritic branches compute additive + pairwise multiplicative coincidence over sparse fan-in; `SoftHebb` soft-WTA + periodic **magnitude prune & error/correlation regrow** discovers localized receptive fields automatically without 2D masks! | Eliminates separate `FactorizedBilinearDMCNLayer` AND hardcoded `make_patch_receptive_field_mask`. |

---

## 3. Synthesized `v2` Design: `DMCNv2` Architecture + `PDNCv2` Algorithm

### 3.1 Architecture: One Universal `UnifiedDendriticLayer` (`DMCNv2`)

Every layer at depth $\ell \in \{1, \dots, L\}$ runs **one identical cellular forward circuit** (no mode flags turning off core biological pieces per task):

1. **Dual-Band Causal Sensory Conditioning (Replaces `SelfGatingDMCNLayer` & Manual Homeostasis Toggles):**
   - Tracks strictly causal running RMS energy $e_t = \max((1-\alpha_{\text{att}}) e_{t-1},\; \text{mean}(x_t^2))$ (plus causal EMA RMS variance).
   - Emits:
     - Scale-invariant contrast signal $\tilde{x}_t = \operatorname{clip}(x_t / \sqrt{e_t + \epsilon}, -8, 8)$,
     - Fast causal transient $\Delta \tilde{x}_t = \tilde{x}_t - \operatorname{EMA}_{\text{fast}}(\tilde{x}_t)$,
     - Compact **log-scale indicator** $s_t = \tanh(\tfrac{1}{2}\log(e_t + \epsilon))$ modulated by a learned per-layer causal gain gate $g_{\text{scale}} \in [0, 1]$ updated locally via online prediction loss comparison (if scale improves prediction, $g_{\text{scale}} \to 1$; if random `100x` gain shocks corrupt it, $g_{\text{scale}} \to 0$ automatically!). Notice: **1 single scalar gate**, not 4 parallel encoder-readout pairs!

2. **Universal Complex Oscillatory Spine Bank (Every Layer):**
   - $K$ diagonal damped complex oscillators ($z_k[t] = r_k e^{i\omega_k} z_k[t-1] + (1 - r_k)\tilde{x}_t$) with geometric log-timescales and golden/log-uniform phases $\omega_k \in [0, \pi]$.
   - Produces unified dendritic input $\psi_t = [\tilde{x}_t, \Delta \tilde{x}_t, \operatorname{Re}(z), \operatorname{Im}(z), g_{\text{scale}} s_t, 1]$.
   - Note: for stateless/single-tick evaluation batches (`B > 1` unordered i.i.d. datasets like MNIST/CIFAR), spine temporal carry stays gated cleanly per trajectory reset (`reset_state()`), without breaking batch parallelism.

3. **Sparse Structured Multi-Branch Dendrites With Local Coincidence & Soft Competition:**
   - Rather than dense `(d_out, d_psi)` all-to-all confusion, each soma $i \in \{1,\dots,d_{\text{out}}\}$ has $B$ dendritic branches ($B \ge 2$, e.g. $B=2$ or $B=4$ paired compartments) constrained by a learnable binary structural mask $M_{i,b} \in \{0, 1\}^{d_\psi}$ initialized with Erdős–Rényi sparsity (e.g., `15%–25%` fan-in when $d_{\text{in}}$ is high) and refined automatically via **Correlation-Guided SET** (every $N_{\text{rewire}}$ steps: prune weakest $|w|$ synapses, regrow onto input dimensions showing highest local residual correlation $|\mathbb{E}[\delta_{\text{dend}} \psi_j]|$!). **Zero 2D `(H, W)` coordinate knowledge required!**
   - **Intra-branch nonlinearity + Inter-branch multiplicative coincidence:** Each branch $b$ computes an active response mixing monotonic `tanh` and localized dCaAP band-pass tuning, and pairs of branches $(2k, 2k+1)$ within soma $i$ contribute **additive integration + bounded multiplicative coincidence**:
     $$h_i = \tanh\!\left(\sum_{k=0}^{B/2-1} \Big[(d_{i,2k} + d_{i,2k+1}) + \gamma_{\text{mul}}\, d_{i,2k} \odot d_{i,2k+1}\Big]\right)$$
   - **Soft lateral competition (SoftHebb / divisive competition):** Soft-k-WTA or divisive lateral normalization across output compartments encourages different neurons/branches to isolate distinct independent factors (closing `Rule x Operand` naturally inside the general layer).

### 3.2 Algorithm: One Universal `PDNCv2` Plasticity Rule

Every layer $\ell \in \{1, \dots, L\}$ uses the exact same local plasticity engine (`PDNCv2`):

1. **Zero-Cold-Start Reciprocal Feedback Alignment (`Weight Mirror` + `Kolen–Pollack`):**
   - Forward weights $W_\ell$ and reciprocal apical feedback $B_{\text{fb}, \ell}$ start from independent RNG seeds.
   - During early unsupervised/burn-in ticks (or low-amplitude autonomous probe pulses $\xi_\ell$), local **Weight Mirroring** ($\Delta B_{\text{fb}, \ell} \propto \xi_\ell (\delta y_{\ell})^\top$) aligns $B_{\text{fb}, \ell} \to W_\ell^\top$ before meaningful task rewards even exist, and endpoint **Kolen–Pollack** updates maintain alignment throughout training.

2. **Prospective Dendritic Error & Burst-Gated Local Learning:**
   - Top-down apical signals $a_\ell = B_{\text{fb},\ell+1} \delta_{\ell+1}$ induce a local **dendritic burst deviation** $\delta_{\text{soma}, \ell} = a_\ell \odot \phi'(u_\ell)$ (and optional prospective activity settling: recompute $h_\ell^{\text{settled}}$ post-update before layer $\ell+1$ consolidates).
   - **Hybrid Supervised / Unsupervised Specialization (Fixes `Unsup-Oja` Refutation!):** Instead of blind unrewarded Oja (which latched onto Pong paddles), dendritic branch feature alignment uses **Burst-Gated Oja** (*Payeur 2021 + SoftHebb*): normalized Oja sharpening $\Delta w_{\text{hebb}} \propto y (x - y w)$ is multiplied by the local apical burst surprise $|\delta_{\text{soma}, \ell}|$ (or TD advantage magnitude), so synapses sharpen ONLY onto sensory dimensions relevant to reward/task error!

3. **Unified Multi-Layer Continual Memory Law (`Block-Diagonal OWM` + `MESU Uncertainty` — Fixes `Split-FMNIST` Drift!):**
   - **Critical Fix #1:** Remove global unprojected `W *= (1 - wd_w)` inside orthogonal projection mode!
   - **Critical Fix #2:** Project the **pure instantaneous local update** $(\delta_{\text{soma}, \ell} \psi_{\ell,\text{in}}^\top)$ through Layer $\ell$'s **block-diagonal causal orthogonal projector** $P_\ell$ (split into $B_{\text{blk}}$ blocks so memory stays linear-ish in width, $O(d_\psi^2 / B_{\text{blk}})$, and GPU compute stays fast!) **before** any momentum/scaling!
   - **Critical Fix #3 (`MESU` Controlled Plasticity + `Dohare` Protection):** Rather than allowing $P_\ell$ to shrink strictly to $0$ (total plasticity death after 5 tasks) or erode unprotected old weights, apply bounded leaky prior restoration *solely* along low-information directions or maintain a small Bayesian variance floor (`P_reg = alpha_reset * I + (1 - gamma_forget) ...` with **re-anchoring** slow weights $W_{\text{slow}}$ via cascade coherence), ensuring old representations remain stationary ($\Delta W_\ell \psi_{\text{old}} \approx 0 \implies$ downstream $P_{\ell+1}$ never stales!) while preserving capacity for new tasks!
   - **Checkpoint Equivalence Mode:** When operating in batched offline/streaming continual classification (`MNIST`, `CIFAR-100`), the readout projector supports exact checkpointed **Gram–Cholesky** accumulation for GPU throughput without changing the algebraic update.

4. **Unified Time / RL Credit (`e-prop`-Style Dendritic Eligibility Traces + Advantage Normalization):**
   - Every synapse maintains a local eligibility trace $E_\ell \leftarrow \gamma \lambda E_\ell + \bar{\delta}_{\text{apical},\ell}\,\psi_\ell^\top$ (in supervised mode $\gamma\lambda = 0$ collapses to instantaneous credit; in RL $\gamma\lambda \in (0, 1)$ propagates delayed rewards backward in time without BPTT or replay buffers!).
   - Normalize scalar TD advantage across an online running mean/std baseline to stabilize RL variance across seeds.

---

## 4. Directory Structure on Branch `v2`

```text
DMCN-Neuron_Architecture/
├── docs/
│   ├── v2/
│   │   └── ARCHITECTURE_V2_PLAN.md    # Cross-field synthesis & v2 engineering blueprint (this file)
│   ├── PAPER_DRAFT_DMCN.md            # v1 ResearchGate preprint (frozen snapshot from main)
│   ├── preprint_dmcn_researchgate.pdf # v1 PDF
│   ├── CLAIMS.md, BOARD.md            # Integrity claim ledger
│   └── FOUNDATIONS_NEURO_BIO_PSYCH.md
├── rpn/
│   ├── dmcn_v2/                       # ACTIVE v2 PACKAGE: single unified neuron + learning algorithm
│   │   └── __init__.py                # (To hold neuron.py, plasticity.py, topology.py, network.py)
│   ├── neuron_v2/
│   │   ├── dmcn/                      # v1 reference baseline (used for v1 vs v2 regression tests)
│   │   ├── core/, crfn/, substrate/   # Minimal gate-pinned files required by .integrity/
│   ├── benchmarks/                    # Minimal gate-pinned benchmarks + upcoming v2 unified suite
│   ├── tests/
│   │   ├── integrity/                 # LOCKED null-control tests
│   │   ├── test_dmcn.py               # v1 reference unit tests (20 passing)
│   │   ├── test_crfn.py, test_continual_benchmark.py  # lint-baseline pinned tests
│   │   └── ...                        # (Upcoming v2 unified test suite)
│   └── pyproject.toml                 # Declares neuron_v2* and dmcn_v2* packages
├── archive/
│   ├── dmcn_v1/benchmarks/            # Task-specific v1 DMCN benchmark & figure scripts
│   ├── v1_tracks/{biophysics,capn,rpn_crfn_legacy}/  # Archived 123 non-pinned v1 tracks & tests
│   ├── legacy_js_prototype/, refuted_crfn_maze_extras/, refuted_experiments/
│   └── README.md
├── results/                           # Immutable pre-registered experiment artifacts
├── .integrity/, .githooks/, GEMINI.md # Locked integrity machinery
├── LICENSE (MIT)
└── README.md
```

---

## 5. Phased Implementation & Falsifiable Verification Roadmap (`v2`)

Every implementation step below must follow `GEMINI.md` §4–§10 (pre-registered `PREREG.md` under `results/dmcn_v2_*/`, tuning strictly on disjoint validation seed `999`, frozen 20-seed test `[2000..2019]`, null controls + strong baselines, reporting failures first):

- **Phase 1 — Unified Cell & Multi-Layer Plasticity Core (`rpn/dmcn_v2/`):**
  - Implement `UnifiedDMCNv2Config` (ONE compact config, ~12 dimensionless defaults, NO task switches), `UnifiedDendriticLayer` (PyTorch/GPU + NumPy parity), `SparseTopologyManager` (correlation-guided SET without coordinates), and `PDNCv2` (Weight Mirror warmup + Kolen–Pollack + Prospective Settling + Block-OWM without unprojected decay + TD($\lambda$) eligibility traces).
  - Unit tests (`tests/test_dmcn_v2.py`): strict future-input causality (`0.0` tol), exact positive gain invariance, Weight Mirror convergence (`cos > 0.85`), zero weight transport (`B_fb` disjoint RNG), `O(1)` in-sequence state memory, zero `autograd` calls (`requires_grad == False`), and depth $L=3$ gradient-free gradient alignment check.
- **Phase 2 — Fix the Two Core Open Bottlenecks Isolated in `v1`:**
  - **Milestone M1 (Plastic Hidden L1 + Continual Readout Parity):** Run depth-$2$ & depth-$3$ `UnifiedDMCNv2` cleanly on compact `d=256` `Split-FashionMNIST` and `Split-CIFAR-100`. *Falsifier:* plastic hidden layers must **match or exceed** frozen-L1 (`80.72%` on `Split-FMNIST d=256`) rather than dropping by `-10.6 pp` as `v1` did, and beat BP SGD on boundary-free continual shifts.
  - **Milestone M2 (Domain-Agnostic Sparse Discovery + Low-Variance RL):** Run the exact same `UnifiedDMCNv2` (ZERO hardcoded `4x4` coordinate mask!) on **permuted** and standard raw `16x16` Pixel Pong RL. *Falsifier:* beat Frozen L1 (`30.5%`), reach or surpass Flat BP A2C (`72.3%`, reducing `v1` RL `SD = 10.69%`), and fail gracefully on `Blind`/`ShuffledReward`.
- **Phase 3 — The Single-Config Multi-Domain Gauntlet (Proof of True Generality):**
  - Freeze **one single `UnifiedDMCNv2Config` instance** (literally identical constructor arguments except `d_in, d_out` shapes!) and run that *exact same unchanged model* across ALL 6 regimes on `20` held-out seeds:
    1. Streaming Delayed-Cue + `50x` Shock `Split-MNIST`
    2. Static 1-Pass `Split-MNIST` & RGB `Split-CIFAR-100` & Plastic `Split-FMNIST`
    3. Lorenz Chaos (`0.0054` target) + `100x` Gain Shock + 4-Step Delay
    4. Zero-Shot `Rule x Operand` Compositional Binding (`>95%`)
    5. Raw `16x16` Pixel Pong RL (0 `.backward()`, 0 coords)
    6. Multi-layer Depth Scaling ($L = 3, 4$) + 24D Noisy XOR
  - **Pass Standard:** One single unchanged system handles all 6 suites above nulls & competitive baselines—no `SelfGating` subclass, no `FactorizedBilinear` subclass, no `4x4` coordinate hack, no manual flag flipping!
