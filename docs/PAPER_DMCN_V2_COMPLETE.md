# DMCN & PDNC (v1–v2): A Unified Stateful Dendritic Neuron Architecture and Backpropagation-Free Local Learning Framework

> **Document Class:** Complete Conceptual, Mathematical, Algorithmic, and Empirical Monograph  
> **Scope:** Covers both the **neuron architecture** (`DMCN` / `DMCNv2`) and the **local training algorithm** (`PDNC` / `PDNCv2`), written so **non-technical readers** can follow every idea via plain-English analogies and worked examples while **researchers and engineers** have every exact equation, step-by-step calculation, pseudocode listing, ablation, and 20-seed artifact.  
> **Codebase:** [`rpn/dmcn_v2/`](../rpn/dmcn_v2/__init__.py) (`v2` unified architecture) & [`rpn/neuron_v2/dmcn/`](../rpn/neuron_v2/dmcn/__init__.py) (`v1` reference)  
> **Integrity Standard:** Governed strictly by [`GEMINI.md`](../GEMINI.md). Every reported number comes directly from immutable 20-seed JSON artifacts under `results/` (pre-registered `PREREG.md`, disjoint validation tuning, mandatory null controls, and explicit reporting of every failed hypothesis).

---

## Executive Summary (The 60-Second Picture)

Almost all modern AI—including large language models and image classifiers—runs on **point neurons** invented in the 1940s–1980s:

$$y = \phi(Wx + b)$$

Think of a point neuron like a **pocket calculator wired straight to a microphone**:
1. It has **no built-in short-term memory** (unless you externally feed it a buffer of past frames).
2. It has **no automatic volume knob** (if sensor gain suddenly jumps `50x` or `100x`, the neuron saturates and its learned weights break).
3. It **overwrites old memories** whenever new tasks arrive (catastrophic forgetting, unless you store and replay old examples).
4. It cannot learn deep layers on its own—it relies on **global backpropagation (`.backward()`)**, an external algorithm that mathematically transports exact forward weight matrices backward across every layer.

**DMCN (*Dendritic Multiplexed Cascade Neuron*)** and **PDNC (*Prospective Dendritic Natural-Credit*)** replace that stateless calculator and global referee with a **self-contained biological circuit** and a **strictly local learning engine** (`requires_grad=False`, zero `.backward()`, zero weight transport, zero replay buffers, zero task IDs):

* **What DMCNv2 IS (the neuron hardware):** Each neuron combines (1) a causal automatic volume knob + single gated scale meter, (2) ringing damped oscillatory "tuning-fork" spines that store stimulus history in fixed memory, (3) pairs of active dendritic branches with human cortical `dCaAP` non-monotonic bumps and multiplicative coincidence detection, and (4) soft lateral competition across neighboring neurons.
* **What PDNCv2 IS (the training algorithm):** Every layer learns locally using (1) **antithetic Weight Mirroring** + **Kolen–Pollack** alignment over an *independent* feedback wire `B_fb` (zero weight transport), (2) **two-pass prospective settling** so hidden and output layers cooperate instead of overshooting, (3) **Block-Diagonal Orthogonal Weight Modification (OWM)** with **null-space-only weight decay** + **Checkpointed Gram–Cholesky** readouts to protect old memories without replay, and (4) **constant-memory TD($\lambda$) eligibility traces** for delayed-reward reinforcement learning.

### Honest Scope & Evidence Snapshot (`n = 20` Held-Out Seeds `[2000..2019]`)
We explicitly do **not** claim to replace backpropagation for pretraining giant vision backbones (`Split-CIFAR-100` uses frozen ImageNet `MobileNetV2` embeddings) or frontier language models. Instead, across **pre-registered 20-seed evaluations**:
* **Unification across 6 incompatible domains (Phase 3 Gauntlet):** **One single frozen `UnifiedDMCNv2Config`** simultaneously achieves **`85.85% ± 0.07%`** on streaming `50x`-shock delayed-cue `Split-MNIST`, **`66.18% ± 0.07%`** on 10-task RGB `Split-CIFAR-100`, **`0.0732 ± 0.0065` NMSE** on `100x` gain shocks, **`100.00%`** on 4-step delayed cues, **`87.00% ± 4.04%`** (`85.50%` pixel-permuted) on raw `16×16` Pixel Pong RL, and **`94.61% ± 0.62%`** on depth-3 `24D Noisy XOR`—while missing `2/6` strict pre-registered thresholds (`Rule × Operand` composition at `80.42% < 85%`, and `24D XOR` `ShuffleApical` ceiling `81.09% > 60%`) and trailing `Persistence` slightly on Lorenz (`0.0112` vs `0.0097`).
* **Solving `v1`'s continual hidden-layer collapse (Milestone M1 v2):** Fixing unprojected weight decay and pre-projection momentum lifted plastic-L1 `Split-FashionMNIST` (`d=256`, 1 pass, 0 replay) from `67.12%` (`v1`) to **`80.54% ± 0.18%`** (`+60.60 pp` over `-OWM`), matching frozen L1 (`80.84%`).
* **Coordinate-free visual RL breakthrough (Milestone M2 v3):** Removing redundant readout conditioning, initializing Critic/Actor heads near zero (`0.03x`/`0.12x`), and adding Weight Mirroring (`cos = 0.9996`) lifted raw `16×16` Pixel Pong—with **zero** `4×4` spatial patch masks—from `64.70%` (`SD 12.72%`) to **`81.40% ± 3.42%`** (`SD 7.80%`) and **`82.05% ± 3.28%`** under random pixel permutation. *(Fairness disclosure: M2 v3 used `2x` L1 weights and TD($\lambda$) vs. `v1`'s `65.5k`-weight Monte Carlo `TorchA2CBaseline` at `72.30%`.)*

---

## Table of Contents
1. [Why Standard Neurons Fail: Four Broken Assumptions](#1-why-standard-neurons-fail-four-broken-assumptions)
2. [Biological Foundations & Design Lineage (`v1` to `v2`)](#2-biological-foundations--design-lineage-v1-to-v2)
3. [The `DMCNv2` Neuron Architecture: Intuition, Diagrams & Exact Math](#3-the-dmcnv2-neuron-architecture-intuition-diagrams--exact-math)
4. [The `PDNCv2` Local Learning Algorithm: Complete Formulations & Worked Calculations](#4-the-pdncv2-local-learning-algorithm-complete-formulations--worked-calculations)
5. [Step-by-Step Worked Numerical Walkthrough (From Raw Input to Weight Update)](#5-step-by-step-worked-numerical-walkthrough-from-raw-input-to-weight-update)
6. [Experimental Integrity Protocol (`GEMINI.md`)](#6-experimental-integrity-protocol-geminimd)
7. [Empirical Results: `v1` Reference & `v2` Pre-Registered 20-Seed Benchmarks](#7-empirical-results-v1-reference--v2-pre-registered-20-seed-benchmarks)
8. [Honest Negative Results, Refutations & Open Limitations](#8-honest-negative-results-refutations--open-limitations)
9. [Conclusion & Reproducibility Guide](#9-conclusion--reproducibility-guide)
10. [Appendix: Frozen Hyperparameters, Code Map & References](#10-appendix-frozen-hyperparameters-code-map--references)

---

## 1. Why Standard Neurons Fail: Four Broken Assumptions

Imagine trying to drive a car whose dashboard only shows a single frozen photograph of the road right now, whose speedometer explodes if you switch from miles to kilometers, and whose driver forgets how to brake the moment they learn how to parallel park.

That is essentially what happens when a standard stateless point neuron $y = \phi(Wx + b)$ is deployed in real-time, non-stationary streams:

| Failure Mode | Everyday Analogy | Mathematical Root Cause in Standard AI |
|---|---|---|
| **1. Amplitude Fragility** | Walking from a dark bedroom into midday sun without pupils adjusting—everything washes out to pure white. | Multiplying unnormalized $x_t$ by fixed $W$ pushes $Wx_t$ deep into $\tanh$/sigmoid saturation whenever sensor gain jumps `50x–100x`. Future statistics are unknown in causal streams. |
| **2. Temporal Amnesia** | Watching a tennis match one disconnected snapshot at a time—you cannot tell which way the ball is moving. | $y_t = \phi(Wx_t + b)$ is memoryless. External frame buffers scale RAM with history length $T$, and standard gradient-trained RNNs/GRUs suffer severe forgetting across sequential tasks. |
| **3. Catastrophic Overwriting** | Writing every new phone number directly on top of the previous one on the same line of a chalkboard. | Gradient descent updates shared weights $W$ along whatever direction reduces *today's* loss, overwriting weights tuned for earlier tasks unless old data is stored and replayed. |
| **4. Non-Local Weight Transport** | An orchestra where the conductor must read the exact tension of every violin string before telling the cellist how to adjust. | Standard backpropagation computes $\delta_\ell = (W_{\ell+1}^\top \delta_{\ell+1}) \odot \phi'(u_\ell)$, requiring feedback wires to know the exact transpose $W_{\ell+1}^\top$ of separate forward synapses—biologically implausible and costly in neuromorphic hardware. |

### Clarifying Architecture vs. Training Algorithm

Much of the bio-inspired ML literature blurs what the **neuron computes** with how **synapses change**. Throughout this work we separate them cleanly:

* **`DMCN` / `DMCNv2` (*Architecture*):** What sits inside each neuron and layer (`UnifiedDendriticLayer`)—causal gain control, complex oscillatory spines, active `dCaAP` + multiplicative branch pairs, lateral competition, and block precision/Gram buffers.
* **`PDNC` / `PDNCv2` (*Learning Algorithm*):** How multi-layer weights and feedback wires update **without `.backward()`**—antithetic Weight Mirroring, symmetric Kolen–Pollack feedback updates, two-pass prospective settling, Burst-Gated Oja, Block-OWM subspace projection with null-space-only decay, and TD($\lambda$) eligibility traces.

---

## 2. Biological Foundations & Design Lineage (`v1` to `v2`)

### 2.1 Five Cortical Principles Used as Design Inspiration

*(Per `GEMINI.md` §11, biology serves as **design inspiration**, not proof of correctness; every mechanism below is validated by ablation.)*

1. **Multi-Compartment Active Dendrites (Poirazi et al., 2003; Larkum, 2013; Gidon et al., 2020):** Real cortical pyramidal neurons do not sum all inputs at one point. Basal branches compute local nonlinear plateaus, apical tufts receive top-down contextual signals, and human L2/3 dendritic calcium action potentials (**dCaAPs**) exhibit *non-monotonic* tuning (peaking at intermediate drive and shutting off under excess excitation, enabling single-cell XOR).
2. **Causal Retinal/Synaptic Gain Control & Homeostasis (Carandini & Heeger; Turrigiano, 1998):** Biological sensory circuits divide neural responses by local pooled energy strictly from past/current activity, preserving contrast invariance across orders of magnitude of illumination.
3. **Continuous-Time Oscillatory & State-Space Traces (Voelker & Eliasmith, 2018; LRU / Orvieto et al.):** Damped complex resonators convert elapsed time into phase rotation in constant $O(K d_{\text{in}})$ state.
4. **Two-Compartment Credit Without Weight Transport (Kolen & Pollack, 1994; Lillicrap et al., 2016; Akrout et al., 2019; Sacramento et al., 2018; Song et al., 2024):** Separate feedback weights align locally to forward Jacobians via endpoint updates or zero-mean probes (*Weight Mirrors*), and hidden activities settle toward apical targets (*Prospective Configuration*) before upper weights commit.
5. **Three-Factor Eligibility & Orthogonal Subspace Consolidation (Gerstner et al., 2018; Zeng et al., 2019; Benna & Fusi, 2016; Zhuang et al., 2022):** Synapses tag recent co-activity in fading eligibility traces gated by scalar neuromodulators (TD surprise), while orthogonal precision matrices (`OWM` / `Woodbury` / `Gram–Cholesky`) steer new updates away from previously occupied subspaces.

### 2.2 Why `v1` Needed Unification into `v2`

In `v1` (`rpn/neuron_v2/dmcn/`), our benchmarks succeeded inside individual regimes, yet inspecting the codebase ([`ARCHITECTURE_V2_PLAN.md`](v2/ARCHITECTURE_V2_PLAN.md)) revealed **five structural fractures**:

1. **Four separate task-specific classes:** `DMCNTorchLayer` handled static/temporal continual learning, `SelfGatingDMCNLayer` spawned **4 duplicate mini-networks** (`raw`, `homeo`, `spine`, `transient`) for Lorenz vs. `100x` shocks, `FactorizedBilinearDMCNLayer` existed solely for compositionality, and `PDNCLayer` stripped away complex spines, dCaAPs, and bilinear branches to train hidden layers.
2. **An empirical bug + algebraic clash in `v1` plastic continual learning:** On compact `d = 256` `Split-FashionMNIST`, plastic Layer-1 `PDNC Subspace` dropped to `70.13%` (and `67.12%` in 1-pass re-run) vs. `80.72%` frozen. Code audit of `rpn/neuron_v2/dmcn/pdnc.py` (lines `338–359`) exposed two root causes:
   * **Unprojected isotropic weight decay** (`self.W *= 1 - wd_w`) ran even in `subspace` mode, steadily shrinking old-task weights inside protected subspaces.
   * **Pre-projection elementwise Adam/RMS** divided coordinates unevenly *before* multiplying by `P_prec`, corrupting the orthogonal null-space guarantee $\Delta W_1 x_{\text{old}} \approx 0$.
3. **Refuted blind unsupervised vision:** Unsupervised Motion-Oja (`dmcn_pong_pixel_unsup_v1`) dropped Pixel Pong hit rate from `45.30%` (frozen) to **`39.05%`** because unrewarded competition latched onto bright slow paddles and ignored the dim 1-pixel ball.
4. **Hardcoded 2D coordinate inductive bias:** `Local-Patch PDNC` reached `72.25%` on `16×16` Pixel Pong only via `make_patch_receptive_field_mask(16, 16, patch_size=4, stride=2)`, failing on arbitrary/permuted inputs.
5. **RL cold-start & readout double-conditioning variance:** Early unaligned $B_{\text{fb}}$ and double-conditioned RL heads caused wide RL variance (`SD = 10.69%–12.72%`).

**`DMCNv2` / `PDNCv2` resolves all five in one unified codebase (`rpn/dmcn_v2/`).**

---

## 3. The `DMCNv2` Neuron Architecture: Intuition, Diagrams & Exact Math

![DMCNv2 Architecture and PDNCv2 Local Learning Overview](figures_v2/fig_v2_0_architecture.png)

**Figure 1.** *Complete `DMCNv2` / `PDNCv2` circuit (`rpn/dmcn_v2/`). **Panel A:** Every dendritic layer passes inputs through (1) a causal volume knob + single gated scale meter, (2) present/transient/complex-oscillator spines, (3) paired active branches (`tanh` + `dCaAP` + multiplicative coincidence), and divisive lateral competition. **Panel B:** Local `PDNCv2` learning updates weights without `.backward()` using Weight-Mirrored reciprocal wires `B_fb`, 2-pass prospective settling, Block-OWM with null-space-only decay, and $O(1)$ TD($\lambda$) eligibility traces.*

---

### 3.1 Stage 1 — Causal Volume Knob & Scale Meter (`_condition_input` / `_condition_sequence`)

#### Plain-English Intuition
Suppose you are listening to a speech where someone suddenly whispers `10x` softer or shouts `10x` louder. Your brain normalizes the volume using **only what you have heard up to this exact millisecond** (it cannot peek at next minute's audio!). At the same time, you don't want to throw away *knowing* whether the sound is loud or soft if loudness actually helps predict physics.

#### Exact Mathematics
Given incoming input $x_t \in \mathbb{R}^{d_{\text{in}}}$ at step $t$ (single step `bsz = 1` or causal sequence `(B, T, d_in)`):

1. **Instantaneous mean squared energy:**
   $$q_t = \frac{1}{d_{\text{in}}} \sum_{j=1}^{d_{\text{in}}} x_{t,j}^2$$

2. **Fast-attack, slow-release causal energy envelope** ($\alpha_{\text{rms}} = 0.02$ default):
   $$e_0 = q_0, \qquad e_t = \max\!\big((1 - \alpha_{\text{rms}})\, e_{t-1},\; q_t\big) \quad (t \ge 1)$$
   *(For unordered i.i.d. mini-batches `bsz > 1` with 2D shape `(B, d_in)`, $e_t = q_t$ per sample so samples never leak into each other.)*

3. **Shock-invariant normalized vector & single gated log-energy scalar:**
   $$\tilde{x}_t = \operatorname{clip}\!\left(\frac{x_t}{\sqrt{e_t + \epsilon_{\text{rms}}}},\; -8,\; 8\right), \qquad s_{\text{raw}}(t) = \tanh\!\left(\frac{1}{2}\log(e_t + \epsilon_{\text{rms}})\right)$$
   $$s_{\text{feat}}(t) = g_{\text{scale}} \cdot s_{\text{raw}}(t), \qquad g_{\text{scale}} = \sigma(\text{scale\_gate\_logit}) \in (0, 1)$$

> **Proposition 1 (Exact Positive Gain-Shock Invariance, verified in `test_dmcn_v2.py`):**  
> *For any input stream $x_{0:T}$ and positive multiplier $g > 0$ ($x'_t = g x_t$), $e_t(gx) = g^2 e_t(x)$ for every $t \ge 0$. Whenever $g^2 e_t(x) \gg \epsilon_{\text{rms}}$, $\tilde{x}'_t = \tilde{x}_t$ identically at every step $t \ge 0$, using strictly causal information.*  
> *Proof:* Base case $e_0(gx) = \frac{1}{d_{\text{in}}}\|gx_0\|_2^2 = g^2 e_0(x)$. By induction, $\max((1-\alpha)g^2 e_{t-1}, g^2 q_t) = g^2 e_t(x)$. Dividing $g x_t$ by $\sqrt{g^2 e_t(x) + \epsilon_{\text{rms}}}$ cancels $g$ identically. $\square$

**How the single scale gate replaces `v1`'s 4 duplicate mini-networks:** Instead of running 4 separate networks (`SelfGatingDMCNLayer`), `DMCNv2` updates one scalar parameter `scale_gate_logit` locally using the layer's own apical error:

$$\Delta\,\text{scale\_gate\_logit} = \eta_{\text{scale}} \cdot \operatorname{clip}\!\Big(\mathbb{E}\big[(\delta_{\text{branch}} \cdot w_{\text{scale}}) \odot s_{\text{raw}}\big]\, g_{\text{scale}}(1 - g_{\text{scale}}),\; -1,\; 1\Big)$$

If random `100x` shocks corrupt predictions, pushing $g_{\text{scale}} \to 0$ removes the scale channel; if amplitude helps, $g_{\text{scale}} \to 1$.

---

### 3.2 Stage 2 — Motion Detector & Ringing "Tuning-Fork" Spines

#### Plain-English Intuition
Imagine tapping a row of $K$ metal tuning forks every time a frame arrives. Each fork rings at a different pitch ($\omega_k$) and fades at a different speed ($\tau_k$). If a clue hits at $t=0$ and the next 4 frames are blank noise, the tuning forks are still vibrating and twisting in angle at $t=4$—telling the neuron both **what** the clue was and **how many ticks ago** it arrived, without storing a single old frame!

#### Exact Mathematics
1. **Causal Fast Transient (Motion / Change Detector):**
   With $\alpha_{\text{tr}} = 1 - \exp(-\Delta t / \tau_{\text{tr}})$ ($\tau_{\text{tr}} = 2.0$):
   $$\Delta \tilde{x}_0 = 0, \qquad \Delta \tilde{x}_t = \tilde{x}_t - \bar{x}_{t-1}, \qquad \bar{x}_t = (1 - \alpha_{\text{tr}})\bar{x}_{t-1} + \alpha_{\text{tr}} \tilde{x}_t$$

2. **Complex Zero-Order-Hold (ZOH) Oscillatory Spine Bank:**
   For $k \in \{0, \dots, K-1\}$ with log-spaced time constants $\tau_k \in [\tau_{\min}, \tau_{\max}]$ and linearly spaced frequencies $\omega_k \in [0, 2.2]$ (`mode 0` is purely real exponential decay, $\omega_0 = 0$), let $r_k = \exp(-\Delta t / \tau_k)$:
   $$z_k[t] = r_k e^{i \omega_k \Delta t}\, z_k[t-1] + (1 - r_k)\,\tilde{x}_t \in \mathbb{C}^{d_{\text{in}}}$$
   Written explicitly in real arithmetic inside `neuron.py`:
   $$\operatorname{Re}(z_k[t]) = r_k \big(\cos(\omega_k \Delta t)\operatorname{Re}(z_k[t-1]) - \sin(\omega_k \Delta t)\operatorname{Im}(z_k[t-1])\big) + (1 - r_k)\tilde{x}_t$$
   $$\operatorname{Im}(z_k[t]) = r_k \big(\sin(\omega_k \Delta t)\operatorname{Re}(z_k[t-1]) + \cos(\omega_k \Delta t)\operatorname{Im}(z_k[t-1])\big)$$

3. **Assembled Presynaptic Dendritic Feature Vector $\psi(t)$:**
   $$\psi(t) = \Big[\tilde{x}_t;\; \Delta \tilde{x}_t;\; \operatorname{Re}(z_0[t]); \dots; \operatorname{Re}(z_{K-1}[t]);\; \operatorname{Im}(z_0[t]); \dots; \operatorname{Im}(z_{K-1}[t]);\; s_{\text{feat}}(t);\; 1\Big] \in \mathbb{R}^{d_\psi}$$
   where $d_\psi = (2 + 2K) d_{\text{in}} + 2$ (or $2 d_{\text{in}} + 2$ when $K = 0$). **In-sequence state memory is strictly $O(K d_{\text{in}})$—constant $O(1)$ in stream length $T$.**

   *(For clean linear readout layers `linear_readout=True`, conditioning and spines are bypassed: $\psi(t) = [x_t;\; 1] \in \mathbb{R}^{d_{\text{in}}+1}$. This proved critical in M2 v3 so readouts do not double-normalize hidden activations.)*

---

### 3.3 Stage 3 — Paired Active Dendrites (`dCaAP` + Coincidence) & Lateral Competition

#### Plain-English Intuition
A standard neuron has one mouth eating one giant smoothie of all inputs. A `DMCNv2` neuron has **paired dendritic arms** (at least 2 branches per neuron):
* Each arm has a **Goldilocks ("not too quiet, not too loud") detector** inspired by human `dCaAP` channels: if input is 0, it stays quiet; if input is moderate (`+1` or `+1`), it fires strongly; if *both* inputs slam it to `+2`, it turns back down—solving XOR inside one compartment!
* Then each pair of arms $(A, B)$ both **adds** and **multiplies** ($A + B + \gamma_{\text{mul}} A \cdot B$). The multiplication $A \cdot B$ acts like a biological AND/coincidence lock: it fires strongest when *both* branch A ("what rule?") and branch B ("what operand?") agree simultaneously.

#### Exact Mathematics
Each output unit $i \in \{1, \dots, d_{\text{out}}\}$ owns $B$ dendritic branches ($B \ge 2$, even; total rows $R = d_{\text{out}} \cdot B$). For dendritic drive $u_{i,b} = (W \odot M)_{(i,b),:} \psi(t)$ (where $M \in \{0, 1\}^{R \times d_\psi}$ is the topology mask):

1. **Smooth `tanh` + `dCaAP` Non-Monotonic Branch Activation** (mixing weight $\rho = \text{dcaap\_mix}$, $\beta = 4.0$, $\vartheta_{\text{on}} = 0.4$, $\vartheta_{\text{off}} = 1.6$):
   $$\phi_{\text{branch}}(u) = (1 - \rho)\tanh(u) + \rho\Big(\sigma\big(\beta(u - \vartheta_{\text{on}})\big) - \sigma\big(\beta(u - \vartheta_{\text{off}})\big)\Big)$$
   with exact local derivative:
   $$\phi'_{\text{branch}}(u) = (1 - \rho)(1 - \tanh^2 u) + \rho\,\beta\Big(s_{\text{on}}(1 - s_{\text{on}}) - s_{\text{off}}(1 - s_{\text{off}})\Big)$$
   where $s_{\text{on}} = \sigma(\beta(u - \vartheta_{\text{on}}))$ and $s_{\text{off}} = \sigma(\beta(u - \vartheta_{\text{off}}))$.

2. **Paired Additive + Multiplicative Integration:**
   $$d_{i,b} = \phi_{\text{branch}}(u_{i,b}), \qquad v_i = \sum_{k=0}^{B/2 - 1} \Big(d_{i,2k} + d_{i,2k+1} + \gamma_{\text{mul}}\, d_{i,2k} d_{i,2k+1}\Big)$$

3. **Soma Nonlinearity & Divisive Lateral Competition** (hidden layers):
   $$z_i = \tanh(v_i), \qquad L(z) = 1 + \frac{c_{\text{lat}}}{d_{\text{out}}} \sum_{j=1}^{d_{\text{out}}} z_j^2, \qquad h_i = \frac{z_i}{\sqrt{L(z)}}$$
   *(Readout layers omit $\tanh$ and lateral inhibition, emitting $h = v$ directly.)*

4. **Exact Local Backward Derivative Through Competition & Branch Pairs (`_apical_to_branch_error`):**
   Given top-down apical drive $a \in \mathbb{R}^{d_{\text{out}}}$, every term differentiates cleanly in $O(d_{\text{out}})$ **using cached forward values only (zero autograd)**:
   $$\frac{\partial \mathcal{L}}{\partial z_i} = \frac{a_i}{\sqrt{L(z)}} - \frac{c_{\text{lat}}}{d_{\text{out}}}\,\frac{\langle a, z \rangle}{L(z)^{3/2}}\, z_i, \qquad \delta_{\text{soma}, i} = \frac{\partial \mathcal{L}}{\partial z_i}\,(1 - z_i^2)$$
   $$\delta_{\text{branch}, (i, 2k)} = \delta_{\text{soma}, i}\,\big(1 + \gamma_{\text{mul}}\, d_{i, 2k+1}\big)\,\phi'_{\text{branch}}(u_{i, 2k}), \qquad \delta_{\text{branch}, (i, 2k+1)} = \delta_{\text{soma}, i}\,\big(1 + \gamma_{\text{mul}}\, d_{i, 2k}\big)\,\phi'_{\text{branch}}(u_{i, 2k+1})$$

---

## 4. The `PDNCv2` Local Learning Algorithm: Complete Formulations & Worked Calculations

How does a multi-layer network of `DMCNv2` neurons learn without `loss.backward()` and without reading forward weights $W^\top$? **`PDNCv2`** combines **five** local rules.

### 4.1 Rule 1 — Separate Feedback Wires, Antithetic Weight Mirroring & Kolen–Pollack Alignment

#### Plain-English Intuition
Suppose you are blindfolded at the top of a hill trying to guide a friend at the bottom using a walkie-talkie, except your radios weren't calibrated at the factory—turning *your* dial clockwise might make them step north, east, or backward! Before the hike starts, your friend takes tiny random test steps forward and backward (`+ξ`, `-ξ`) while you measure which direction the rope tugs. Within 40 tiny wiggles, your feedback wire `B_fb` learns the exact reverse map of your friend's body **without ever looking inside their muscles**.

#### Exact Mathematics
* **Zero Weight Transport Initialization:** Forward weights $W_\ell \in \mathbb{R}^{R \times d_\psi}$ and reciprocal apical weights $B_{\text{fb}, \ell} \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ are drawn from **strictly disjoint RNG streams** (`seed` vs. `seed + 7919`).
* **Antithetic Weight Mirroring (`weight_mirror_step`):** Draw probe batch $\xi \sim \mathcal{N}(0, \sigma_p^2 I)$ (`batch_probes=32`, `probe_std=0.5`), evaluate the layer statelessly at $+\xi$ and $-\xi$ (even terms such as bias, log-energy, and quadratic products cancel identically!), and update $B_{\text{fb}}$:
  $$\Delta h(\xi) = \frac{1}{2}\big(f(+\xi) - f(-\xi)\big), \qquad \widehat{J^\top} = \frac{X_{\text{norm}}(+\xi)^\top \Delta h(\xi)}{B_p \cdot \mathbb{E}[x_{\text{norm}}^2]}$$
  $$B_{\text{fb}} \leftarrow (1 - \eta_{\text{wm}}) B_{\text{fb}} + \eta_{\text{wm}}\, \widehat{J^\top}$$
* **Online Kolen–Pollack Reciprocal Maintenance:** During every learning step, $W$ and $B_{\text{fb}}$ receive matched local endpoint outer products ($g_b = \frac{1}{B} X_{\text{norm}}^\top \delta_{\text{soma}}$) and matched decay $\lambda_{\text{kp}}$:
  $$\Delta B_{\text{fb}} = \eta_{\text{fb}}\left(\frac{g_b}{\sqrt{\hat{v}_b} + \epsilon_{\text{opt}}} - \lambda_{\text{kp}} B_{\text{fb}}\right)$$
  Across 20 Pixel Pong seeds (`M2 v3`), this drives feedback alignment cosine $\cos(B_{\text{fb}}, J^\top)$ to **`0.9996 ± 0.00003`**.

---

### 4.2 Rule 2 — Two-Pass Prospective Dendritic Settling (`UnifiedDMCNv2Network`)

#### Plain-English Intuition
If two carpenters are carrying opposite ends of a long beam and both step blindly at the exact same instant based on where the beam *used* to be, they wobble and overshoot. Instead, in `PDNCv2`, the **bottom layer steps slightly first ($\beta = 0.5$)**, the beam settles into its new position ($h_{\text{settled}}$), and then the **top layer updates against that settled position**.

#### Exact Mathematics (`learn_step` in `network.py`)
Given input $x$, target $y^*$, and initial forward prediction $y^{(0)} = f_L(\dots f_1(x))$ with output residual $e^{(0)} = y^* - y^{(0)}$:
1. **Apical Sweep (read-only):** Propagate $a_{L-1} = e^{(0)}$, $a_{\ell-1} = \delta_{\text{soma}, \ell} B_{\text{fb}, \ell}^\top$ downward without mutating weights.
2. **Hidden Settling Step:** Each hidden layer $\ell < L$ takes a prospective local step with scale $\beta = 0.5$: $\Delta W_\ell = \beta\, \eta\, \text{PDNC\_step}(a_\ell)$.
3. **Forward Re-Settle:** Recompute $h_1^{\text{settled}} = \text{recompute\_cached}()$ at layer $1$, pass forward through layers $2 \dots L$, giving $y_{\text{settled}}$ and residual $e_{\text{settled}} = y^* - y_{\text{settled}}$.
4. **Readout Consolidation & Residual Hidden Step:** Top layer $L$ accumulates $(h_{L-1}^{\text{settled}}, y^*)$ into its `CheckpointedGramHead` (or updates with $e_{\text{settled}}$), and if $1 - \beta > 0$, hidden layers take the remaining $(1 - \beta)$ step using $a_{\text{settled}}$ (without double-updating the OWM projector).

---

### 4.3 Rule 3 — Continual Memory Protection: Block-OWM, Null-Space Decay & Gram–Cholesky

#### Plain-English Intuition (Why `v1` Failed and `v2` Fixed It)
Think of a layer's weight space like a **big empty notebook** with 1,000 orthogonal pages:
* **Naive backprop** scribbles every new task right across Page 1, destroying Task 0.
* **Orthogonal Weight Modification (OWM)** keeps a map $P$ of which pages are already written on. When Task 1 arrives, $P$ automatically steers the pen onto **blank pages** ($g_{\text{proj}} = g \cdot P$, where $g_{\text{proj}} x_{\text{old}} \approx 0$).
* **The `v1` bug we uncovered:** In `v1`, even when OWM steered the pen to blank pages, **global weight decay (`W *= 1 - wd`) erased ink from ALL pages—including Page 1!** Worse, `v1` applied Adam's per-coordinate step sizes *before* multiplying by $P$, twisting the pen back onto Page 1.
* **The `v2` fix (`BlockOWMProjector` + `neuron.py`):**
  1. Project the **raw local gradient first**: $g_{\text{proj}} = \text{Project}_P(g_w)$.
  2. Apply **subspace-preserving per-branch scalar RMS**: scale each branch *row* $r$ by a single positive scalar $c_r$. Because $(c_r\, g_{\text{proj}, r}) \cdot x_{\text{old}} = c_r (g_{\text{proj}, r} \cdot x_{\text{old}}) = 0$, the orthogonal zero-interference guarantee stays mathematically exact!
  3. Apply **null-space-only weight decay**: shrink only the unused-page component $\lambda_{\text{kp}}\, \text{Project}_P(W)$—leaving written memories on old pages untouched (`0.0163` relative drift across 5 sequential FashionMNIST tasks vs. `0.8993` without OWM).

#### Exact Mathematics
* **Block-Diagonal OWM + MESU Plasticity Floor (`plasticity.py`):**
  Partition $\psi \in \mathbb{R}^{d_\psi}$ into $B_{\text{blk}}$ blocks (with $B_{\text{blk}} = 1$ giving full-rank OWM). Each block initializes $P_k = I$ and updates on batch block $X_k \in \mathbb{R}^{B \times d_k}$ via exact Woodbury inversion:
  $$K_k = P_k X_k^\top, \qquad S_k = \lambda_{\text{owm}} I_B + X_k K_k, \qquad P_k \leftarrow \frac{1}{2}\Big[(P_k - K_k S_k^{-1} K_k^\top) + (P_k - K_k S_k^{-1} K_k^\top)^\top\Big]$$
  When projecting a gradient $G_k$ (or weight $W_k$) with MESU floor $f \in [0, 1]$:
  $$\text{Project}_{P}(G)_k = (1 - f)(G_k P_k) + f\, G_k$$
  Full update per branch row $r$ (in OWM mode, `active_r = sum(mask_r)`):
  $$\text{row\_sq}_r = \frac{\|(g_{\text{proj}})_r\|_2^2}{\max(1, \text{active}_r)}, \qquad v_r \leftarrow \beta_2 v_r + (1 - \beta_2)\,\text{row\_sq}_r, \qquad g_{\text{cond}, r} = \frac{(g_{\text{proj}})_r}{\sqrt{v_r / (1 - \beta_2^t)} + \epsilon_{\text{opt}}}$$
  $$\Delta W = \eta\,\operatorname{clip}\!\Big(g_{\text{cond}} - \lambda_{\text{kp}}\,\text{Project}_P(W),\; -c_{\text{clip}},\; c_{\text{clip}}\Big) \odot M$$
* **Checkpointed Gram–Cholesky Readout (`CheckpointedGramHead`):**
  For linear readout heads in continual streams, accumulating exact normal equations in-place:
  $$G_{\text{gram}} = \lambda_{\text{ridge}} I + \sum_{t} \psi_t^\top \psi_t, \qquad H_{\text{cross}} = \sum_{t} \psi_t^\top Y_t$$
  and solving once per checkpoint via Cholesky factorization $W^\top = \operatorname{cholesky\_solve}(H_{\text{cross}}, \operatorname{cholesky}(G_{\text{gram}}))$ is **algebraically identical** to step-by-step Woodbury RLS (Proposition 2 of `v1`), batch-order invariant, and runs **`3.86x` faster** on GPU (`81,936` samples/s on `Split-MNIST`).

---

### 4.4 Rule 4 — Delayed-Reward RL: $O(1)$ TD($\lambda$) Traces & Unbiased Scaling

#### Plain-English Intuition
In Pong, you move the paddle 15 times before finding out if you hit (`+1`) or missed (`-1`). You cannot wait to replay a video buffer if you want constant memory. Instead, every synapse keeps a fading "sticky note" (`elig_w`) recording which inputs and dendritic branches fired together recently. At each tick, the Critic estimates how much better or worse things look right now (the **TD error**), and modulates all sticky notes locally.

**Two crucial RL lessons discovered in `M2` (`dmcn_v2_m2_pong_rl` $\to$ `v3`):**
1. **Never mean-shift sparse TD errors:** Subtracting a running mean $\bar{\delta}$ from $\delta_t = 0$ on silent frames turns `0` into $-\bar{\delta} \neq 0$, corrupting all intermediate steps with fake credit! Only divide by a **causal scale-only RMS** (`td_rms_sq` updated at terminal steps) so $\delta_t = 0$ stays exact zero.
2. **Never Frobenius-clip RMS-normalized steps:** Clipping the global norm $\|\Delta W\|_F \le 5.0$ shrinks every weight step by $1 / \sqrt{R \cdot d_\psi}$ (`28x–72x` shrinkage on `128×514` matrices!), freezing Layer-1 learning. **Elementwise clipping** preserves width-invariant step size.
3. **Bypass double conditioning on linear readouts & start Critic near zero:** Applying a second `CausalRMS` + transient stage to hidden activations `h`, or starting `critic.W` large (`0.8x`), floods silent frames with random bootstrap noise. Clean linear readouts (`d_psi = d_in + 1`) + `0.03x` Critic / `0.12x` Actor init lifted Pixel Pong from `64.70%` (`SD 12.72%`) to **`81.40%` (`SD 7.80%`)**.

#### Exact Mathematics
* **Trace Accumulation (`accumulate_eligibility`):**
  $$\text{elig}_W \leftarrow \gamma \lambda\, \text{elig}_W + \frac{1}{B}\,\delta_{\text{branch}}^\top \psi, \qquad \text{elig}_B \leftarrow \gamma \lambda\, \text{elig}_B + \frac{1}{B}\,X_{\text{norm}}^\top \delta_{\text{soma}}$$
* **Unbiased Causal TD Modulation (`apply_td_update` + `apply_rpe`):**
  $$\delta_t = r_t + (1 - \text{done}_t)\,\gamma V(s_{t+1}) - V(s_t), \qquad \tilde{\delta}_t = \operatorname{clip}\!\left(\frac{\delta_t}{\sqrt{\max(0.25, \text{td\_rms\_sq})}},\; -2,\; 2\right)$$
  Accumulate $\text{accum}_{dW} \mathrel{+}= \tilde{\delta}_t\, \text{elig}_W$ locally per tick; consolidate at episode end (`done=True`) using local per-synapse BONG (momentum $\beta_1 = 0.9$, RMS $\beta_2 = 0.99$, needed so rare `1.5%`-duty-cycle ball pixels aren't starved by bright background pixels).

---

### 4.5 Rule 5 — Burst-Gated Oja & Coordinate-Free Correlation-Guided SET

* **Burst-Gated Oja (fixing `v1`'s refuted Motion-Oja):** Unsupervised Oja (`eta_oja = 0.5`) alone locked onto Pong paddles and hurt accuracy (`39.05%` vs `45.30%`). In `DMCNv2`, Hebbian sharpening is gated strictly by local apical burst magnitude $|\delta_{\text{branch}}|$:
  $$g_{\text{oja}} = \frac{1}{B}\big(|\delta_{\text{branch}}| \odot d_{\text{branch}}\big)^\top \psi - \mathbb{E}\big[|\delta_{\text{branch}}| \odot d_{\text{branch}}^2\big]^\top W$$
  When apical surprise $\delta_{\text{branch}} = 0$, $g_{\text{oja}} \equiv 0$ identically (verified in `test_burst_gated_oja_silent_when_apical_zero`).
* **Coordinate-Free SET Rewiring (`SparseTopologyManager`):** When `d_psi >= sparse_threshold` and `density < 1.0`, every `rewire_interval` steps the weakest $k_{\text{swap}}$ active weights per row are pruned and regrown onto inactive presynaptic columns with highest local $|\delta_{\text{branch}}^\top \psi|$ correlation EMA. *(Honest empirical status: in both M1 and M2 validation, dense `density = 1.0` outperformed Erdős–Rényi random sparse wiring, so all M1/M2/Phase-3 winning configs ran dense.)*

---

### 4.6 Complete Pseudocode (`DMCNv2` + `PDNCv2`)

```text
ALGORITHM: Unified DMCNv2 Forward + PDNCv2 Local Plasticity (Zero .backward())
================================================================================
Config: ONE frozen UnifiedDMCNv2Config across layers l = 1..L

WARMUP (before any task data, zero labels):
  For each layer l: run 40 antithetic Weight Mirror probes (+/- xi) -> align B_fb[l]

SUPERVISED / CONTINUAL STREAMING STEP (x, target y*, dt):
  1. Forward pass (l = 1..L):
       If hidden/dendritic layer:
         e_t = max((1 - alpha_rms)*e_{t-1}, mean(x^2))          # Causal volume knob
         x_norm = clip(x / sqrt(e_t + eps), -8, 8)
         s_raw = tanh(0.5 * log(e_t + eps))
         Update causal transient (x_norm - ema) & complex spines z_k[t]
         psi = [x_norm, transient, Re(z), Im(z), sigmoid(g)*s_raw, 1]
         u = psi @ (W * mask)^T;  d = phi_branch(u)             # tanh + dCaAP
         v = sum_pairs(d_even + d_odd + gamma_mul * d_even * d_odd)
         h = tanh(v) / sqrt(1 + c_lat * mean(tanh(v)^2))        # Lateral competition
       If linear_readout:
         psi = [h_{L-1}, 1];  y_pred = psi @ W_L^T
  2. Prospective Apical Sweep (read-only through disjoint B_fb):
       a_{L-1} = y* - y_pred
       For l = L-1 down to 1: a_{l-1} = apical_to_soma(a_l) @ B_fb[l]^T
  3. Hidden Settling + Orthogonal Protection (l = 1..L-1):
       Compute local g_w, g_b (with optional Burst-Gated Oja)
       g_proj = BlockOWM_Project(g_w)                           # Protect old subspaces
       g_cond = g_proj / sqrt(branch_rms)                       # Subspace-safe scalar RMS
       W_l += beta * eta * clip(g_cond - lambda_kp * Project_P(W_l)) * mask
       B_fb[l] += beta * eta_fb * clip(g_b_cond - lambda_kp * B_fb[l])
       BlockOWM_Update(P_l, psi_l)
  4. Forward Re-Settle & Readout Solve:
       Recompute h_1..h_{L-1} on updated hidden weights -> y_settled
       If CheckpointedGramHead: G += psi_L^T psi_L; H += psi_L^T y* (Cholesky at ckpt)
       Else: update W_L locally on (y* - y_settled)

REINFORCEMENT LEARNING EPISODE (UnifiedDMCNv2ActorCritic, O(1) RAM):
  For each frame t in episode:
    h_t = Encoder(obs_t); logits = Actor(h_t); V_t = Critic(h_t)
    Sample a_t ~ softmax(logits); accumulate TD(lambda) traces elig_W, elig_B
    Step env -> (r_t, obs_{t+1}, done)
    V_{t+1} = 0 if done else Critic(Encoder(obs_{t+1}, stateless=True), stateless=True)
    td_err = r_t + gamma * V_{t+1} - V_t
    td_norm = clip(td_err / sqrt(max(0.25, td_rms_sq)), -2, 2) # Scale-only (0 -> 0!)
    accum_dW += td_norm * elig_W                                # Accumulate in O(1) RAM
    If done: update td_rms_sq; apply elementwise-clipped BONG step to Encoder, Actor, Critic
```

---

## 5. Step-by-Step Worked Numerical Walkthrough (From Raw Input to Weight Update)

To make every equation concrete without hiding behind symbols, let's trace **real numbers** through the key `DMCNv2` equations by hand.

### 5.1 Worked Example A — Surviving a `100x` Sensor Gain Shock
Suppose a 2-channel sensor sees $x_0 = [0.6, -0.8]$ at $t=0$, and at $t=1$ the sensor gain jumps `100x` on a new signal $x_1 = [60.0, -80.0]$ ($\epsilon_{\text{rms}} = 10^{-6}$, $\alpha_{\text{rms}} = 0.02$).

* **Standard neuron:** Input jumps from magnitude $1.0$ to $100.0$; $Wx_1$ explodes by `100x`, saturating $\tanh(100) \approx 1.000000$ with zero gradient.
* **`DMCNv2` causal volume knob:**
  * At $t=0$: $q_0 = \frac{1}{2}(0.6^2 + (-0.8)^2) = \frac{1}{2}(1.0) = 0.50$. Thus $e_0 = 0.50$, $\sqrt{e_0} \approx 0.7071$, and:
    $$\tilde{x}_0 = \frac{[0.6, -0.8]}{0.7071} = [0.8485,\; -1.1314]$$
  * At $t=1$ (`100x` jump): $q_1 = \frac{1}{2}(60^2 + (-80)^2) = 5000.0$.
    Since $0.98 \cdot e_0 = 0.49 < 5000.0$, the fast-attack `max` snaps immediately to $e_1 = 5000.0$, $\sqrt{e_1} \approx 70.7107$:
    $$\tilde{x}_1 = \frac{[60.0, -80.0]}{70.7107} = [0.8485,\; -1.1314] = \tilde{x}_0$$
  * Even if at $t=2$ the signal drops back down to $x_2 = [0.3, -0.4]$ ($q_2 = 0.125$), slow release $0.98 \times 5000 = 4900$ prevents sudden over-amplification of faint noise immediately after a loud spike, decaying smoothly back over $\sim 50$ steps.

### 5.2 Worked Example B — Remembering Pulse Order Across Silence via Complex Spines
Suppose a single input channel receives a pulse **only at $t=0$** ($x_0 = 1$, $x_1 = x_2 = 0$) vs. a pulse **only at $t=2$** ($x_0 = x_1 = 0$, $x_2 = 1$). Let a single spine have $\tau = 4.0$ ($r = e^{-1/4} \approx 0.7788$, $1 - r \approx 0.2212$) and rotation $\omega = \pi/2$ ($\cos = 0, \sin = 1$):

* **Case 1 (Early pulse at $t=0$, followed by silence):**
  * $t=0$: $z[0] = (1 - r)(1) = 0.2212 + 0i$
  * $t=1$: $z[1] = r \cdot i \cdot (0.2212) = 0 + 0.1723i$
  * $t=2$: $z[2] = r \cdot i \cdot (0.1723i) = -0.1342 + 0i \implies [\text{Re}, \text{Im}] = [-0.1342,\; 0.0000]$
* **Case 2 (Late pulse at $t=2$):**
  * $t=0, 1$: $z[0] = z[1] = 0$
  * $t=2$: $z[2] = 0.2212 + 0i \implies [\text{Re}, \text{Im}] = [+0.2212,\; 0.0000]$

At readout time $t=2$, **early** vs. **late** pulses sit in opposite halves of $(\operatorname{Re}(z), \operatorname{Im}(z))$ space (`-0.134` vs `+0.221`), making temporal order **linearly separable** in constant $O(K d_{\text{in}})$ memory—whereas pooling frames together would lose order completely.

### 5.3 Worked Example C — Exact Woodbury vs. Gram–Cholesky Equivalence (1D Readout)
Suppose a readout has 1 feature $\psi$ with ridge $\lambda = 1.0$ ($P_0 = 1.0, W_0 = 0, G_0 = 1.0, H_0 = 0$) and receives two samples sequentially: $(\psi_1 = 2, y_1 = 4)$ then $(\psi_2 = 1, y_2 = 3)$.

* **Path 1 (Sequential Woodbury):**
  * Step 1: $K_1 = 1(2) = 2$, $S_1 = 1 + 2(2) = 5$, $G_1 = 2/5 = 0.4$, $E_1 = 4 - 0 = 4$.
    $$W_1 = 0 + 4(0.4) = 1.6, \qquad P_1 = 1 - 0.4(2) = 0.2$$
  * Step 2: $K_2 = 0.2(1) = 0.2$, $S_2 = 1 + 1(0.2) = 1.2$, $G_2 = 0.2/1.2 = 1/6$, $E_2 = 3 - 1(1.6) = 1.4$.
    $$W_2 = 1.6 + 1.4\left(\frac{1}{6}\right) = 1.6 + 0.2333 = \frac{11}{6} \approx \mathbf{1.8333}$$
* **Path 2 (Checkpointed Gram–Cholesky):**
  * Accumulate: $G = 1 + 2^2 + 1^2 = 6$, $H = 0 + 2(4) + 1(3) = 11$.
  * Solve: $W = G^{-1} H = 11 / 6 \approx \mathbf{1.8333}$ (exact to floating-point precision, verified across batch partitions in `test_checkpointed_gram_cholesky_matches_exact_ridge_reference`, `3.86x` faster on GPU).

---

## 6. Experimental Integrity Protocol (`GEMINI.md`)

Every experiment reported in Section 7 follows one strict, mechanically checked scientific protocol:
1. **Pre-registration (`PREREG.md`):** Written *before* running test evaluation, locking dataset splits, architecture, baselines, null controls, and falsification bars. Changing anything after seeing test results creates a **new experiment ID** (`_v2`, `_v3`) while preserving prior failure records on disk.
2. **Disjoint Validation vs. Held-Out Test Seeds:** Hyperparameters were tuned solely on validation seeds (`999` or `[995..999]`, logged to `tuning_log.json`). All headline metrics come from **one frozen test run across `20` held-out seeds `[2000..2019]`**, reporting `mean ± 95% CI` ($1.96 \cdot \text{SD} / \sqrt{20}$), `SD`, and `min–max`.
3. **Mandatory Null Controls & Matched Baselines:** Every run executes `Untrained`, `Blind` (zeroed inputs), `Shuffled` (labels/rewards/targets), `Majority`/`Random`, and mechanism ablations (`-OWM`, `-WeightMirror`, `-Eligibility`, `ShuffleApical`, `Frozen L1`) alongside live gradient/analytic baselines inside the **same script**.
4. **Mechanical Gates:** Static integrity linter (`.integrity/integrity_lint.py`), results metadata validator (`.integrity/results_meta.py`), locked integrity test suite (`rpn/tests/integrity/`), and unit test suites (`test_dmcn_v2.py` + `test_dmcn.py`).

---

## 7. Empirical Results: `v1` Reference & `v2` Pre-Registered 20-Seed Benchmarks

### 7.1 `v1` Baseline Results (`rpn/neuron_v2/dmcn/`, 4 Specialized Modules)

For completeness and direct `v1` vs. `v2` comparison, Table 1 summarizes the `v1` 20-seed evaluations (full details in [`PAPER_DRAFT_DMCN.md`](PAPER_DRAFT_DMCN.md)):

**Table 1: `DMCN` / `PDNC` `v1` Reference Baseline Across Specialized Modules (`n = 20`, Seeds `[2000..2019]`).**

| `v1` Specialized Module & Task | Headline Metric (`mean ± 95% CI`) | Strong Reference Baseline | Source Artifact |
|---|---|---|---|
| **Unified `DMCNTorchLayer`** (`50x`-Shock Delayed `Split-MNIST`, 1 pass) | **`90.32% ± 0.06%`** (`P0 ret: 97.77%`) | `Pooled ACIL + CausalRMS`: `68.66%`; `GRU + CausalRMS + ER-200`: `30.88%` | `results/dmcn_unified_temporal_cil_v1/results.json`, `results/dmcn_reviewer_controls_v1/results.json` |
| **`DMCNTorchLayer` Woodbury** (10-Task RGB `Split-CIFAR-100`, `MobileNetV2`) | **`68.65% ± 0.09%`** (`0.0035%` vs Joint FP64) | `Linear-RLS / ACIL`: `64.99%`; `10-ep MLP + ER-500`: `33.54%` | `results/dmcn_reviewer_controls_v1/results.json` |
| **Gram–Cholesky & `95%` Sparse Ternary** (RTX 3060) | `81.9k` samp/s MNIST (`3.86x`); `2.58s` C100 (`2.62x`); Ternary `68.65%` | Dense Woodbury: `21.2k/s` MNIST, `6.76s` C100; BP Adam: `120.7k/s` | `results/dmcn_v4_efficiency_and_patch_pdnc_v1/results.json` |
| **`SelfGatingDMCNLayer`** (1 config, 3 conflicting tasks) | Lorenz `0.0054 ± 0.0013`; `100x` Shock `0.0928 ± 0.0103`; 4-Step `100.00%` | Uniform gate: `0.0064` / `0.1111`; Raw-only Shock: `0.2021` | `results/dmcn_self_gating_v1/results.json` |
| **`FactorizedBilinearDMCNLayer`** (`Rule × Operand` unseen) | **`99.58% ± 0.82%`** (`MSE 0.0017`) | Ablate bilinear: `10.83%`; Dense DMCN: `35.42%`; BP Adam: `83.75%` | `results/dmcn_compositional_v1/results.json` |
| **`4×4` Local-Patch `PDNC`** (`16×16` Pixel Pong, hardcoded 2D mask) | **`72.25% ± 4.68%`** (`SD = 10.69%`, `4,851` L1 syns) | Flat BP A2C (`65.5k`): `72.30% ± 3.05%` (`SD = 6.97%`); Frozen Patch: `30.50%` | `results/dmcn_v4_efficiency_and_patch_pdnc_v1/results.json` |
| **Dense `PDNC Subspace`** (Boundary-free 3-Task Subspace CL) | **`83.28% ± 0.81%`** (`T0 ret: 82.00%`) | BP SGD: `77.85% ± 1.28%`; PDNC Diagonal: `71.70%` | `results/dmcn_pdnc_general_v1/results.json` |
| **`SwarmBoidNetwork`** (16-Boid Wind Field, `640` FLOPs/boid) | Spatial Err **`3.97 ± 0.87`**; `31%` blind **`4.32`** | Tuned PID: `6.30 ± 0.80`; Decoupled blind: `22.54` *(Scrambled `-v` caveat)* | `results/dmcn_swarm_boids_v2/results.json` |

---

### 7.2 `v2` Milestone M1 — Fixing Plastic Hidden-Layer Drift (`dmcn_v2_m1_plastic_fmnist_v2`)

* **Claim:** Under boundary-free, replay-free 1-pass `Split-FashionMNIST` (`784 -> 256 -> 10`, zero task IDs, zero `.backward()`), plastic-L1 `UnifiedDMCNv2Network` (`Block-OWM` + null-space-only decay + subspace-preserving per-branch RMS + Weight Mirroring) achieves `>= 80.5%` accuracy, matches frozen-L1 within `0.5 pp`, retains `>= 75.0%` on Pair 0, and keeps all 4 null controls `<= 15.0%`.
* **Prior Run Record:** Initial run `dmcn_v2_m1_plastic_fmnist` ([results.json](../results/dmcn_v2_m1_plastic_fmnist/results.json)) scored `80.91% ± 0.09%` (`3/4` falsifiers passed) but failed `F4` (`null_shuffled_labels = 39.85%`) due to a benchmark bug that shuffled labels *within* each class pair, leaking 5-pair identity. Following `GEMINI.md` §2.2, we preserved that run and pre-registered `dmcn_v2_m1_plastic_fmnist_v2` with a global 10-class label shuffle using the same `val seed 999`-selected `c4_dense_1blk_owm`.
* **Headline Result (`n = 20`, RTX 3060, `569.6s`, **4/4 Falsifiers PASSED**):** **`80.54% ± 0.18%`** (`SD = 0.41%`, min `79.67%`, max `81.20%`), Pair-0 retention **`86.05% ± 0.33%`**, relative Layer-1 drift **`0.0163 ± 0.0011`**.

![Milestone M1 v2 Plastic Split-FashionMNIST Results](figures_v2/fig_v2_1_m1_plastic_fmnist.png)

**Figure 2.** *Milestone M1 v2 (`n = 20`). **Panel A:** `DMCNv2` Plastic L1 (`80.54%`) eliminates `v1 PDNC Subspace`'s continual collapse (`67.12%`, `+13.42 pp`) and matches `DMCNv2` Frozen L1 (`80.84%`), while ablating OWM collapses accuracy to `19.94%`. **Panel B:** Pair-0 `{0, 1}` retention jumps from `55.06%` (`v1`) and `0.0%` (`-OWM`) to `86.05%`, holding hidden L1 drift at `0.0163` vs. `0.8993` (`-OWM`).*

**Table 2: Boundary-Free `Split-FashionMNIST` (`d_hid = 256`, 1 Pass, 0 Replay, `n = 20`, `dmcn_v2_m1_plastic_fmnist_v2`).**

| Model / Ablation / Baseline / Null | 10-Class Acc (`mean ± 95% CI`) | Pair-0 Ret (`mean ± 95% CI`) | L1 Drift | Falsifier Status |
|---|---:|---:|---:|---|
| **`DMCNv2` Plastic L1 (`c4_dense_1blk_owm`, 0 `.backward()`)** | **`80.54% ± 0.18%`** | **`86.05% ± 0.33%`** | `0.0163` | **PASS** (`F1, F2, F3`) |
| `DMCNv2` Frozen L1 (matched `GramCholesky` head) | `80.84% ± 0.09%` | `86.80% ± 0.23%` | `0.0000` | Parity (`-0.30 pp`) |
| `DMCNv2` Shuffle Apical (`shuffle_apical=True`) | `80.04% ± 0.15%` | — | — | `-0.50 pp` vs intact |
| `DMCNv2` Ablate OWM (`ablate_orthogonal_projector=True`) | **`19.94% ± 0.00%`** | **`0.00%`** | **`0.8993`** | **`-60.60 pp` collapse** |
| `v1 PDNC Subspace` (live `v1` re-run, same 1-pass stream) | `67.12% ± 0.33%` | `55.06% ± 1.03%` | — | `-13.42 pp` behind `v2` |
| `Linear-RLS` (`784 -> 10` exact ridge) | **`81.10% ± 0.00%`** | **`87.50% ± 0.00%`** | — | Raw pixel linear ceiling |
| `BP MLP` (`SGD` / `Adam` / Oracle `EWC`, 0 replay) | `19.92% / 19.88% / 19.89%` | `0.00%` | — | Forgets Pairs 0–3 |
| Nulls (`Blind` / `Majority` / `Shuffled` / `Untrained`) | `10.00% / 10.00% / 9.75% / 9.13%` | — | — | **PASS** (`F4 <= 15%`) |

**What Failed & Limitation:** On validation `seed 999`, 4-block diagonal OWM (`c1`–`c3`, `29.2%–45.0%`) and post-projection sparse masking (`c5`, `54.2%`) failed because ignoring cross-block pixel correlations or masking after `g @ P` breaks $(g P) x_{\text{old}} = 0$. Full-rank `owm_blocks=1, mesu_floor=0` cleanly prevents continual drift (`80.54%`), yet only *matches* frozen L1 (`80.84%`) and raw `Linear-RLS` (`81.10%`) rather than surpassing them.

---

### 7.3 `v2` Milestone M2 — Coordinate-Free Pixel Pong RL (`dmcn_v2_m2_pong_rl_v3`)

* **Claim:** On raw `16×16` Pixel Pong RL (`256` pixels, zero coordinates, zero hardcoded 2D spatial patch masks, zero `.backward()`, zero replay buffer, sparse `+1/-1` terminal reward only), `UnifiedDMCNv2ActorCritic` with clean linear readout heads and near-zero Critic/Actor initialization reaches `>= 68.0%` standard and `>= 66.0%` pixel-permuted hit rates, beats frozen-L1 by `>= 20 pp`, holds cross-seed `SD <= 9.5%`, and keeps all 5 nulls `<= 38.0%`.
* **Prior Run Records (preserved on disk):**
  1. `dmcn_v2_m2_pong_rl` validation failed (`24%–36%`) due to 4 code bugs (Frobenius `grad_clip` `28x–72x` shrinkage, running-mean TD shift on silent frames, `stateless_eval=True` disabling transient motion during greedy rollouts, and scalar RMS starving `1.5%`-duty-cycle ball pixels).
  2. `dmcn_v2_m2_pong_rl_v2` ([results.json](../results/dmcn_v2_m2_pong_rl_v2/results.json)) reached **`64.70% ± 5.57%`** std / **`62.35% ± 5.44%`** perm (`SD = 12.72%`, `cos = 0.9808`), failing `4/5` falsifiers because readouts still applied redundant second-stage conditioning/transient and started Critic weights at `0.8x` scale.
* **Headline Result (`dmcn_v2_m2_pong_rl_v3`, `n = 20`, `1097.3s`, **5/5 Falsifiers PASSED**):**
  * **Standard `16×16` pixels:** **`81.40% ± 3.42%`** (`SD = 7.80%`, min `64.0%`, max `92.0%`; directional tracking `58.94% ± 2.37%`)
  * **Randomly permuted `256` pixels:** **`82.05% ± 3.28%`** (`SD = 7.47%`, min `66.0%`, max `94.0%`)
  * **OOD (faster ball + narrower paddle):** **`58.25% ± 2.97%`** (`SD = 6.77%`, min `43.0%`, max `68.0%`)
  * **Reciprocal feedback alignment (`actor_align_cos`):** **`0.9996 ± 0.00003`** (disjoint RNG, zero weight transport).

![Milestone M2 v3 Coordinate-Free Pixel Pong RL Progression and Controls](figures_v2/fig_v2_2_m2_pong_rl.png)

**Figure 3.** *Raw `16×16` Pixel Pong RL (`n = 20`). **Panel A:** Removing `v1`'s `4×4` coordinate patch hack and fixing readout double-conditioning + Critic init (`M2-v3`) lifts hit rate from `63.4%` (`v1` dense) and `64.7%` (`M2-v2`) to **`81.4%`** standard (`SD 7.8%`) and **`82.0%`** permuted. **Panel B:** Ablations prove causal necessity of plastic Layer 1 (`+37.85 pp`), TD($\lambda$) traces (`+27.05 pp`), Weight Mirroring (`-28.8%` SD), and apical credit (`+56.55 pp` vs. `ShuffleApical`).*

**Table 3: Coordinate-Free `16×16` Pixel Pong RL (`n = 20`, Seeds `[2000..2019]`, `dmcn_v2_m2_pong_rl_v3`).**

| Agent / Ablation / Null | L1 Weights | Std Hit (%) | SD | Perm Hit (%) | OOD Hit (%) |
|---|---:|---:|---:|---:|---:|
| **`DMCNv2` M2-v3 (0 `.backward()`, 0 2D mask)** | `131,584` | **`81.40 ± 3.42`** | `7.80%` | **`82.05 ± 3.28`** | **`58.25 ± 2.97`** |
| `Ablate Weight Mirror` (`ablate_weight_mirror=True`) | `131,584` | `79.15 ± 4.80` | `10.95%` | — | — |
| `Ablate Eligibility` (`ablate_eligibility=True`) | `131,584` | `54.35 ± 6.89` | `15.72%` | — | — |
| `Frozen Layer 1` | `131,584` | `43.55 ± 3.75` | `8.55%` | — | — |
| `Flat BP A2C` (Monte Carlo, `v1` baseline) | `65,536` | `72.30 ± 3.05` | `6.97%` | `71.95 ± 3.15` | `49.70 ± 2.90` |
| Nulls (`Blind / ShufApical / ShufRew / Random / Untr`) | — | `25.70 / 24.85 / 23.25 / 22.15 / 20.10` | `3.88–7.06%` | — | — |

**Baseline Asymmetry Disclosure:** `UnifiedDMCNv2ActorCritic` used `n_branches = 2` (`131,584` L1 weights, `2x` `TorchA2CBaseline`'s `65,536`) plus causal RMS, transient EMA, and per-step TD($\lambda$) (`critic_eta_mult = 2.0`), whereas `TorchA2CBaseline` used single-rate Monte Carlo A2C. A parameter-matched (`d_hid = 256`) TD($\lambda$) Backprop baseline remains to be run. Also, Erdős–Rényi sparse SET (`10%–25%`) failed on `val seeds [997..999]` (`25.3%–45.7%` vs. dense `69.3%`), so M2 v3 ran dense.

---

### 7.4 `v2` Phase 3 — Single-Config Multi-Domain Gauntlet (`dmcn_v2_phase3_gauntlet`)

* **Claim:** **One single frozen `UnifiedDMCNv2Config`** (`g2_spines3_ridge1_eta002`: `n_branches=2`, `n_spine_scales=3`, `tau=[2,24]`, `gamma_mul=0.4`, `dcaap_mix=0.2`, `lateral_strength=0.05`, `owm_blocks=4`, `owm_ridge=1.0`, `mesu_floor=0.02`, `eta=0.002`, `eta_scale_gate=0.08`, `lambda_kp=0.001`, `weight_init_scale=1.0`, zero per-domain subclasses, zero 2D masks, zero `.backward()`) simultaneously passes 6 pre-registered domain falsifiers across 20 held-out seeds `[2000..2019]`.
* **Outcome (`721.1s`, **`4/6` Falsifiers PASSED**; `all_passed = False`):** Passed `F1` (`D1`), `F2` (`D2`), `F3` (`D3a/b/c`), and `F5` (`D5`); failed `F4` (`D4` composition `80.42% < 85%`) and `F6` (`D6` `ShuffleApical` null `81.09% > 60%`).

![Phase 3 Single-Config 6-Domain Gauntlet Results](figures_v2/fig_v2_3_phase3_gauntlet.png)

**Figure 4.** *Phase 3 Single-Config Gauntlet (`n = 20` seeds, identical hyperparameters across all 6 domains). `DMCNv2` passes `D1`, `D2`, `D3b/c`, and `D5` cleanly above nulls and competitive baselines, while honestly revealing misses on `D3a` vs. `Persistence` (`0.0112` vs `0.0097`), `D4` composition (`80.42%` vs BP `97.42%`), and `D6` `ShuffleApical` random-feature ceiling (`81.09%` vs intact `94.61%`).*

**Table 4: Phase 3 Single-Config Multi-Domain Gauntlet (`n = 20`, Seeds `[2000..2019]`, `dmcn_v2_phase3_gauntlet`).**

| Domain (Dims) | `DMCNv2` Single Config | Matched Baselines (Same Script) | Null Controls | Falsifier |
|---|---|---|---|---|
| **D1: `50x`-Shock Delayed `Split-MNIST`** (`[112, 1024, 10]`, 1 pass, 0 replay) | **`85.85% ± 0.07%`** (`min 85.53%`) | `Pooled ACIL+RMS`: `65.46% ± 0.17%`; `Static ACIL+RMS`: `19.83%` | Untr `10.49%`, Blind `10.14%`, Shuf `9.99%` | **`F1: PASS`** |
| **D2: 10-Task RGB `Split-CIFAR-100`** (`[1280, 2048, 100]`, `MobileNetV2`) | **`66.18% ± 0.07%`** (`min 65.80%`) | `Linear-RLS`: `64.99%`; `BP MLP Adam`: `1.17% ± 0.20%` | Untr `1.02%`, Blind `1.00%`, Shuf `1.01%` | **`F2: PASS`** |
| **D3a: Chaotic Lorenz** (`[3, 64, 3]`, NMSE $\downarrow$) | `0.0112 ± 0.0024` | **`Persistence`: `0.0097 ± 0.0013`** *(beats DMCNv2)* | Shuf `0.3766 ± 0.0296` | **`F3: PASS`** |
| **D3b: `100x` Gain-Shock Reg.** (`[6, 64, 2]`, NMSE $\downarrow$) | **`0.0732 ± 0.0065`** | `BP MLP Adam`: `0.2018 ± 0.0099` (`2.76x` worse) | Shuf `1.0426 ± 0.0339` | *(F3)* |
| **D3c: 4-Step Delayed Cue** (`[4, 32, 1]`, acc $\uparrow$) | **`100.00% ± 0.00%`** | — | Blind `50.00%`, Shuf `47.63%` | *(F3)* |
| **D4: Zero-Shot `Rule × Operand`** (`[8, 128, 4]`, unseen pairs) | **`80.42% ± 4.72%`** (`SD 10.77%`) | **`BP MLP Adam`: `97.42% ± 2.15%`**; `Linear`: `18.00%` | Untr `11.25%`, Blind `10.42%`, Shuf `6.63%` | **`F4: FAIL`** (`< 85%`) |
| **D5: Raw `16×16` Pixel Pong RL** (`[256, 64, 3]`, 0 2D mask) | **Std: `87.00% ± 4.04%`**<br>**Perm: `85.50% ± 3.42%`** | `Flat BP A2C` (`d_hid=128`, `65.5k` L1): `72.30% ± 3.05%` | Untr `23.90%`, Blind `28.65%`, ShufRew `22.75%`, Rand `22.15%` | **`F5: PASS`** |
| **D6: Depth-3 `24D Noisy XOR`** (`[24, 64, 32, 1]`, 0 `.backward()`) | **`94.61% ± 0.62%`** (`min 90.25%`) | `BP Depth-3 Adam`: `95.95% ± 0.62%`; `Linear`: `49.49%` | Untr `49.64%`, Blind `50.91%`, Shuf `50.07%`, **`ShufAp`: `81.09%`** | **`F6: FAIL`** (`ShufAp > 60%`) |

*(Note: in D5, `n_spine_scales=3` + `n_branches=2` gave `262,400` L1 weights—`4x` Flat BP A2C's `65,536`—alongside online TD($\lambda$); in D1/D2, Layer 1 was frozen with `GramCholesky` readout.)*

---

## 8. Honest Negative Results, Refutations & Open Limitations

Every refuted hypothesis, protocol failure, and remaining engineering gap observed across `v1` and `v2` is consolidated in Table 5:

**Table 5: Consolidated Negative Results, Refutations, and Open Scientific Gaps.**

| Finding / Failure | Observed 20-Seed Result | Root Cause & Scientific Takeaway |
|---|---|---|
| **Unsupervised Motion-Oja Pixel L1 (`v1`)** | **REFUTED:** `39.05%` vs `45.30%` frozen L1 | Competitive unsupervised learning without top-down burst gating latched onto bright paddles and ignored the dim ball. |
| **Random Sparse SET vs. Dense (`M1` & `M2`)** | Val `25.3%–45.7%` (Pong) / `54.2%` (FMNIST) vs `69.3%` / `80.5%` dense | On sparse `2×2`-ball screens, random sparse fan-in rarely links ball + paddle; post-projection masking also breaks $(gP)x_{\text{old}}=0$. |
| **`M1` v1 Label-Shuffle Bug & `M2` v1/v2 Failures** | `M1` v1 `null_shuffled=39.85%`; `M2` v2 `64.70%` (`SD 12.72%`) | Fixed in `M1 v2` (`9.75%` null) and `M2 v3` (`81.40%`, `SD 7.80%`); original failure artifacts preserved intact. |
| **Plastic L1 Parity vs. Superiority (`M1 v2`)** | `80.54%` plastic vs `80.84%` frozen vs `81.10%` `Linear-RLS` | Full-rank OWM prevents forgetting (`+60.60 pp` vs `-OWM`), yet 1-pass plastic L1 still does not beat frozen random features on `Split-FMNIST`. |
| **Phase-3 Composition (`D4`) & Lorenz (`D3a`)** | `D4`: `80.42%` vs BP `97.42%`; `D3a`: `0.0112` vs Persist `0.0097` | General cell without `v1`'s `16`-branch sparse Oja drops `-17 pp` on `Rule×Op`; shared `ridge=1.0` + RMS trades Lorenz precision for `100x` shock survival. |
| **Phase-3 Depth-3 `ShuffleApical` Ceiling (`D6`)** | `ShuffleApical = 81.09%` vs intact `94.61%` | Exact `GramCholesky` readout already extracts `81.1%` from a 2-layer multiplicative basis; local apical credit adds `+13.53 pp` on top. |
| **Baseline & Hardware Gaps** | `2x–4x` L1 weights in `M2 v3`/`D5` vs MC-A2C; $O(d_\psi^2)$ Gram RAM | Still needs a parameter-matched TD($\lambda$) Backprop A2C baseline, a continual regime where plastic OWM beats frozen RLS, and bit-packed sparse kernels. |

---

## 9. Conclusion & Reproducibility Guide

`DMCNv2` and `PDNCv2` demonstrate that four previously separate specialized modules (`CausalRMS` + gating, complex ZOH oscillatory spines, paired `dCaAP` + multiplicative dendrites, and `.backward()`-free `Block-OWM`/Kolen–Pollack/TD($\lambda$) learning) can be unified inside **one single autograd-free cellular circuit**—eliminating `v1`'s continual hidden-layer collapse (`80.54%` vs `67.12%`), eliminating hardcoded 2D coordinate patch masks in raw pixel RL (`81.40%–87.00%` standard and `82.05%–85.50%` permuted), and running **one frozen configuration** across 6 incompatible domains under pre-registered 20-seed falsification tests. At the same time, our failures in `D3a`, `D4`, `D6` (`ShuffleApical`), sparse SET vs. dense, and plastic-vs-frozen parity define the exact scientific boundary for future work.

### Quick Verification Commands
```bash
# 1. Run all v2 (14) + v1 (20) unit tests (CPU & CUDA)
python -m pytest rpn/tests/test_dmcn_v2.py rpn/tests/test_dmcn.py -v

# 2. Run full mechanical integrity gates (lint, results metadata, claims, lock, integrity tests)
python .integrity/run_gates.py

# 3. Regenerate all figures directly from immutable results JSONs
python rpn/benchmarks/generate_v2_paper_figures.py
```

---

## 10. Appendix: Frozen Hyperparameters, Code Map & References

### A.1 Core Package Map (`rpn/dmcn_v2/`)
* [`config.py`](../rpn/dmcn_v2/config.py): `UnifiedDMCNv2Config` and `DMCNv2Ablation` (14 causal ablation switches).
* [`neuron.py`](../rpn/dmcn_v2/neuron.py): `UnifiedDendriticLayer` (1D step, 2D batch, and 3D sequence parity; conditioning, ZOH spines, paired `dCaAP`+multiplicative dendrites, lateral competition, Weight Mirroring, Kolen–Pollack, Burst-Gated Oja, null-space decay, TD($\lambda$) eligibility).
* [`plasticity.py`](../rpn/dmcn_v2/plasticity.py): `BlockOWMProjector` (exact block Woodbury + MESU floor) and `CheckpointedGramHead` (Gram–Cholesky ridge readout).
* [`topology.py`](../rpn/dmcn_v2/topology.py): `SparseTopologyManager` (Erdős–Rényi sparse masks + Correlation-Guided SET).
* [`network.py`](../rpn/dmcn_v2/network.py): `UnifiedDMCNv2Network` (2-pass prospective settling) and `UnifiedDMCNv2ActorCritic` ($O(1)$ RL with scale-only TD RMS and clean linear heads).

### A.2 Frozen Configurations Across `v2` Experiments
* **M1 v2 (`c4_dense_1blk_owm`):** `n_branches=2`, `n_spine_scales=0`, `gamma_mul=0.5`, `dcaap_mix=0.25`, `lateral_strength=0.1`, `connectivity_density=1.0`, `owm_blocks=1`, `owm_ridge=20.0`, `mesu_floor=0.0`, `eta=eta_fb=0.002`, `eta_oja=0.001`, `lambda_kp=0.002`, `weight_init_scale=1.6`, `readout_solve_every=8`, `readout_ridge=20.0`.
* **M2 v3 (`v3_c4_clean_eta0015_fast_v`):** `d_hid=128`, `n_branches=2`, `n_spine_scales=0`, `gamma_mul=0.3`, `dcaap_mix=0.15`, `lateral_strength=0.05`, `connectivity_density=1.0`, `eta=eta_fb=0.0015`, `critic_eta_mult=2.0`, `critic_apical_weight=0.5`, `lambda_kp=0.001`, `beta_rms=0.99`, `gamma_elig=0.95`, `lambda_elig=0.995`, `weight_init_scale=0.8`, `beta_entropy=0.015`, `clean_readout_heads=True` (`0.12x` Actor / `0.03x` Critic init).
* **Phase 3 Gauntlet (`g2_spines3_ridge1_eta002`):** `n_branches=2`, `n_spine_scales=3`, `tau_min=2.0`, `tau_max=24.0`, `gamma_mul=0.4`, `dcaap_mix=0.2`, `lateral_strength=0.05`, `connectivity_density=1.0`, `owm_blocks=4`, `owm_ridge=1.0`, `mesu_floor=0.02`, `use_gram_cholesky_readout=True`, `eta=eta_fb=0.002`, `eta_wm=0.08`, `eta_oja=0.0`, `eta_scale_gate=0.08`, `lambda_kp=0.001`, `weight_init_scale=1.0`.

### A.3 Retrieved References
1. Akrout, M., Wilson, C., Humphreys, P., Lillicrap, T., & Tweed, D. B. (2019). Deep learning without weight transport (*Weight Mirrors*). *NeurIPS*, 32.
2. Benna, M. K., & Fusi, S. (2016). Computational principles of synaptic memory consolidation. *Nature Neuroscience*, 19(12), 1697–1706.
3. Carandini, M., & Heeger, D. J. Normalization as a canonical neural computation. *(Retrieved via `docs/v2/ARCHITECTURE_V2_PLAN.md`.)*
4. Gerstner, W., Lehmann, M., Liakoni, V., Corneil, D., & Brea, J. (2018). Eligibility traces and plasticity on behavioral time scales: experimental support of neohebbian three-factor learning rules. *(Retrieved via `docs/RESEARCH_EMERGENT_LOCAL_LEARNING.md`.)*
5. Gidon, A., Zolnik, T. A., Fidzinski, P., et al. (2020). Dendritic action potentials and computation in human layer 2/3 cortical neurons. *Science*, 367(6473), 83–87.
6. Kolen, J. F., & Pollack, J. B. (1994). Backpropagation without weight transport. *IEEE ICNN*, 3, 1375–1380.
7. Larkum, M. (2013). A cellular mechanism for cortical associations: an organizing principle for the cerebral cortex. *Trends in Neurosciences*, 36(3), 141–151.
8. Lillicrap, T. P., Cownden, D., Tweed, D. B., & Akerman, C. J. (2016). Random synaptic feedback weights support error backpropagation for deep learning. *Nature Communications*, 7, 13276.
9. McDonnell, M. D., Gong, D., Parvaneh, A., Abbasnejad, E., & van den Hengel, A. (2023). RanPAC: Random projections and pre-trained models for continual learning. *NeurIPS*, 36.
10. Orvieto, A., et al. Resurrecting recurrent neural networks for long sequences (Linear Recurrent Units / LRU). *(Retrieved via `docs/v2/ARCHITECTURE_V2_PLAN.md`.)*
11. Poirazi, P., Brannon, T., & Mel, B. W. (2003). Pyramidal neuron as two-layer neural network. *Neuron*, 37(6), 989–999.
12. Sacramento, J., Ponte Costa, R., Bengio, Y., & Senn, W. (2018). Dendritic cortical microcircuits approximate the backpropagation algorithm. *(Retrieved via `docs/RESEARCH_EMERGENT_LOCAL_LEARNING.md`.)*
13. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. *CVPR*, 4510–4520.
14. Song, Y., Millidge, B., Salvatori, T., Lukasiewicz, T., Xu, Z., & Bogacz, R. (2024). Inferring neural activity before plasticity as a foundation for learning beyond backpropagation. *Nature Neuroscience*, 27, 348–358.
15. Turrigiano, G. G. (1998). Activity-dependent scaling of quantal amplitude in neocortical neurons. *(Retrieved via `docs/RESEARCH_EMERGENT_LOCAL_LEARNING.md`.)*
16. Voelker, A. R., & Eliasmith, C. (2018). Improving spiking dynamical networks: A Legendre memory unit. *NeurIPS*, 31.
17. Zeng, G., Chen, Y., Cui, B., & Yu, S. (2019). Continual learning of context-dependent processing in neural networks (*OWM*). *(Retrieved via `docs/v2/ARCHITECTURE_V2_PLAN.md`.)*
18. Zhuang, H., Weng, Z., Wei, H., Xie, R., Toh, K.-A., & Lin, Z. (2022). ACIL: Analytic class-incremental learning with absolute memorization and privacy protection. *NeurIPS*, 35.
