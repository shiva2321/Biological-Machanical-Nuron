# BioBoids: Strictly Local, Backpropagation-Free Learning with Decoupled Variance Normalization, Mushroom-Spine Consolidation, and Efference-Copy Resets

**Author:** Shivam Prajapati  
**Affiliation:** Independent Researcher, Surat, Gujarat, India (B.Sc. in Computer Science, University of Prince Edward Island, Canada)  
**Preprint Series:** ResearchGate Preprint — Companion Paper II (Learning & Training Algorithm Track; Companion Paper I covers the `DMCNv2` Dendritic Neuron Architecture)  
**Code & Data Availability:** All source code, pre-registrations, unit tests, and 20-seed result logs are publicly available on GitHub at [https://github.com/shiva2321/Biological-Machanical-Nuron](https://github.com/shiva2321/Biological-Machanical-Nuron).

---

## Abstract

Most modern neural networks learn through global backpropagation, which requires exact error vectors to travel backward across symmetric weight transposes. That works well on static datasets and GPUs, yet biological brains have no reverse weight-transport wires, and standard gradient pipelines struggle when sensory physics flip online or when tasks arrive sequentially without replay buffers.

This paper develops and tests **BioBoids** (`BioBoidsFinalLearner`), a strictly local, backpropagation-free learning algorithm (`requires_grad=False`, zero `.backward()`, zero weight transport, zero replay buffers, zero task-boundary labels) tested on both standard point neurons (`RegularPointSubstrate`) and stateful dendritic neurons (`DMCNv2DendriticSubstrate`). Every claim was evaluated across nine pre-registered experiments (`v1` through `v8b`) using disjoint validation seeds (`[100, 101, 102]`) and 20 held-out test seeds (`[2000..2019]`), alongside mandatory null controls and unit-tested baselines.

Four main findings emerge from these runs, including two negative results that exposed underlying rules of local learning:

1. **Pure 3-rule unsupervised flocking (`Boids-3`) cannot solve task-directed problems.** On 8D Distractor XOR, `Boids-3` stays at chance (`50.17% ± 1.22%`), and on 10-class Digits it scores below untrained random features (`84.61% ± 0.89%` vs. `86.94% ± 0.88%`). A fourth causal signal (either a single scalar reward broadcast or local prediction error) is necessary.
2. **The Variance-Division Dichotomy.** Under antithetic local perturbation with a single scalar Dopamine broadcast ($M_{\text{DA}} \in \mathbb{R}$), per-synapse variance division ($1/\sqrt{\hat{v}_{ij}}$, `step_mode="adam"`) excels when a low-amplitude signal is buried in dense 6× variance distractors (`99.65% ± 0.31%` vs. `81.80% ± 7.22%` raw on 8D XOR). On high-dimensional sparse images, however, that same division amplifies dead border noise and drops full official `60,000`-train / `10,000`-test `28×28` Fashion-MNIST (`404k` parameters) to `71.10% ± 0.56%`. Removing per-synapse division (`step_mode="raw"`) inside the same trainer recovers `+12.05 pp`, reaching **`83.15% ± 0.11%`** on `DMCNv2` and **`83.39% ± 0.11%`** on regular point neurons (beating untrained readouts at `77.71%` and linear delta at `81.16%`, while trailing exact-gradient Backprop MLP at `88.81% ± 0.11%`). On Depth-4 Digits, `DMCNv2 (raw)` reaches **`95.35% ± 0.50%`** versus Depth-4 Backprop at `96.79% ± 0.30%`.
3. **Efference-Copy Phasic Noradrenaline Reset.** Separating bounded tonic surprise (`lr_mult <= 1.25`, which fixes `v2`'s 4× overshoot on 5× gain shocks: `0.0298 ± 0.0062` immediate NMSE vs. `0.0520` for Online AR(8) RLS) from a dual-gated phasic reset reflex (`EfferenceNEResetController`) produces **`20/20`** 1D polarity-flip recoveries (`steady MAE 0.146 ± 0.026`) and **`19/20`** 2D 180° motor-inversion recoveries (`steady err 0.318 ± 0.273`, `imm 0.600`) on `DMCNv2`, versus `4/20` (1D) and `0/20` (2D) without the reflex. Equipping a fairly LR-tuned `Online Backprop 2D` controller with the exact same `EfferenceNEResetController` cuts its steady error by 58% (`0.784 -> 0.330`, `15/20 -> 18/20`), showing the reflex is a general control mechanism, while backprop-free `BioBoidsFinal + DMCNv2` still recovers roughly 1.7× faster immediately after inversion (`0.600` vs. `1.036`).
4. **Scale-Matched Local $\text{SNR}^2$ Mushroom-Spine Consolidation.** Tracking each synapse's local signal-to-noise ratio ($\text{SNR}^2 = (\hat{m}_{ij}/\sqrt{\hat{v}_{ij}})^2$) enables boundary-free, replay-free continual learning on 96-neuron 3-task Rotated Digits (`0° -> 90° -> 180°`). An initial unscaled test (`v8`) revealed that consolidation spring constants are not step-scale invariant, freezing `step_mode="raw"` at `39.62% ± 1.09%`. Matching stiffness and anchor pull to the raw step scale (`v8b`) lifted accuracy by `+28.26 pp` to **`67.88% ± 0.64%`**, beating unconsolidated local learning (`62.82% ± 0.84%`), naive Backprop Adam (`56.48% ± 0.42%`), and fairly tuned boundary-free Backprop Synaptic Intelligence (`66.11% ± 0.71%`), while trailing task-boundary-oracle exact-Fisher Backprop EWC (`76.69% ± 0.58%`).

**Keywords:** backpropagation-free learning, local plasticity, three-factor learning rules, antithetic perturbation, continual learning, predictive coding, noradrenaline reset, efference copy, dendritic neurons.

---

## A Plain-English Overview (Before the Math)

If you are reading this without a deep learning background, here is the core idea behind this project.

In 1987, Craig Reynolds showed that realistic bird flocks ("Boids") do not need a leader bird giving orders. Each bird follows three simple local rules: stay close to nearby birds, do not bump into them, and match their heading. Complex group behavior emerges on its own.

I started this project asking whether a neural network can learn in the same decentralized way. Instead of backpropagation—where a central referee calculates exact math corrections and sends them backward through reverse wires to every synapse—can each neuron follow a small set of local rules and still learn to classify clothing images, recover when a robot's controls suddenly flip backward, track sudden 5× signal shocks, and remember old tasks without replaying past data?

Across nine rounds of experiments (including plenty of dead ends that broke along the way), I found four practical answers:

1. **Three unsupervised flocking rules are not enough.** Without any feedback about whether the network did well or poorly, neurons just latch onto whatever input is loudest, even if it is pure noise. You need a fourth rule: either a single global "warmer / colder" chemical signal (like Dopamine) or local next-step prediction error.
2. **The "Loud Heckler vs. Quiet Wallpaper" trade-off.** Popular AI optimizers like Adam divide each weight's update by how noisy that weight has been ($1/\sqrt{v_{ij}}$). That works like automatic microphone leveling. When a tiny useful signal is buried next to loud distractors, auto-leveling saves the day (`99.65%` vs. `81.80%`). On real `28×28` clothing images (`60,000` Fashion-MNIST images), though, half the pixels are empty black border. Auto-leveling cranks those empty border pixels up to full volume, crashing accuracy from `83.15%` down to `71.10%`. Turning off per-synapse division lets the exact same backprop-free algorithm hit `83.15%–83.39%` on full Fashion-MNIST.
3. **The "Backwards Bicycle" reflex.** Imagine riding a bicycle whose handlebars suddenly steer in reverse. Trying harder with your old muscle memory drives you straight into the ditch (`0/20` recoveries). I built a small causal alarm (`EfferenceNEResetController`) that compares what the agent expected its body to do against what actually happened. If reality goes backward twice in a row, it softens stale beliefs and triggers a 22-step "let go and wobble" re-exploration burst. That reflex rescued both my backprop-free learner (`20/20` in 1D, `19/20` in 2D) and a fairly tuned Online Backprop controller (`15/20 -> 18/20`, cutting 2D error by 58%).
4. **Hardening memories like clay into ceramic.** To avoid forgetting old tasks without saving old data, each synapse tracks how consistently it gets pushed in the same direction. Consistent synapses gradually stiffen into elastic anchors ("mushroom spines"), while noisy or unused synapses stay soft for future tasks. Once I matched the spring stiffness to the raw step size, the backprop-free learner reached `67.88%` across three sequential tasks—ahead of both naive Backprop Adam (`56.48%`) and boundary-free Backprop Synaptic Intelligence (`66.11%`).

---

## Companion Paper Scope: Separating the Learning Rule from the Neuron

A common problem in biologically inspired machine learning is mixing up what the *neuron* computes with how the *learning rule* updates weights. To keep this clear, my work is split into two companion preprints sharing the same repository:

- **Companion Paper I (DMCN & PDNC Neuron Architecture):** Develops the stateful dendritic neuron architecture (`DMCNv2`) and its `PDNCv2` credit-assignment framework (available in the same [GitHub repository](https://github.com/shiva2321/Biological-Machanical-Nuron)).
- **This Paper (Paper II):** Focuses strictly on the **BioBoids learning/training algorithm**, treating the neuron layer as a pluggable 4-method black-box substrate so identical experiments run on both standard point neurons and `DMCNv2` dendritic neurons:

| Substrate Method | What It Does in Plain Terms | `RegularPointSubstrate` | `DMCNv2DendriticSubstrate` |
|---|---|---|---|
| `extract_psi(x, dt)` | Builds local presynaptic features $\psi$ | Appends bias: $\psi = [x, 1]$ | Multi-scale causal oscillatory spines + branch features from `UnifiedDendriticLayer` |
| `forward_from_psi(psi, noise_u)` | Computes output $h$ with optional local noise $\xi$ | $h = \tanh(\psi W^\top + \xi)$ | Active dendritic branch nonlinearity (`tanh` + `dCaAP`) + paired multiplication with row noise $\xi$ |
| `local_soma_to_row_drive(dh)` | Maps soma drive $\Delta h$ to dendritic rows | Identity ($\Delta h$) | Repeats soma drive across each neuron's local dendritic branches |
| `regulate_weights(cap)` | Bounds each neuron's incoming weight budget | Caps rows where $\|W_i\|_2 > W_{\max}$ | Same per-row Euclidean norm cap |

---

## 1. Motivation and Background

### 1.1 Why Look Beyond Backpropagation?

Backpropagation calculates exact gradients by passing error vectors backward through the transpose ($W^\top$) of every forward weight matrix. For static offline training on GPUs, it remains the gold standard, and I do not claim that a single-scalar local rule replaces it for training large foundation models. Still, three structural limits show up whenever learning has to happen locally or online:

1. **Weight transport:** Biological synapses are one-way chemical junctions; a downstream neuron cannot read the exact synaptic weight matrix of an upstream layer to compute $W^\top \delta$.
2. **Global locking:** Every layer must hold its activations in memory and wait for both the full forward sweep and the full backward sweep before updating.
3. **Online rigidity and forgetting:** Standard gradient descent overwrites old representations when tasks change without replay, and single-sample online updates can easily lock into bad feedback loops when motor dynamics invert.

### 1.2 Biological and Cognitive Ideas Used as Design Inspiration

Biology is treated here as design inspiration rather than proof of correctness; every mechanism below is tested by ablation and null controls. Five lines of prior research guided the design:

- **Adaptability over static memorization (Chollet, 2019):** Intelligence shows up in how efficiently an agent adapts to new rules, not just accuracy on a fixed split.
- **Grounded sensorimotor loops (Harnad, 1990; O'Regan & Noë):** Passive pattern clustering organizes statistics, whereas grounded control requires predicting how self-generated actions change future sensory states.
- **Infant babbling and disequilibrium (Thelen & Smith; Gopnik; Oudeyer; Piaget):** Infants do not receive target gradient vectors. They inject exploratory motor babbling, detect prediction violations (disequilibrium), and reorganize internal models (accommodation) when expectations break.
- **Local neural plasticity:** Competitive Hebbian learning with lateral decorrelation (Krotov & Hopfield, 2019; SoftHebb, Journé et al., 2023), homeostatic scaling (Turrigiano, 1998; Bienenstock, Cooper & Munro, 1982; Beggs & Plenz, 2003), local predictive coding (Rao & Ballard, 1999; Song et al., 2024; Friston, 2010), active dendrites (Larkum, 2013; Gidon et al., 2020; Sacramento et al., 2018), and three-factor eligibility rules gated by global scalar neuromodulators like Dopamine (Schultz et al., 1997; Gerstner et al., 2018).
- **Recurrent feedback and global broadcast:** Even the COGITATE adversarial collaboration (*Nature*, 2025), which falsified key predictions of both GNWT and IIT, underscored that flexible cognition depends on recurrent local feedback and low-bandwidth global signaling rather than one-way feedforward sweeps.

### 1.3 Why Pure 3-Rule Flocking (`Boids-3`) Hits a Hard Wall

Before adding any reward or predictive terms, I tested whether Reynolds' three Boids rules alone—Cohesion (Soft-WTA Hebbian attraction), Separation (lateral anti-Hebbian repulsion), and Alignment (homeostatic threshold and weight norm scaling)—could learn real tasks.

Think of trying to learn chess in a room where a bright strobe light flashes randomly in the corner. Pure unsupervised rules only notice what has the highest variance. They build a great detector for the strobe light and ignore the quiet chess pieces.

In `v1` (20 held-out seeds), I compared four strictly local rule families: `Boids-3` (pure unsupervised), `PredBoids-4` (local predictive settling), `ContrastBoids-4` (Wake-Sleep / Forward-Forward goodness contrast; Hinton, 2022), and `NeuroBoids-4` (antithetic babbling + scalar Dopamine). As shown in **Figure 5 (Left)**, `Boids-3` collapsed to **`50.17% ± 1.22%`** on 8D Distractor XOR (pure chance, matching `ctrl_blind` at `50.45%`) and scored *below* untrained random features on 10-class Digits (`84.61% ± 0.89%` vs. `86.94% ± 0.88%` on `DMCNv2`; `86.93%` vs. `89.17%` on `Regular`). Adding a single scalar Dopamine broadcast (`NeuroBoids-4`) immediately lifted XOR to `87.40%` and Digits to `95.83%`, while `PredBoids-4` handled online sensorimotor prediction. Pure 3-rule self-organization builds statistical clusters, not task-directed credit assignment.

---

## 2. The Unified `BioBoidsFinal` Learning Algorithm

Over eight iterations (`v1` to `v8b`), every validated mechanism was distilled into one unified class, `BioBoidsFinalLearner`, paired with a reusable surprise controller, `EfferenceNEResetController`.

### 2.1 High-Level Flow

```mermaid
flowchart TD
    IN["Input x (Sensory Frame / State-Action Pair)"] --> MODE{"Operating Mode?"}

    MODE -- "Mode A: Perception / Classification / Continual Learning" --> BAB["Rule 1: Antithetic Local Babbling\nInject +xi and -xi at every neuron\n(sigma scaled by NE uncertainty)"]
    BAB --> FWD["Forward Pass Only (torch.no_grad)\nCompute h+ and h- via Pluggable Substrate"]
    FWD --> DA["Single-Scalar Dopamine Broadcast\nM_DA = R(h+) - R(h-)  (1 scalar / sample)"]
    DA --> RAWG["Strictly Local Synaptic Trace\ng_ij = (M_DA * xi_i) * psi_mid_j / (2 * sigma^2)"]
    RAWG --> STATS["Rule 2: Local Synaptic EMA Stats\nm_ij (mean direction), v_ij (variance)\nDecoupled Step Mode: 'raw' vs 'adam'"]
    STATS --> CONS["Rule 3: Selective SNR^2 Mushroom Spines\nOmega_ij += r_c * c_ij^2 * I(m*g > 0)\nW += lr * (step/(1+k*Omega) - pull*(W-W_anc))"]
    CONS --> HOM["Rule 5: Per-Neuron Norm Homeostasis\nClamp ||W_i||_2 <= W_max"]

    MODE -- "Mode B: Embodied Control / Non-Stationary Stream" --> PRED["Local Prediction BEFORE Update\ny_hat = h_0 @ G_0"]
    PRED --> EFF["Rule 4a: Efference-Copy Surprise\nS_t = RMS(y - y_hat) / (RMS(y) + 0.30)"]
    EFF --> NE{"EfferenceNEResetController\nratio > 2.2 AND S_t > 0.35\nfor 2 consecutive steps?"}
    NE -- "Yes (Regime Flip)" --> RST["Phasic NE Reset Reflex\nDecay stale G_0 *= 0.55\nTrigger 22-24 step Motor Re-Babble"]
    NE -- "No (Normal / Passive)" --> CAP["Bounded Tonic NE Gain\nlr_mult <= 1.25 (Prevents 5x Overshoot)"]
    RST --> SET["Rule 4b: Local Predictive Settling\nRelax h* for 3 local steps\nUpdate G_l & W_l locally"]
    CAP --> SET
    SET --> HOM
```

---

### 2.2 Rule 1: Antithetic Local Babbling and Single-Scalar Dopamine Broadcast ($M_{\text{DA}}$)

Imagine coaching a blindfolded archer without being allowed to say "aim two inches left and one inch up" (that would be a backprop error vector). You can only clap louder or softer—one single number. To learn under that constraint, every neuron runs a tiny paired micro-experiment:

1. Every neuron nudges its activity slightly in a random local direction ($+\xi_i$) and the network receives a single global score $R^+$.
2. Every neuron nudges by the exact opposite amount ($-\xi_i$) and receives $R^-$.
3. One scalar number, $M_{\text{DA}} = R^+ - R^-$, is broadcast identically to every neuron.
4. Each synapse checks only its own local notes: when I nudged $+\xi_i$ while input $\psi_j$ was active, did the organism score higher or lower?

Using paired $+\xi$ and $-\xi$ nudges cancels out baseline sample difficulty: an easy image would otherwise reward a bad random twitch simply because its raw score is high.

**Exact Formulation.** Let layer $l \in \{0, \dots, L-1\}$ have weight matrix $W^{(l)} \in \mathbb{R}^{R_l \times D_l}$ (where $R_l = d_{\text{out}} \cdot n_{\text{branches}}$). Tracking an EMA of batch reward $\bar{R}_t = 0.92\,\bar{R}_{t-1} + 0.08\,\bar{r}_t$, tonic exploration scale is:
$$s_{\text{NE}} = 0.45 + 0.45 \sqrt{\text{clip}(-\bar{R}_t,\, 0,\, 2.5)}, \qquad \sigma_t = \sigma_{\text{bab}} \cdot s_{\text{NE}}$$
Draw $\xi^{(l)} \sim \mathcal{N}(0, \sigma_t^2 I)$ of shape $(B, R_l)$ and run two `@torch.no_grad()` forward passes:
$$h^{(l)+} = f_l(\psi^{(l)+}, +\xi^{(l)}), \qquad h^{(l)-} = f_l(\psi^{(l)-}, -\xi^{(l)})$$
For classification with target $y_b$, each sample receives one scalar log-likelihood $R_b^\pm = \log \text{softmax}(h_b^{(L)\pm})_{y_b}$, giving $M_{\text{DA}, b} = R_b^+ - R_b^- \in \mathbb{R}$. Using midpoint presynaptic activity $\bar{\psi}^{(l)} = \frac{1}{2}(\psi^{(l)+} + \psi^{(l)-})$, each synapse computes its local eligibility correlation:
$$g^{(l)} = \frac{1}{2 \sigma_t^2 B} \left( M_{\text{DA}} \odot \xi^{(l)} \right)^\top \bar{\psi}^{(l)}$$

**Worked Example.** Take $\sigma_t = 0.20$ ($2\sigma_t^2 = 0.08$), $\bar{\psi}_j = 1.0$, and $\xi_i = +0.20$. Suppose $R^+ = -0.60$ and $R^- = -0.90$, so $M_{\text{DA}} = +0.30$ (the $+\xi$ nudge helped). Then:
$$g_{ij} = \frac{0.30 \times 0.20 \times 1.0}{0.08} = +0.75$$
This equals the central finite difference $\frac{R(u+\xi) - R(u-\xi)}{2\xi} = \frac{0.30}{0.40} = +0.75$, computed strictly locally without any backward graph.

---

### 2.3 Rule 2: Decoupled Step Mode vs. Local Synaptic Statistics (The Variance-Division Dichotomy)

Every synapse maintains two local running averages: $m_{ij}$ (average push direction) and $v_{ij}$ (average squared push size). In standard Adam, every weight divides its direction by its typical loudness ($m_{ij} / \sqrt{v_{ij}}$), acting like automatic volume leveling on a microphone.

My experiments exposed a sharp split in how this behaves under single-scalar local learning:
- **Dense multi-scale distractors (Task A, 8D XOR):** Two signal channels whisper while six Gaussian distractors shout at 6× variance. Dividing by $\sqrt{\hat{v}_{ij}}$ (`step_mode="adam"`) turns down the distractors and turns up the signal (`99.65%` vs. `81.80%` raw).
- **High-dimensional sparse images (Task F, `28×28` Fashion-MNIST):** Half the 784 pixels around the border are near-zero background. Single-scalar babbling still leaks tiny accidental fluctuations (say `0.001`) into those border synapses. Dividing by $\sqrt{\hat{v}_{ij}}$ cranks those dead border pixels up roughly 1,000× until blank background noise competes directly with the garment edges, dropping accuracy by `-12.05 pp` (`71.10%` vs. `83.15%`).

The clean fix is to keep $(m_{ij}, v_{ij})$ running locally at every synapse (for memory consolidation in Rule 3), while decoupling whether the weight update divides by $\sqrt{\hat{v}_{ij}}$.

**Exact Formulation.** At step $t \ge 1$ with $\beta_1 = 0.85$, $\beta_2 = 0.99$, $\epsilon = 10^{-4}$:
$$\text{coh}^+_{ij} = \mathbb{I}\!\left(m_{ij}^{(t-1)} \cdot g_{ij}^{(t)} > 0\right)$$
$$m_{ij}^{(t)} = \beta_1 m_{ij}^{(t-1)} + (1 - \beta_1) g_{ij}^{(t)}, \qquad v_{ij}^{(t)} = \beta_2 v_{ij}^{(t-1)} + (1 - \beta_2) \left(g_{ij}^{(t)}\right)^2$$
$$\hat{m}_{ij} = \frac{m_{ij}^{(t)}}{1 - \beta_1^t}, \qquad \hat{v}_{ij} = \frac{v_{ij}^{(t)}}{1 - \beta_2^t}, \qquad r_{ij} = \sqrt{\hat{v}_{ij}} + \epsilon$$
The step $s^{(l)}$ then selects one of two modes:
- `step_mode = "adam"`: $s_{ij} = \text{clip}(\hat{m}_{ij} / r_{ij},\, -3.0,\, 3.0)$.
- `step_mode = "raw"`: $s^{(l)} = g^{(l)}$ if $\|g^{(l)}\|_F \le 2.0$, else $\frac{2.0}{\|g^{(l)}\|_F + 10^{-12}} g^{(l)}$ (layer-level norm cap only, preserving exact foreground-to-background ratios).

**Worked Example (Foreground vs. Dead Border Pixel).** Suppose a foreground pixel gets $g_0 = +1.0$ ($\hat{m}_0 = 1.0, \sqrt{\hat{v}_0} = 1.0$) while a dead border pixel gets tiny babbling leakage $g_1 = +0.001$ ($\hat{m}_1 = 0.001, \sqrt{\hat{v}_1} = 0.001$):

| Mode | Foreground Step $s_0$ | Dead Border Step $s_1$ | Noise-to-Signal Ratio $|s_1 / s_0|$ | Effect on 784D Vision |
|---|---:|---:|---:|---|
| `step_mode="raw"` | `1.000` | `0.001` | `0.001` (0.1%) | Border stays quiet (`83.15%` Fashion-MNIST) |
| `step_mode="adam"` | `0.9999` | `0.9091` | `0.909` (90.9%) | 909× noise amplification (`71.10%` drop) |

---

### 2.4 Rule 3: Selective Per-Synapse $\text{SNR}^2$ Mushroom-Spine Consolidation

Standard networks forget earlier tasks because every weight stays equally soft forever. Biological synapses solve this structurally: newly formed thin spines are highly plastic, whereas synapses that repeatedly carry reliable signal thicken into actin-stabilized mushroom spines that resist being overwritten.

A synapse can estimate its own reliability locally—with zero task IDs and zero replay—using its dimensionless signal-to-noise ratio:
$$c_{ij} = \text{clip}\!\left(\frac{|\hat{m}_{ij}|}{\sqrt{\hat{v}_{ij}} + \epsilon},\, 0,\, 1\right), \qquad \text{coh}_{ij} = c_{ij}^2 \cdot \text{coh}^+_{ij}$$
Consistent signal pushes (`+0.6, +0.6, +0.6`) yield $c_{ij} \approx 1 \implies \text{coh}_{ij} \approx 1$. Alternating noise (`+0.6, -0.6, +0.6`) cancels $\hat{m}_{ij} \to 0 \implies \text{coh}_{ij} \approx 0$. Silent pixels give $\text{coh}^+_{ij} = 0$.

**Exact Formulation.** Each synapse keeps a local stiffness $\Omega_{ij} \in [0, 50]$ (init `0`) and a slow anchor $W_{ij}^{\text{anc}}$ (init $W_{ij}^{(0)}$):
$$k_{ij} = \kappa \cdot \Omega_{ij}, \qquad \gamma_{ij} = \frac{1}{1 + k_{ij}}, \qquad a_{ij} = \frac{k_{ij}}{1 + k_{ij}}$$
$$p_{ij} = \lambda_{\text{anc}} \cdot a_{ij} \cdot \left(W_{ij} - W_{ij}^{\text{anc}}\right), \qquad W_{ij} \leftarrow W_{ij} + \eta \left(\gamma_{ij}\, s_{ij} - p_{ij}\right)$$
$$\Omega_{ij} \leftarrow \min\!\left(50.0,\; \Omega_{ij} + r_c \cdot \text{coh}_{ij}\right), \qquad W_{ij}^{\text{anc}} \leftarrow W_{ij}^{\text{anc}} + \frac{0.04}{1 + \Omega_{ij}} \left(W_{ij} - W_{ij}^{\text{anc}}\right)$$

**Worked Example: Why `v8` Collapsed and `v8b` Recovered (The Step-Scale Matching Law).** When I first ran `v8` on Task E using `step_mode="raw"` with consolidation constants borrowed from `adam` ($\kappa = 10.0, \lambda_{\text{anc}} = 0.06$), 3-task accuracy collapsed to `39.62%`. Plugging in numbers immediately shows why. Take a synapse with $\Omega = 1.0$, drift $W - W^{\text{anc}} = 0.20$, and a raw gradient step $s = 0.03$:
- *Unscaled (`v8`, $\kappa = 10.0, \lambda_{\text{anc}} = 0.06$):* Forward push $\gamma s = \frac{1}{11}(0.03) = 0.0027$, while backward spring pull $p = 0.06 \cdot \frac{10}{11} \cdot 0.20 = 0.0109$—four times stronger than the learning signal. The weights cemented solid during Task 0.
- *Scale-matched (`v8b`, $\kappa = 0.5, \lambda_{\text{anc}} = 0.001$):* Forward push $\gamma s = \frac{1}{1.5}(0.03) = 0.0200$, while spring pull $p = 0.001 \cdot \frac{0.5}{1.5} \cdot 0.20 = 0.000067$. Task 0 stays protected while unused capacity remains free for Tasks 1 and 2, jumping accuracy by `+28.26 pp` to `67.88%`.

Consolidation constants $(\kappa, \lambda_{\text{anc}})$ are not invariant to step magnitude; they must scale with $\|s\|_{\text{RMS}}$.

---

### 2.5 Rule 4: Local Predictive Settling and the Efference-Copy Phasic NE Reset Reflex

Suppose an embodied agent learns to move a cursor to a target, and halfway through the episode its motor wiring silently reverses (pushing left now moves right). Without a surprise reflex, the agent sees it is to the left of the target, pushes right, slams into the left wall, and stays pinned there forever because it only ever samples one saturated action (`0/20` recoveries in 2D).

To break that lock-in without any oracle telling the agent a flip occurred, `EfferenceNEResetController` compares the agent's local forward prediction $\hat{y}_t$ against the actual sensory outcome $y_t$, scaled by movement magnitude (efference-copy normalization) with an absolute floor so small jitter near zero never causes false alarms.

```mermaid
stateDiagram-v2
    [*] --> Warmup: Initialize EMA
    Warmup --> Assimilation: First observation sets S_ema
    Assimilation --> Assimilation: Normal error (lr_mult <= 1.25)\nUpdate S_ema = 0.92*S_ema + 0.08*S_t
    Assimilation --> Streak1: allow_reset AND\n(S_t / S_ema > 2.2) AND (S_t > 0.35)
    Streak1 --> Assimilation: Next step normal (Single glitch ignored)
    Streak1 --> PhasicReset: 2nd consecutive shock step\nFIRE RESET: G_0 *= 0.55\nrebabble_remaining = 22..24
    PhasicReset --> PhasicReset: Motor re-babble u ~ U(-0.85, 0.85)\nLocal predictive accommodation\n(rebabble_remaining -= 1)
    PhasicReset --> Assimilation: rebabble_remaining == 0\n(Inverted dynamics re-learned)
```

**Exact Formulation.** Before updating weights, compute $\hat{y}_t = h_0 G_0$ and $e_t = y_t - \hat{y}_t$:
$$S_t = \frac{\sqrt{\text{mean}(e_t^2) + 10^{-12}}}{\sqrt{\text{mean}(y_t^2) + 10^{-12}} + 0.30}, \qquad \rho_t = \frac{S_t}{\max(0.05,\, \bar{S}_{t-1})}$$
If `allow_reset_reflex=True` and $\rho_t > 2.2$ and $S_t > 0.35$ for `2` consecutive steps: decay stale generative readout $G_0 \leftarrow 0.55\, G_0$, set `rebabble_remaining = 22` (1D) or `24` (2D), set $\bar{S}_t \leftarrow \max(\bar{S}_{t-1}, 0.75 S_t)$, and set `lr_mult = 1.25`. Otherwise reset streak to `0` and apply bounded tonic gain $\text{lr\_mult} = \min(1.25,\, 1.0 + 0.15\max(0, \rho_t - 1.2))$, updating $\bar{S}_t = 0.92\bar{S}_{t-1} + 0.08 S_t$.

Capping `lr_mult` at `1.25` is deliberate: in `v2`, allowing a 4× learning-rate boost caused severe overshoot on passive 5× gain shocks (`0.0835` NMSE vs. `0.0298` with the `1.25` cap).

Next, each predictive layer runs $K = 3$ strictly local settling steps from $h^* \leftarrow h^{(0)}$:
$$e_{\text{obs}} = x_{\text{loc}} - h^* G_l, \qquad h^* \leftarrow \tanh\!\left(h^* + \alpha_s \left(e_{\text{obs}} G_l^\top - \lambda_s h^* - \lambda_{\text{sep}} \text{sep}(h^*)\right)\right)$$
followed by local Hebbian updates (norm-clipped at `2.0`):
$$\Delta G_l = \frac{1}{B} (h^*)^\top (x_{\text{loc}} - h^* G_l), \qquad \Delta W_l = \frac{1}{B} \text{row\_drive}(h^* - h^{(0)})^\top \psi_l$$
$$G_l \leftarrow G_l + (\text{lr\_mult}\cdot \eta_G)\Delta G_l, \qquad W_l \leftarrow W_l + (\text{lr\_mult}\cdot \eta_W)\Delta W_l$$

**Worked Example (Jitter vs. Polarity Flip).** Suppose the agent has converged to $\bar{S}_{t-1} = 0.08$:
- *Small jitter near zero:* $y_t = 0.10, \hat{y}_t = 0.00 \implies e_{\text{RMS}} = 0.10$. Then $S_t = \frac{0.10}{0.10 + 0.30} = 0.25$ and $\rho_t = 3.125 > 2.2$, yet $S_t < 0.35$, so the absolute floor blocks any false reset.
- *True polarity inversion:* Agent expects $\hat{y}_t = +0.80$ and observes $y_t = -0.80 \implies e_{\text{RMS}} = 1.60$. Then $S_t = \frac{1.60}{0.80 + 0.30} = 1.455 > 0.35$ and $\rho_t = 18.18 > 2.2$. Two consecutive steps fire the reset reflex.

---

### 2.6 Rule 5: Homeostatic Norm Regulation (and Optional Anti-Timer Spawning)

After every local update, each row $i$ enforces an independent Euclidean norm bound:
$$W_i \leftarrow W_i \cdot \min\!\left(1.0,\; \frac{W_{\max}}{\max(\|W_i\|_2,\, 10^{-6})}\right)$$

In `v6` (`BioBoidsV6Learner`), I also tested surprise-gated dynamic neuron recruitment (unsilencing dormant neurons only when a cohort had first mastered a task, $\text{best\_loss} < 0.65$, and then suffered 3 consecutive steps of disequilibrium, $\mathcal{L}_t > \text{best\_loss} + 0.45$, after cooldown). On Task G (**Figure 5, Right**), this achieved **`0/20`** false-positive spawns on stationary data, **`0/20`** on unlearnable white noise, and **`20/20`** (`1.00 ± 0.00`) recruits on genuine task shifts. At fixed 96-neuron width, however, splitting capacity into quarantined cohorts scored `60.44% ± 0.87%` versus `71.28% ± 0.46%` for distributed consolidation (`v6`), so `BioBoidsFinalLearner` defaults to distributed consolidation when width is fixed.

---

### 2.7 Complete Pseudocode (`BioBoidsFinalLearner`)

```python
# BioBoidsFinalLearner — Strictly Local Training (zero .backward(), zero autograd)

# --- MODE A: Discrete Perception / Classification / Continual Learning ---
def local_batch_step(x, score_fn):
    with torch.no_grad():
        ne_scale = 0.45 + 0.45 * sqrt(clip(-reward_ema, 0.0, 2.5))
        sigma = babble_std * ne_scale

        # 1. Antithetic local perturbations (+xi and -xi) at every layer
        noises = [randn(B, layer.n_rows) * sigma for layer in layers]
        h_pos, psi_pos = forward_perturbed(x, +noises)
        h_neg, psi_neg = forward_perturbed(x, -noises)

        # 2. Single-scalar Dopamine broadcast per sample
        M_DA = score_fn(h_pos) - score_fn(h_neg)          # shape: (B, 1)
        reward_ema = 0.92 * reward_ema + 0.08 * mean(0.5 * (score_pos + score_neg))

        # 3. Strictly local synaptic update per layer
        for l in range(L):
            psi_mid = 0.5 * (psi_pos[l] + psi_neg[l])
            raw_g = ((M_DA * noises[l]).T @ psi_mid) / (2 * sigma**2 * B)

            # Local EMA statistics (always maintained for SNR^2 importance)
            coh_pos = (m[l] * raw_g) > 0.0
            m[l] = beta1 * m[l] + (1 - beta1) * raw_g
            v[l] = beta2 * v[l] + (1 - beta2) * (raw_g ** 2)
            m_hat, v_hat = bias_correct(m[l], v[l], step_t)
            rms = sqrt(v_hat) + eps
            coh_snr2 = clip(abs(m_hat / rms), 0, 1)**2 * coh_pos

            # Decoupled step rule (Variance-Division Dichotomy)
            step = clip(m_hat / rms, -3, 3) if step_mode == "adam" else norm_clip(raw_g, 2.0)

            # Selective SNR^2 Mushroom-Spine Consolidation (scale-matched)
            stiff = consol_stiffness * omega[l]
            gate = 1.0 / (1.0 + stiff)
            pull = consol_anchor_pull * (stiff / (1.0 + stiff)) * (W[l] - anchor[l])
            W[l] += lr * (gate * step - pull)
            omega[l] = min(50.0, omega[l] + consol_rate * coh_snr2)
            anchor[l] += (0.04 / (1.0 + omega[l])) * (W[l] - anchor[l])

            # Homeostatic per-row weight-norm cap
            layers[l].regulate_weights(weight_norm_cap)

# --- MODE B: Online Embodied Control & Non-Stationary Streams ---
def online_predictive_step(x, target_next, allow_reset_reflex):
    with torch.no_grad():
        pred = predict_local_obs(x)                       # y_hat = h_0 @ G_0
        err_rms  = rms(target_next - pred)
        targ_rms = rms(target_next)

        # Causal Absolute-Floored Efference-Copy NE Reset Controller
        lr_mult, fired, in_rebabble = ne_ctrl.step(err_rms, targ_rms, allow_reset_reflex)
        if fired:
            G[0] *= 0.55                                  # Soften stale motor readout

        # Strictly local 3-step predictive settling + Hebbian accommodation
        run_predictive_settling_step(x, target_next, lr_w=lr*lr_mult, lr_g=pred_lr_gen*lr_mult)
        return pred, mse, in_rebabble
```

---

## 3. Research Progression and Dead Ends (`v1` to `v8b`)

Every iteration below was pre-registered before running on 20 held-out seeds (`[2000..2019]`), and failed versions were kept intact on disk rather than overwritten.

| Version | Idea Tested | Verified 20-Seed Result | What Broke / What It Taught Me |
|---|---|---|---|
| [`v1`](https://github.com/shiva2321/Biological-Machanical-Nuron/tree/v2/results/boids_local_learning_v1) | Compare `Boids-3`, `PredBoids-4`, `ContrastBoids-4`, `NeuroBoids-4` | `NeuroBoids-4` hit `87.40%` XOR & `95.83%` Digits; `PredBoids-4` worked online | Pure `Boids-3` stayed at chance (`50.17%` XOR) and trailed untrained features on Digits (`84.61%` vs `86.94%`). |
| [`v2`](https://github.com/shiva2321/Biological-Machanical-Nuron/tree/v2/results/boids_local_learning_v2) | Merge predictive + Dopamine + continuous NE (`HybridBioBoids-5`) | Solved damped 1D control; ablating `DMCNv2` spines hurt Task D (`0.0251 -> 0.1508`) | A 4× NE LR surge overshot badly on 5× gain shocks (`imm NMSE 0.0835` vs `0.0275` without NE). |
| [`v3`](https://github.com/shiva2321/Biological-Machanical-Nuron/tree/v2/results/boids_local_learning_v3) | Per-synapse Adam metaplasticity + decoupled NE reset + consolidation | XOR jumped to `~99.5%`; Task D overshoot fixed (`0.0298`); 1D/2D flips recovered | Per-synapse `1/sqrt(v)` hurt Depth-4 `DMCNv2` (`92.43%` vs `95.39%` without it). |
| [`v4`](https://github.com/shiva2321/Biological-Machanical-Nuron/tree/v2/results/boids_local_learning_v4) | Row-wise RMS metaplasticity + efference-copy surprise | Efference normalization reduced false alarms | **Refuted:** row-wise RMS wrecked Distractor XOR (`88.70%`) and Depth-4 (`82.57%`). Dropped. |
| [`v5`](https://github.com/shiva2321/Biological-Machanical-Nuron/tree/v2/results/boids_local_learning_v5) | CaMKII coherence step gate $c_{ij}^p$ + absolute NE floor + 784D F-MNIST (10k) | `40/40` combined 1D+2D recoveries | **Refuted:** CaMKII step gating starved F-MNIST (`66.87%`), while `no_metaplasticity` hit `79.97%`, exposing the sparse-background `1/sqrt(v)` trap. |
| [`v6`](https://github.com/shiva2321/Biological-Machanical-Nuron/tree/v2/results/boids_local_learning_v6) | Layer-RMS variance floor + mastery-gated dynamic spawning (Task G) | Task G spawning: `0/20` stationary FP, `0/20` white-noise FP, `20/20` shift; distributed `SNR²` CL hit `71.28%` vs Adam `56.41%` | **Refuted:** layer-RMS floor shrank step sizes ~25× (`61.80%` F-MNIST). Quarantined spawning (`60.44%`) trailed distributed consolidation at fixed 96 width. |
| [`v7`](https://github.com/shiva2321/Biological-Machanical-Nuron/tree/v2/results/boids_local_learning_v7) | Pure CaMKII momentum (no `1/sqrt(v)`) + layer-mean `coh_norm` | Confirmed `raw` wins F-MNIST (`79.81%`) and Depth-4 (`95.43%`) | **Refuted on XOR** (`81.82%` vs `99.45%` `adam`) and layer-mean `coh_norm` over-froze CL (`49.13%`). Confirmed the Variance-Division Dichotomy. |
| [`v8_paper`](https://github.com/shiva2321/Biological-Machanical-Nuron/tree/v2/results/boids_local_learning_v8_paper) | Unified `BioBoidsFinalLearner` + full 60k/10k F-MNIST (GPU) + SI/EWC + Online BP+NE | Full 60k F-MNIST: `83.15%` (`DMCNv2`) / `83.39%` (`Reg`) vs `71.10%` (`adam`); Depth-4 `95.35%`; XOR `99.65%`; Task D `0.0298` | **`P-H3` Refuted:** unscaled spring froze `step_mode="raw"` on Task E (`39.62%`). Also flagged `lr=0.04` handicap on Online BP in C1/C2. |
| [`v8b`](https://github.com/shiva2321/Biological-Machanical-Nuron/tree/v2/results/boids_local_learning_v8b_cl_and_control) | Scale-matched Task E springs (`stiff=0.5, pull=0.001`) + fair LR sweep for Online BP on C1/C2 | Task E jumped `+28.26 pp` to **`67.88%`**, beating tuned boundary-free Backprop SI (`66.11%`); NE Reset cut tuned Online BP 2D error by 58% (`0.784 -> 0.330`), while `BioBoidsFinal` recovered ~1.7× faster (`0.600` vs `1.036`) | `V8B-H1` Refuted (`adam` CL `57.92%` still over-stiff); boundary-oracle exact-Fisher EWC stayed ahead (`76.69%`). |

---

## 4. Experimental Protocol, Controls, Baselines, and Oracle Disclosures

- **Pre-registration and disjoint seeds:** Every experiment (`v1`–`v8b`) wrote a frozen `PREREG.md` before running. Hyperparameters were selected strictly on validation seeds `[100, 101, 102]` (logged in `tuning_log.json`). All headline numbers come from one frozen run across **20 independent held-out seeds `[2000..2019]`**, reporting mean ± 95% CI, SD, `[min, max]`, and 95% Wilson intervals for recovery counts.
- **Hardware:** Small CPU tasks ran deterministically with `torch.set_num_threads(1)` across 6 workers; full `60,000`-train / `10,000`-test Fashion-MNIST (`v8`) ran on an NVIDIA GeForce RTX 3060 GPU (`1441.39s` for all 7 domains × 20 seeds).
- **Mandatory null controls:** Majority class, zero-input blind control, frozen untrained random-feature readout, zero-action control, fixed proportional controller (`Fixed-P`), persistence baseline, shuffled-label / shuffled-time controls, stationary & white-noise spawn controls, and targeted ablations (`no_ne_reset`, `no_consolidation`, `no_spines`).
- **Unit-tested baselines:** The automated test suite (16 unit tests in the repository) verifies zero autograd, exact determinism, NE controller floor/shock logic, `BioBoidsFinalLearner` sparsity and `SNR²` consolidation, and tests `Backprop SI` and `Backprop EWC` on a known synthetic 2-task shift to verify both beat naive Adam on Task 0 retention. One mistake that unit test caught before running `v8`: my first EWC draft squared 32-sample mini-batch averaged gradients, shrinking the Fisher diagonal by ~32×. Fixing that to the exact analytical per-sample diagonal Fisher over all training samples and classes made EWC a genuine strong baseline (`76.69%`).
- **Oracle disclosures:**
  1. `base_backprop_ewc_oracle_boundary_96` receives an explicit **task-boundary oracle** (notified at exact task transitions to compute exact diagonal Fisher matrices). Neither `BioBoidsFinal` nor `Backprop SI` receives task boundaries or task IDs.
  2. Classification tasks (`A, B, E, F`) provide a per-sample scalar reward $R(h^\pm) = \log p(y \mid x)$ computed from labels (scalar reward supervision, never label error vectors).
  3. Embodied control (`C1, C2`) provides target coordinate $g_t$ for action selection, with zero notification when motor polarity inverts.

---

## 5. Empirical Results Across All Seven Domains (`n = 20` Held-Out Seeds)

### 5.1 The Variance-Division Dichotomy (`Tasks A, B, F`)

![Figure 1: Variance-Division Dichotomy across Tasks A, B, and Full 60k Fashion-MNIST](figures/boids_paper/fig1_variance_division_dichotomy.png)

*Experiment `v8` (`n = 20` held-out seeds `2000–2019`; raw logs available on [GitHub](https://github.com/shiva2321/Biological-Machanical-Nuron)).*

| Task & Method | Mean ± 95% CI | SD | `[min, max]` | Notes |
|---|---:|---:|---|---|
| **Task A: 8D Distractor Noisy XOR (`[8, 24, 2]`, 6× Distractors)** | | | | |
| `ctrl_majority` / `ctrl_blind` | `49.60% ± 1.67%` / `50.45% ± 1.66%` | `3.80` / `3.80` | `[41.50, 54.00]` / `[43.00, 58.50]` | Null controls |
| `bioboids_final_regular_raw` | `75.12% ± 8.33%` | `19.00` | `[47.50, 100.00]` | Raw mode |
| `bioboids_final_dmcn_v2_raw` | `81.80% ± 7.22%` | `16.48` | `[49.00, 98.50]` | Raw mode |
| `bioboids_final_regular_adam` | `99.43% ± 0.42%` | `0.95` | `[96.50, 100.00]` | Adam mode |
| **`bioboids_final_dmcn_v2_adam`** | **`99.65% ± 0.31%`** | `0.71` | `[97.00, 100.00]` | Best local (`+17.85 pp` over raw) |
| `base_backprop_mlp` | `99.95% ± 0.07%` | `0.15` | `[99.50, 100.00]` | Supervised ceiling |
| **Task B: Depth-4 Digits 10-Class (`[64, 64, 48, 32, 10]`, 4 Layers)** | | | | |
| `ctrl_majority` / `ctrl_blind` | `10.17% ± 0.06%` / `10.07% ± 0.07%` | `0.14` / `0.15` | `[10.00, 10.28]` / `[9.72, 10.28]` | Null controls |
| `bioboids_final_regular_raw` | `92.17% ± 0.83%` | `1.89` | `[89.44, 96.11]` | Raw mode |
| `bioboids_final_dmcn_v2_adam` | `93.39% ± 0.46%` | `1.05` | `[91.39, 95.56]` | Adam mode |
| `bioboids_final_regular_adam` | `94.79% ± 0.61%` | `1.40` | `[91.39, 96.67]` | Best regular |
| **`bioboids_final_dmcn_v2_raw`** | **`95.35% ± 0.50%`** | `1.15` | `[93.33, 97.22]` | Best local (`-1.44 pp` vs BP) |
| `base_backprop_depth4_mlp` | `96.79% ± 0.30%` | `0.68` | `[95.56, 97.78]` | Supervised ceiling |
| **Task F: Full Official `60,000`-Train / `10,000`-Test Fashion-MNIST (`[784, 128, 10]`, GPU)** | | | | |
| `ctrl_majority` / `ctrl_blind` | `10.00% ± 0.00%` / `10.00% ± 0.00%` | `0.00` / `0.00` | `[10.00, 10.00]` | Null controls |
| `bioboids_final_dmcn_v2_adam` | `71.10% ± 0.56%` | `1.28` | `[68.49, 74.04]` | Sparse-border noise amplification |
| `ctrl_untrained_dmcn_readout` | `77.71% ± 0.16%` | `0.36` | `[77.15, 78.34]` | Frozen random features |
| `base_linear_delta` | `81.16% ± 0.08%` | `0.19` | `[80.73, 81.49]` | Linear baseline |
| **`bioboids_final_dmcn_v2_raw`** | **`83.15% ± 0.11%`** | `0.25` | `[82.59, 83.61]` | `+12.05 pp` over adam |
| **`bioboids_final_regular_raw`** | **`83.39% ± 0.11%`** | `0.25` | `[82.83, 83.79]` | Best local (`+2.23 pp` over linear) |
| `base_backprop_mlp` | `88.81% ± 0.11%` | `0.25` | `[88.13, 89.12]` | Supervised ceiling |

Comparing Panels 1 and 3 of Figure 1 makes the dichotomy unmistakable: the exact same trainer needs `adam` on dense 6× distractors (`+17.85 pp`) and `raw` on sparse 784D vision (`+12.05 pp`). Notably, regular point neurons work slightly *better* than `DMCNv2` on static 60k Fashion-MNIST (`83.39%` vs. `83.15%`), confirming that `BioBoidsFinal` is genuinely substrate-agnostic.

---

### 5.2 Embodied Motor-Inversion Recovery (`Tasks C1 & C2`)

![Figure 2: Embodied 1D and 2D Motor-Inversion Recovery](figures/boids_paper/fig2_embodied_motor_inversions.png)

*Experiment `v8b` (`n = 20` held-out seeds `2000–2019`; Online Backprop baselines fairly LR-tuned on `[100..102]` over `[0.005, 0.01, 0.02, 0.04]`).*

| Task & Method | Pre Error | Imm Post | Steady Post (Mean ± CI) | `[min, max]` | Recoveries (95% Wilson CI) |
|---|---:|---:|---:|---|---|
| **Task C1: 1D Square-Wave Polarity Flip (`rec < 0.35`)** | | | | | |
| `ctrl_zero_action` | `0.852` | `0.861` | `0.851 ± 0.020` | `[0.784, 0.921]` | `0/20` `[0.000, 0.161]` |
| `ctrl_fixed_p` | `0.112` | `2.190` | `2.144 ± 0.012` | `[2.127, 2.253]` | `0/20` `[0.000, 0.161]` |
| `abl_final_dmcn_no_ne_reset` | `0.122` | `1.853` | `1.747 ± 0.366` | `[0.106, 2.263]` | `4/20` `[0.081, 0.416]` |
| `bioboids_final_regular` | `0.219` | `0.549` | `0.210 ± 0.198` | `[0.099, 2.133]` | `19/20` `[0.764, 0.991]` |
| `base_online_backprop_no_ne` (tuned `lr=0.01`) | `0.133` | `0.641` | `0.158 ± 0.017` | `[0.098, 0.258]` | `20/20` `[0.839, 1.000]` |
| `base_online_backprop_with_ne` (tuned `lr=0.005`) | `0.154` | `0.581` | `0.174 ± 0.032` | `[0.097, 0.408]` | `19/20` `[0.764, 0.991]` |
| **`bioboids_final_dmcn_v2`** | `0.162` | **`0.451`** | **`0.146 ± 0.026`** | `[0.107, 0.315]` | **`20/20` `[0.839, 1.000]`** |
| **Task C2: 2D 180° Motor Inversion (`rec < 0.45`)** | | | | | |
| `ctrl_zero_action` | `0.806` | `0.819` | `0.815 ± 0.009` | `[0.781, 0.849]` | `0/20` `[0.000, 0.161]` |
| `ctrl_fixed_p_2d` | `0.072` | `2.970` | `3.168 ± 0.041` | `[3.018, 3.304]` | `0/20` `[0.000, 0.161]` |
| `abl_final_dmcn_no_ne_reset` | `0.188` | `2.919` | `3.172 ± 0.056` | `[2.753, 3.304]` | `0/20` `[0.000, 0.161]` |
| `bioboids_final_regular` | `0.208` | `1.753` | `1.717 ± 0.588` | `[0.165, 3.284]` | `8/20` `[0.219, 0.613]` |
| `base_online_backprop_2d_no_ne` (tuned `lr=0.01`) | `0.234` | `1.577` | `0.784 ± 0.404` | `[0.235, 3.123]` | `15/20` `[0.531, 0.888]` |
| `base_online_backprop_2d_with_ne` (tuned `lr=0.005`) | `0.221` | `1.036` | `0.330 ± 0.197` | `[0.180, 2.202]` | `18/20` `[0.699, 0.972]` |
| **`bioboids_final_dmcn_v2`** | `0.190` | **`0.600`** | **`0.318 ± 0.273`** | `[0.166, 2.963]` | **`19/20` `[0.764, 0.991]`** |

Two points stand out here. First, fairly tuning Online Backprop's learning rate in `v8b` mattered a lot: at `lr=0.04` in `v8` it failed (`0/20` in 2D), whereas at `lr=0.01` it reached `15/20` (`0.784`), and adding `EfferenceNEResetController` cut its 2D steady error by 58% (`0.330`, `18/20`). Second, even against that boosted Online Backprop + NE baseline, backprop-free `BioBoidsFinal + DMCNv2` still achieved `20/20` (1D) and `19/20` (2D) recoveries and cut immediate post-inversion error in 2D from `1.036` down to `0.600`. On 2D inversion, regular point neurons only recovered `8/20` times, showing that `DMCNv2`'s temporal spines play a real role in coupled 2D dynamics.

---

### 5.3 Replay-Free Continual Learning vs. Adam, SI, and EWC (`Task E`)

![Figure 3: Replay-Free Continual Learning vs Backprop Adam, SI, and Oracle-Boundary EWC](figures/boids_paper/fig3_continual_learning_vs_si_ewc.png)

*Experiments `v8` and `v8b` (`n = 20`, `[64, 96, 10]`, 15 epochs/task, 0 replay).*

| Method | Boundary Oracle? | T0 (`0°`) | T1 (`90°`) | T2 (`180°`) | 3-Task Avg (Mean ± CI) | SD | `[min, max]` |
|---|---|---:|---:|---:|---:|---:|---|
| `bioboids_final_dmcn_v2_96` (`v8`, unscaled raw) | No | `67.72%` | `19.14%` | `31.99%` | `39.62% ± 1.09%` | `2.49` | `[34.72, 43.33]` |
| `bioboids_final_regular_adam_96` (`v8b`, over-stiff) | No | `84.14%` | `26.94%` | `39.21%` | `50.10% ± 1.06%` | `2.42` | `[46.20, 54.72]` |
| `abl_final_dmcn_adam_no_consol_96` | No | `45.04%` | `26.47%` | `94.19%` | `55.24% ± 1.31%` | `2.99` | `[49.91, 63.06]` |
| `base_backprop_adam_cl_96` (Naive Backprop) | No | `47.76%` | `25.28%` | `96.39%` | `56.48% ± 0.42%` | `0.95` | `[55.09, 58.70]` |
| `bioboids_final_dmcn_v2_adam_96` (`v8b`, over-stiff) | No | `88.42%` | `40.78%` | `44.56%` | `57.92% ± 0.67%` | `1.53` | `[55.09, 61.11]` |
| `abl_final_dmcn_raw_no_consol_96` (`raw`, no consol) | No | `51.83%` | `44.79%` | `91.85%` | `62.82% ± 0.84%` | `1.91` | `[58.80, 66.02]` |
| `base_backprop_si_cl_96` (Tuned `c_si=0.1`, Zenke '17) | No | `63.42%` | `46.01%` | `88.89%` | `66.11% ± 0.71%` | `1.61` | `[61.85, 68.43]` |
| **`bioboids_final_dmcn_v2_raw_scaled_96`** (`raw` + `SNR²`) | **No** | **`65.42%`** | **`54.47%`** | **`83.75%`** | **`67.88% ± 0.64%`** | `1.46` | `[65.37, 70.56]` |
| `base_backprop_ewc_oracle_boundary_96` (`lam=100`, Exact Fisher) | **Yes (declared)** | `80.40%` | `82.68%` | `66.97%` | **`76.69% ± 0.58%`** | `1.32` | `[74.44, 79.17]` |

Even without consolidation, `step_mode="raw"` local babbling (`62.82%`) already forgets less than Backprop Adam (`56.48%`). Adding scale-matched `SNR²` mushroom-spine consolidation raises both T0 (`51.83% -> 65.42%`) and T1 (`44.79% -> 54.47%`) for a `67.88% ± 0.64%` average—ahead of fairly tuned boundary-free Backprop SI (`66.11% ± 0.71%`), with non-overlapping 95% CIs. Exact-Fisher Backprop EWC (`76.69% ± 0.58%`) remains `8.81 pp` higher by using an explicit task-boundary oracle.

---

### 5.4 Non-Stationary 5× Gain Shock Forecasting (`Task D`)

![Figure 4: Non-Stationary 5x Gain Shock Forecasting NMSE](figures/boids_paper/fig4_nonstationary_shock_nmse.png)

*Experiments `v2` and `v8` (`n = 20` held-out seeds).*

| Method | Pre-Shock NMSE | Immediate Post-Shock NMSE (`t=305..360`) | Steady Post-Shock NMSE (`t=360..600`) |
|---|---:|---:|---:|
| `ctrl_persistence` (predict $y_t$) | `0.1498` | `0.0784 ± 0.0017` | `0.0764 ± 0.0009` |
| `bioboids_final_regular` | `0.1673` | `0.1405 ± 0.0078` | `0.1387 ± 0.0035` |
| `v2_hybrid5_dmcn_v2` (Uncapped 4× NE LR) | `0.1180` | `0.0835 ± 0.0370` | `0.0251 ± 0.0017` |
| `base_online_ar8_rls` (Classical Online RLS) | `0.0957` | `0.0520 ± 0.0348` | **`0.0077 ± 0.0003`** |
| **`bioboids_final_dmcn_v2`** (Decoupled `ne_lr_cap=1.25`) | `0.1211` | **`0.0298 ± 0.0062`** | **`0.0233 ± 0.0014`** |

Capping tonic NE at `1.25×` eliminates `v2`'s overshoot (`0.0835 -> 0.0298`) and beats classical Online AR(8) RLS immediately after the 5× amplitude jump (`0.0298` vs. `0.0520`), while AR(8) RLS remains stronger in steady-state linear tracking (`0.0077`). Regular point neurons fail here (`0.1387`) because they lack temporal spines and causal gain conditioning.

---

### 5.5 Unsupervised Limits (`v1`) and Anti-Timer Recruitment (`v6`)

![Figure 5: Unsupervised Boids-3 Failure Boundary and Anti-Timer Spawning Controls](figures/boids_paper/fig5_boids_v1_and_spawning.png)

*Experiments `v1` and `v6` (`n = 20` held-out seeds).*

---

## 6. Falsifier Ledger, Efficiency Trade-Offs, and Honest Limitations

### 6.1 Summary of Pre-Registered Falsifiers

| Hypothesis / Claim | Experiment(s) | Measured Result (`n = 20`) | Outcome |
|---|---|---|---|
| Pure `Boids-3` fails task-directed learning under distractors | `v1` | `50.17% ± 1.22%` XOR; `84.61%` Digits (< untrained `86.94%`) | Confirmed |
| Unified trainer exhibits Variance-Division Dichotomy across Tasks A, B, F | `v8_paper` | XOR `99.65%` (`adam`) vs `81.80%` (`raw`); Full 60k F-MNIST `83.15%` (`raw`) vs `71.10%` (`adam`); Depth-4 `95.35%` | **`P-H1` PASSED** |
| Decoupled tonic NE (`<= 1.25×`) preserves Task D shock forecasting | `v8_paper` | `imm 0.0298 ± 0.0062`, `steady 0.0233 ± 0.0014` | **`P-H4` PASSED** |
| `BioBoidsFinal + DMCNv2` beats fairly LR-tuned `Online Backprop + NE Reset` on C1 & C2 | `v8b` | C1: `20/20` (`0.146`) vs `19/20` (`0.174`); C2: `19/20` (`imm 0.600`, `steady 0.318`) vs `18/20` (`imm 1.036`, `steady 0.330`) | **`V8B-H3` PASSED** *(Note: `v8` `P-H2` failed strict `steady < 0.25` on C2 due to 1 outlier seed `2.963`)* |
| Scale-matched `SNR²` consolidation (`raw`) recovers Task E and beats boundary-free SI | `v8b` | `67.88% ± 0.64%` vs `no_consol 62.82%`, `Adam 56.48%`, `SI 66.11%` (trails oracle `EWC 76.69%`) | **`V8B-H2` PASSED** *(Note: `v8` `P-H3` unscaled `39.62%` and `v8b` `V8B-H1` `adam 57.92%` FAILED)* |
| Mastery + disequilibrium spawning avoids timer/white-noise false positives | `v6` | `0/20` stationary FP, `0/20` white-noise FP, `20/20` shift recruits (`1.00 ± 0.00`) | Passed Task G *(fixed-width CL `60.44%` lost to distributed `71.28%`)* |

### 6.2 Efficiency Trade-Offs vs. Backpropagation

I matched epoch and sample budgets rather than profiling wall-clock runtime or peak VRAM per method, so exact speed and memory benchmarks remain unmeasured. Structurally:
- **Per-step compute:** Mode A runs two `@torch.no_grad()` forward passes (`+ξ`, `-ξ`) plus one local outer product per layer, versus Backprop's one forward + one backward pass (which performs two matrix multiplies per layer plus stores an activation tape). On standard NVIDIA GPUs, PyTorch's autograd kernels are heavily optimized, so `BioBoidsFinal` is not faster in GPU wall-clock time; its advantage is hardware locality and zero weight-transport wiring.
- **Synaptic state memory:** Storing `(W, meta_m, meta_v, consol_omega, consol_anchor)` takes `5×` parameter memory, matching Backprop Adam + SI/EWC, while eliminating experience-replay buffers.
- **Sample efficiency:** On wide 784D vision (`404k` parameters), single-scalar babbling has higher variance per batch than vector-gradient backprop (`83.39%` vs. `88.81%` at 25 epochs). On online 2D motor inversion, however, `BioBoidsFinal + DMCNv2` is roughly 1.7× faster to recover immediately post-flip (`0.600` vs. `1.036`).

### 6.3 Open Limitations

1. **Vision gap to Backpropagation:** A `5.4–5.7 pp` gap remains on full 60k Fashion-MNIST due to the $O(1/\sqrt{P})$ variance scaling of a single global scalar across 404k parameters. Testing convolutional weight sharing or block-local scalar broadcasts is a clear next step.
2. **Step-scale dependence of consolidation:** Consolidation constants $(\kappa, \lambda_{\text{anc}})$ had to be matched to `step_mode="raw"` manually in `v8b`. Scaling `pull` automatically by a local EMA of `RMS(step)` is worth testing in future work.
3. **Continual learning gap to boundary-oracle EWC:** Boundary-free local consolidation (`67.88%`) beat boundary-free SI (`66.11%`) but still trails exact-Fisher EWC (`76.69%`), which uses explicit task-boundary signals.
4. **C2 steady-error overlap and outlier seed:** On Task C2, 1 of 20 seeds did not recover (`2.963`), so steady-state 95% CIs (`0.318 ± 0.273`) overlap with LR-tuned `Online Backprop + NE Reset` (`0.330 ± 0.197`); the cleanly separated margin is in immediate post-inversion error (`0.600` vs. `1.036`).
5. **Domain scope:** Experiments cover 1D–784D vectors, 2–4 layers, 1D/2D damped plants, and 3-task continual digits; CNNs, high-DOF robotics, and language models remain untested.

---

## 7. Conclusion

Pure 3-rule unsupervised Boids flocking cannot solve task-directed learning. Pairing it with four concrete local mechanisms inside one unified trainer (`BioBoidsFinalLearner`)—antithetic babbling with single-scalar Dopamine broadcast, decoupled variance normalization (`raw` vs. `adam`), scale-matched `SNR²` mushroom-spine consolidation, and local predictive settling with an absolute-floored efference-copy Noradrenaline reset—produces verified, 20-seed performance across seven domains without a single `.backward()` call: `99.65%` on Distractor XOR, `95.35%` on Depth-4 Digits, `83.15%–83.39%` on full `60,000`-sample Fashion-MNIST, `20/20` (1D) and `19/20` (2D) motor-inversion recoveries, `0.0298` immediate 5× shock NMSE, and `67.88%` replay-free continual learning ahead of boundary-free Backprop SI. Just as importantly, documenting what failed uncovered two general rules of local plasticity (the Variance-Division Dichotomy and the Consolidation Step-Scale Matching Law) and produced a standalone `EfferenceNEResetController` that improves online backpropagation controllers too.

---

## Appendix A: Reproduction Commands

Repository: [https://github.com/shiva2321/Biological-Machanical-Nuron](https://github.com/shiva2321/Biological-Machanical-Nuron)

```bash
git clone https://github.com/shiva2321/Biological-Machanical-Nuron.git
cd Biological-Machanical-Nuron

# 1. Run all 16 unit tests (zero-autograd, determinism, NE controller, SI & EWC baseline checks)
python -m pytest rpn/tests/test_local_boids.py -v

# 2. Reproduce the master 7-domain v8 study (CPU + GPU for full 60k Fashion-MNIST)
python -u rpn/benchmarks/boids_local_learning_v8_paper_benchmark.py --mode both --workers 6

# 3. Reproduce the v8b scale-matched CL (vs SI/EWC) & LR-tuned Online Backprop C1/C2 study
python -u rpn/benchmarks/boids_local_learning_v8b_benchmark.py --mode both --workers 6

# 4. Regenerate all 5 figures directly from the results JSON files
python rpn/benchmarks/generate_boids_paper_figures.py
```

---

## Appendix B: References

1. Beggs, J. M., & Plenz, D. (2003). Neuronal avalanches in neocortical circuits. *The Journal of Neuroscience*, 23(35), 11167–11177.
2. Bienenstock, E. L., Cooper, L. N., & Munro, P. W. (1982). Theory for the development of neuron selectivity: orientation specificity and binocular interaction in visual cortex. *The Journal of Neuroscience*, 2(1), 32–48.
3. Chollet, F. (2019). On the measure of intelligence. *arXiv preprint arXiv:1911.01547*.
4. Cogitate Consortium, Ferrante, O., Gorska-Klimowska, U., Henin, S., et al. (2025). Adversarial testing of global neuronal workspace and integrated information theories of consciousness. *Nature*, 642(8066), 133–142. https://doi.org/10.1038/s41586-025-08888-1
5. Friston, K. (2010). The free-energy principle: a unified brain theory? *Nature Reviews Neuroscience*, 11(2), 127–138. https://doi.org/10.1038/nrn2787
6. Gerstner, W., Lehmann, M., Liakoni, V., Corneil, D., & Brea, J. (2018). Eligibility traces and plasticity on behavioral time scales: experimental support of neoHebbian three-factor learning rules. *Frontiers in Neural Circuits*, 12, Article 53. https://doi.org/10.3389/fncir.2018.00053
7. Gidon, A., Zolnik, T. A., Fidzinski, P., Bolduan, F., Papoutsi, A., Poirazi, P., Holtkamp, M., Vida, I., & Larkum, M. E. (2020). Dendritic action potentials and computation in human layer 2/3 cortical neurons. *Science*, 367(6473), 83–87.
8. Harnad, S. (1990). The symbol grounding problem. *Physica D: Nonlinear Phenomena*, 42(1–3), 335–346. https://doi.org/10.1016/0167-2789(90)90087-6
9. Hinton, G. (2022). The Forward-Forward algorithm: some preliminary investigations. *arXiv preprint arXiv:2212.13345*.
10. Journé, A., Rodriguez, H. G., Guo, Q., & Moraitis, T. (2023). Hebbian deep learning without feedback (`SoftHebb`). *International Conference on Learning Representations (ICLR 2023)*. arXiv:2209.11883.
11. Kirkpatrick, J., Pascanu, R., Rabinowitz, N., Veness, J., Desjardins, G., Rusu, A. A., Milan, K., Quan, J., Ramalho, T., Grabska-Barwinska, A., Hassabis, D., Clopath, C., Kumaran, D., & Hadsell, R. (2017). Overcoming catastrophic forgetting in neural networks (`EWC`). *Proceedings of the National Academy of Sciences (PNAS)*, 114(13), 3521–3526. https://doi.org/10.1073/pnas.1611835114
12. Krotov, D., & Hopfield, J. J. (2019). Unsupervised learning by competing hidden units. *Proceedings of the National Academy of Sciences (PNAS)*, 116(16), 7723–7731.
13. Larkum, M. (2013). A cellular mechanism for cortical associations: an organizing principle for the cerebral cortex. *Trends in Neurosciences*, 36(3), 141–151.
14. Rao, R. P. N., & Ballard, D. H. (1999). Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects. *Nature Neuroscience*, 2(1), 79–87.
15. Reynolds, C. W. (1987). Flocks, herds, and schools: a distributed behavioral model. *ACM SIGGRAPH Computer Graphics*, 21(4), 25–34. https://doi.org/10.1145/37402.37406
16. Sacramento, J., Ponte Costa, R., Bengio, Y., & Senn, W. (2018). Dendritic cortical microcircuits approximate the backpropagation algorithm. *Advances in Neural Information Processing Systems (NeurIPS)*, 31, 8721–8732.
17. Schultz, W., Dayan, P., & Montague, P. R. (1997). A neural substrate of prediction and reward. *Science*, 275(5306), 1593–1599.
18. Song, Y., Millidge, B., Salvatori, T., Lukasiewicz, T., Xu, Z., & Bogacz, R. (2024). Inferring neural activity before plasticity as a foundation for learning beyond backpropagation. *Nature Neuroscience*, 27, 348–358.
19. Turrigiano, G. G., Leslie, K. R., Desai, N. S., Rutherford, L. C., & Nelson, S. B. (1998). Activity-dependent scaling of quantal amplitude in neocortical neurons. *Nature*, 391, 892–896.
20. Zenke, F., Poole, B., & Ganguli, S. (2017). Continual learning through synaptic intelligence (`SI`). *Proceedings of the 34th International Conference on Machine Learning (ICML 2017)*, PMLR 70, 3987–3995.
