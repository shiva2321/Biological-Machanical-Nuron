# Emergent Local Learning Rules: From Neuroscience, Developmental Psychology, and Philosophy of Mind to Boids-Like Neural Algorithms

> **Purpose:** Interdisciplinary research foundation for designing strictly local, backpropagation-free, Boids-like neuron learning rules and empirically testing them on both **regular point neurons** and **`DMCNv2` stateful dendritic neurons** under the `GEMINI.md` integrity protocol.  
> **Epistemic Standard:** Mechanisms documented in retrieved literature are explicitly distinguished from contested theories, engineering inspiration, and testable hypotheses. Biological analogies are treated as *design inspiration*, not proof of algorithmic superiority (`GEMINI.md` §11).

---

## 1. The Core Question: Can Intelligence Emerge Like Boids?

Craig Reynolds' **Boids** model shows that complex, lifelike flocking emerges from **three purely local rules** executed independently by every agent with no central choreographer:
1. **Cohesion** — steer toward the local average position of neighbors.
2. **Separation** — steer away to avoid crowding local neighbors.
3. **Alignment** — steer toward the local average heading of neighbors.

Can an artificial neural network learn—and exhibit adaptive intelligence—in the same decentralized way, where every neuron follows a small set of predefined local rules with **no global loss backpropagation and no centralized weight solver**?

To answer that honestly, we must first understand what **learning**, **intelligence**, **meaning**, **consciousness**, and **infant development** actually are across neuroscience, psychology, cognitive science, and complex systems—and where purely local self-organization succeeds versus where it hits hard mathematical limits.

---

## 2. What Are Learning, Intelligence, Meaning, and Understanding?

### 2.1 Intelligence Is Not Memorized Skill
In cognitive science and AI theory, François Chollet (*On the Measure of Intelligence*, 2019) draws a sharp line between **crystallized skill** (high performance on a fixed, heavily trained distribution) and **intelligence** (the *efficiency* with which an agent acquires **new skills** in novel, low-data situations using its priors and experience). A lookup table or massively over-trained pattern matcher can score 100% on a static task while possessing near-zero adaptability when rules change.

From biological and systems perspectives, Michael Levin's work on **collective intelligence** frames intelligence as a multi-scale competency: groups of simpler agents (cells navigating anatomical morphospace via bioelectric networks, or neurons navigating behavioral/cognitive space) coordinating via local interactions to reliably reach macro-level goal states despite perturbations, damage, or novel starting conditions.

### 2.2 What Do "Meaning" and "Understanding" Actually Mean?
Why does a database or passive correlator not "understand" what its symbols refer to?
- **The Symbol Grounding Problem (Harnad, 1990):** Formal symbols defined only in terms of other formal symbols enter an infinite regress (like trying to learn an unfamiliar language using only a monolingual dictionary in that language). Syntax alone does not generate semantics.
- **Enactivism & Sensorimotor Contingencies (Varela; O'Regan & Noë):** Cognitive science's grounded answer is that meaning is not a static picture stored inside a passive receiver. Cognition is *enacted*: an organism understands an object or state when it masters the **lawful regularities linking its actions to sensory changes** (*sensorimotor contingencies* — e.g., "if I push left, the visual field shifts right; if I release the cup, it falls").
- **Causal World Models & Counterfactuals:** Understanding manifests behaviorally as the ability to predict the consequences of interventions ("what happens if I do $a$ instead of $b$?") and adjust action accordingly, rather than merely memorizing passive correlations.

**Engineering Consequence:** A learning algorithm trained solely on passive, static observations can organize *statistical structure* (clusters, receptive fields), but **meaningful, goal-directed understanding requires a closed sensorimotor or predictive loop** where neural states predict sensory consequences and actions alter future sensory states.

---

## 3. How the Brain Works Locally (Neurobiology & Systems Neuroscience)

Biological brains achieve deep, multi-timescale learning with zero global backpropagation (`requires_grad=False`, no weight-transport symmetry, no global forward-backward phase locking). Literature across cellular biophysics and systems neuroscience points to **five interacting local mechanisms**:

1. **Multi-Compartment Active Dendrites (Not Point Neurons):**
   - Cortical pyramidal neurons segregate bottom-up sensory inputs (basal dendrites) from top-down context/feedback (apical tuft in Layer 1) (Larkum, 2013; Sacramento et al., 2018; `docs/FOUNDATIONS_NEURO_BIO_PSYCH.md`).
   - Local NMDA voltage plateaus and graded, non-monotonic human L2/3 dendritic calcium action potentials (**dCaAPs**; Gidon et al., 2020) allow a *single* neuron to act like a multi-branch nonlinear processor (capable of solving linearly non-separable logic such as XOR within one cell).
   - **Relevant to `Neuron_v2`:** `DMCNv2`'s `UnifiedDendriticLayer` directly models multi-scale temporal spines, paired multiplicative branches, and blended `dCaAP` non-monotonicity—making it an ideal testbed against standard point neurons.

2. **Local Hebbian + Competitive Plasticity (Cohesion & Separation):**
   - Pure Hebbian plasticity ("fire together, wire together", STDP; Bi & Poo, 1998) is unstable on its own: all neurons collapse onto the highest-variance input direction or saturate to infinity.
   - Biological circuits prevent collapse via **lateral GABAergic inhibition / competition** and **decorrelation**. In computational models, Krotov & Hopfield (2019) and **SoftHebb** (Journé et al., 2023) showed that purely local competitive Hebbian rules (Soft Winner-Take-All + anti-Hebbian repulsion of runners-up + weight normalization) can self-organize Gabor-like and object-part feature hierarchies without any targets or backprop.

3. **Homeostatic Plasticity, E/I Balance, and Self-Organized Criticality (Alignment / Regulation):**
   - Individual neurons monitor their own long-term firing rates and apply **multiplicative synaptic scaling** (Turrigiano, 1998) or **BCM sliding thresholds** (Bienenstock, Cooper & Munro, 1982) so they neither die silent nor saturate.
   - Combined with dynamic **Excitation/Inhibition (E/I) balance**, local homeostasis tunes cortical networks toward **Self-Organized Criticality (SOC)**—empirically observed as power-law neuronal avalanches with branching ratio $\sigma \approx 1$ (Beggs & Plenz, 2003). Criticality maximizes dynamic range, information transmission, and sensitivity to weak perturbations.

4. **Local Predictive Coding & Free Energy Minimization:**
   - Under Predictive Coding (Rao & Ballard; Bastos & Friston; Sacramento & Senn; Song & Bogacz, 2024) and **Canonical Neural Networks** (Isomura & Friston), neurons minimize **local prediction error** (or variational free energy) using strictly local interactions between value/state units and error/dendritic mismatch compartments.
   - Recent mathematical unifications (Millidge, Salvatori, Song, Bogacz; Scellier & Bengio's **Equilibrium Propagation**) show that energy-based local relaxation (free vs. nudged phases) and predictive coding approximate error gradients locally without an explicit backward graph, and *in vitro* cortical cultures (*DishBrain* / Isomura & Friston) empirically self-organize under closed-loop sensory feedback to reduce unpredictability.

5. **Three-Factor Neuromodulated Plasticity & Behavioral Timescale Plasticity (BTSP):**
   - Local pre/post coincidence alone cannot tell a synapse whether an action taken 2 seconds ago led to food or pain (distal temporal credit assignment).
   - The brain solves this via **Three-Factor Rules** (Gerstner et al., 2018): each synapse maintains a decaying local **eligibility trace** $e_{ij}(t)$ of recent pre-post activity, which is only converted into a durable weight change when gated by a **global scalar neuromodulator** $M(t)$—such as **Dopamine** (reward prediction error, Schultz et al., 1997), **Noradrenaline** (unexpected surprise/volatility), or **Acetylcholine** (attention/precision).
   - Similarly, **Behavioral Timescale Synaptic Plasticity (BTSP)** in hippocampal pyramidal cells (Magee & Grienberger) bridges second-long behavioral windows in a single trial using dendritic plateau potentials as an instructive gate over decaying synaptic eligibility traces.

---

## 4. How Does Consciousness Emerge — And What Does Science Actually Know?

Consciousness is one of the deepest open problems in science. It is critical to be intellectually honest: **no consensus theory has been proven**, and we should never claim a toy neural network is "conscious." However, the leading neuroscientific frameworks—and their first large-scale empirical adversarial test—highlight specific *architectural motifs* relevant to cognitive systems:

| Theory | Core Mechanism Proposed for Consciousness | Key Architectural Motif |
|---|---|---|
| **Global Neuronal Workspace Theory (GNWT)** (Baars, Dehaene, Changeux) | Unconscious specialized modules compete; winning information triggers nonlinear frontoparietal **ignition** and is **broadcast globally** so all modules can coordinate on it. | Bottlenecked global broadcast / shared workspace + routing. |
| **Integrated Information Theory (IIT)** (Tononi, Koch) | Consciousness corresponds to irreducible **cause-effect integration** ($\Phi$) across a tightly coupled posterior cortical "hot zone" (neither fragmented nor purely feedforward). | Dense recurrent integration across specialized units. |
| **Recurrent Processing Theory (RPT)** (Lamme) | Pure feedforward sweeps are unconscious; awareness begins when **local recurrent feedback** loops form within and between sensory hierarchies. | Bidirectional recurrent settling / top-down feedback. |
| **Predictive Processing / Controlled Hallucination** (Anil Seth, Friston, Clark) | Conscious experience is a hierarchical generative **best guess** about external and internal (*interoceptive*, body-state) causes of sensory signals, continually corrected by prediction error. | Interoceptive homeostasis + hierarchical generative world model. |
| **Attention Schema Theory (AST)** (Graziano) | The brain builds a simplified internal control model of its *own* attentional state to better regulate attention and model other agents. | Self-monitoring / metacognitive state representation. |

### The Landmark COGITATE Adversarial Collaboration (*Nature*, 2025)
In 2025, the preregistered, multi-lab **COGITATE** consortium (256 participants across fMRI, MEG, and intracranial EEG) tested GNWT and IIT head-to-head:
- **Outcome:** Neither theory won cleanly; **both faced major empirical falsifications**.
  - Against IIT: predicted sustained synchronization within the posterior cortical hot zone throughout a conscious percept was largely absent.
  - Against GNWT: predicted sharp frontoparietal ignition at stimulus *offset* (e.g., P3b) was absent, and prefrontal decoding of certain stimulus features was weaker than predicted.
  - Posterior cortex carried stronger sustained content decoding than GNWT expected, while dynamic mechanisms fell short for both.
- **Takeaway for Algorithm Design:** As Anil Seth noted, the science of consciousness is still young. Yet across almost all major frameworks, pure one-way feedforward mapping is insufficient for flexible cognition—**recurrent feedback, local integration, global low-bandwidth broadcast (modulatory/workspace signals), and interoceptive homeostasis** recur as the core functional ingredients.

---

## 5. How Does a Baby Learn — And How Does Behavior Change After Learning?

Developmental psychology and developmental neuroscience reveal that babies are **not** passive supervised datasets waiting for gradient descent. They are **active, embodied, self-directed dynamical systems**:

1. **Sensorimotor Self-Organization & Dynamic Systems (Thelen & Smith):**
   - Motor and cognitive skills are not hard-coded blueprints; they emerge dynamically from the coupling of body mechanics, environment, and neural plasticity (Thelen's "mountain stream" metaphor).
   - **Linda Smith's Embodied Cognition:** Infants actively generate their own training curriculum—turning objects in their hands, dropping spoons, crawling—creating tight correlations between self-generated actions and multi-modal sensory streams.

2. **Motor & Vocal Babbling (Structured Active Perturbation):**
   - Long before words or precise reaching, babies inject **spontaneous exploratory variability** (kicking, waving, vocal babbling). This lets the brain discover the forward and inverse mappings between motor commands and sensory consequences without a teacher providing target motor vectors.

3. **Intrinsic Motivation & Learning Progress (Gopnik; Oudeyer):**
   - **Alison Gopnik ("Scientist in the Crib"):** Infants actively run causal interventions ("what happens if I drop this?") and pay disproportionate attention to violations of expectation (anomalies / prediction errors).
   - **Pierre-Yves Oudeyer (Learning Progress / Goldilocks Principle):** How does a baby choose what to explore without getting stuck staring at white noise (high error, zero learnability) or a blank wall (zero error, zero novelty)? By maximizing **Learning Progress**—the *rate of decrease* in prediction error! Babies seek stimuli that are *optimally discrepant*: currently surprising, yet learnable.

4. **How Behavior Changes: Assimilation $\to$ Disequilibrium $\to$ Accommodation (Piaget):**
   - **Assimilation:** A learned internal model/schema handles familiar inputs smoothly (low prediction error $\to$ stable, habitual behavior).
   - **Disequilibrium (Surprise / Failure):** When an action produces an unexpected outcome, prediction error spikes—triggering exploratory perturbation and increased plasticity (noradrenergic/cholinergic arousal).
   - **Accommodation:** Local circuits reorganize (synaptic update + structural rewiring) to explain the new contingency, causing a **qualitative behavioral shift** (e.g., switching from grabbing everything identically to adjusting grip by object weight/shape).

5. **Neurobiological Scaffolding Over Time:**
   - **Overproduction $\to$ Synaptic Pruning:** Infant brains start hyper-connected and sculpt efficiency by pruning inactive/redundant synapses while stabilizing active ones.
   - **Critical Periods:** Windows of heightened E/I plasticity where sensory maps self-organize rapidly before inhibitory maturation locks in stable representations.
   - **Sleep Consolidation:** Waking experience tags synapses and stores fast episodic traces; **sleep** replays trajectories (sharp-wave ripples), stabilizes useful connections, and homeostatically downscales noise—preventing catastrophic forgetting.

---

## 6. From Boids to Local Neural Learning: What 3 Rules Can and Cannot Do

Mapping Reynolds' Boids directly onto a population of artificial neurons yields a remarkably clean correspondence—and immediately exposes a **fundamental theoretical boundary**:

| Reynolds' Boids Rule | Pure Neural Analogue (`Boids-3`) | What Emerges | Hard Theoretical Limit |
|---|---|---|---|
| **1. Cohesion** (move toward local neighbors) | **Hebbian Attraction:** move synaptic weights toward correlated inputs that make this neuron fire. | Feature prototypes, manifold clustering, receptive fields (Krotov-Hopfield, SoftHebb). | **Task-Agnostic Variance Bias:** latches onto the *loudest/brightest* inputs even if irrelevant (e.g., `Neuron_v2`'s refuted Motion-Oja on Pixel Pong learned paddles and ignored the ball). |
| **2. Separation** (avoid crowding) | **Lateral Competition / Decorrelation:** Soft-WTA inhibition + anti-Hebbian push on losing/redundant peers. | Diverse, sparse, non-redundant population codes; prevents representation collapse. | Cannot align hidden features with a distant downstream goal or nonlinear label boundary. |
| **3. Alignment** (match local heading/speed) | **Homeostatic Regulation:** sliding firing threshold + weight norm conservation (critical operating point). | Stability, wide dynamic range, zero dead/exploding units (criticality). | Stabilizes dynamics, but supplies no causal credit assignment across layers or time. |

### The Missing 4th Principle for Adaptive Intelligence
Literature on local learning limits (SoftHebb, Forward-Forward, PEPITA, Najarro & Risi's Hebbian meta-learning, Neural Cellular Automata, Predictive Coding, and Three-Factor BTSP) converges on one brutal truth:
> **Purely unsupervised 3-rule local self-organization creates structure, NOT task-directed behavior.** To achieve goal-directed learning without global backpropagation, a 4th local principle must supply **causal feedback**—and biology + physics offer three distinct strictly-local ways to supply it:
> 1. **Local Predictive Mismatch** (compare local sensory reality against local top-down/temporal expectation $\to$ `PredBoids-4`).
> 2. **Global Scalar Chemical Broadcast + Local Babbling & Eligibility** (one scalar valence/learning-progress hormone $M(t)$ gating local exploratory eligibility traces $\to$ `NeuroBoids-4`).
> 3. **Contrastive Wake-Sleep Local Goodness** (push local neuronal resonance up on coherent/positive reality and down on counterfactual/negative states $\to$ `ContrastBoids-4`).

---

## 7. Four Candidate Boids-Like Local Learning Algorithms to Test

We formalize four strictly local, `.backward()`-free, weight-transport-free learning rule families—each consisting of **3 or 4 simple predefined local neuron rules**—so we can test **both** standard point neurons (`RegularMLP`) and our stateful dendritic neurons (`DMCNv2`) under identical, frozen, pre-registered protocols:

### Algorithm 1: `Boids-3` (Pure Unsupervised Neural Boids — SoftHebb + Homeostasis)
*Zero labels, zero rewards, zero feedback weights, zero global error.*
- **Rule 1 (Cohesion):** Soft-WTA responsibility $p_i = \text{softmax}(\beta u_i)$ pulls active neuron weights toward presynaptic input: $\Delta w_i^+ = p_i (x - u_i w_i)$.
- **Rule 2 (Separation):** Mild anti-Hebbian repulsion pushes competing non-winning units slightly away from the winner's direction (or orthogonal lateral decorrelation), preventing feature collapse.
- **Rule 3 (Homeostasis):** Sliding threshold / bias $b_i \leftarrow b_i + \eta_h (\rho^* - \bar{p}_i)$ keeps every neuron participating near target sparsity $\rho^*$, and weight norm stays bounded ($\|w_i\|_2 \to 1$).
- **Evaluation:** Freeze the self-organized hidden representation and test (a) downstream linear separability and (b) unsupervised clustering/decorrelation, plus test whether it fails when task signal is low-variance!

### Algorithm 2: `PredBoids-4` (Local Predictive-Coding Boids)
*Zero global backprop, zero global weight solver; neurons interact strictly with immediate layer/temporal neighbors.*
- **Rule 1 (Local Prediction):** Each layer $l$ predicts the activity of layer $l-1$ (or next-step sensory state $\hat{x}_{t+1}$ in temporal tasks) via local generative weights $G_l$: $\hat{x}_{l-1} = G_l h_l$.
- **Rule 2 (Local Accommodation / Mismatch):** Local prediction error $e_{l-1} = x_{l-1} - \hat{x}_{l-1}$ drives iterative local state settling ($h_l \leftarrow h_l + \alpha_s (G_l^T e_{l-1} - \lambda h_l)$ or forward+local-error relaxation) and purely local synaptic update $\Delta G_l \propto e_{l-1} h_l^T$ (and bottom-up alignment $\Delta W_l \propto (h_l^* - h_l^{(0)}) x_{l-1}^T$).
- **Rule 3 (Separation):** Divisive lateral competition / sparsity penalty keeps latent causes disentangled ("explaining away").
- **Rule 4 (Homeostasis):** Local activity scaling and weight norm bounds maintain critical sensitivity.

### Algorithm 3: `NeuroBoids-4` (Developmental Baby-Loop: Babbling + Eligibility + Scalar Neuromodulator)
*Zero backprop, zero error vectors, zero feedback matrix $B_{fb}$. Only ONE scalar chemical signal $M(t) \in \mathbb{R}$ broadcast identically to every neuron!*
- **Rule 1 (Neural/Motor Babbling):** Each neuron perturbs its pre-activation locally: $\tilde{u}_i(t) = u_i(t) + \sigma_{\text{bab}} \xi_i(t)$, $\xi_i \sim \mathcal{N}(0,1)$.
- **Rule 2 (Local Eligibility Trace — BTSP analog):** Each synapse records which presynaptic inputs coincided with its own local exploratory perturbation: $e_{ij}(t) = \gamma_e e_{ij}(t-1) + \xi_i(t) \cdot \psi_j(t)$.
- **Rule 3 (Scalar Neuromodulator Gate — Dopamine + Learning Progress):** A single global scalar $M(t)$ (centered reward/outcome improvement $\Delta R(t)$ or surprise reduction $-\Delta \mathcal{L}(t)$, broadcast identically to all neurons) consolidates tagged synapses: $\Delta w_{ij} = \eta \cdot M(t) \cdot e_{ij}(t)$.
- **Rule 4 (Separation & Homeostasis):** Local divisive lateral inhibition + synaptic weight-norm homeostasis prevents drift and preserves exploration capacity.

### Algorithm 4: `ContrastBoids-4` (Wake-Sleep / Forward-Forward Contrastive Local Goodness)
*Zero backprop, zero weight transport, zero global error vectors; each layer learns purely from its own local goodness contrast between coherent ("Wake / Positive") and incoherent ("Sleep / Negative") states.*
- **Rule 1 (Local Goodness):** Each layer computes local neuronal resonance/goodness $g_l = \frac{1}{d_l} \sum_i y_{l,i}^2$ (for `DMCNv2`, active dendritic branch energy) against its local homeostatic threshold $\theta_l$.
- **Rule 2 (Wake vs. Sleep Contrast):** On coherent/positive pairs (input + matching label or true next sensory state), push goodness above $\theta_l$ via strictly local Hebbian update ($\Delta W_l^+ \propto \sigma(\theta_l - g_l^+) \cdot y_l^+ \psi_l^{+T}$); on counterfactual/negative pairs (mismatched label or shuffled/corrupted temporal transition), push goodness below $\theta_l$ via local anti-Hebbian update ($\Delta W_l^- \propto -\sigma(g_l^- - \theta_l) \cdot y_l^- \psi_l^{-T}$).
- **Rule 3 (Separation):** Local cosine/activity decorrelation across units in the same layer prevents all neurons from collapsing onto one goodness direction.
- **Rule 4 (Homeostasis):** Adaptive threshold $\theta_l$ tracks running balance of positive/negative goodness; layer-normalized outputs pass forward to the next layer so deeper layers must discover *new* relational structure rather than copying magnitude.

---

## 8. Falsifiable Hypotheses: Regular Point Neurons vs. `DMCNv2` Dendritic Neurons

Before writing a single line of experiment code, we state clear, falsifiable predictions to test across **both** neuron substrates:

1. **H1 (Limits of Pure `Boids-3`):** On structured multi-class perception (e.g., handwritten digits / noisy nonlinear manifolds), `Boids-3` will beat untrained random representations (linear probe), **but will fail** on low-variance or pure-relational tasks (nonlinear XOR / distractor-dominated tasks) because unsupervised variance $\neq$ task relevance.
2. **H2 (Dendritic Advantage Under Scalar Neuromodulation — `NeuroBoids-4`):** Scalar-modulated local learning suffers from gradient-estimation variance scaling with parameter count/depth. Because `DMCNv2` neurons possess active non-monotonic (`dCaAP`) and pairwise multiplicative dendrites, a compact `DMCNv2` layer should solve nonlinear tasks (like noisy XOR / delayed-cue sensorimotor control) under `NeuroBoids-4` **better or faster than a parameter-matched regular point-neuron layer**, while `NeuroBoids-4` will hit a clear capacity ceiling on high-dimensional classification for *both* substrates.
3. **H3 (Temporal & Embodied Advantage — `PredBoids-4` + `DMCNv2` Spines):** On continuous-time closed-loop / dynamical sequence prediction with sudden regime/gain shocks, `PredBoids-4` paired with `DMCNv2`'s oscillatory spine bank + causal RMS conditioning should substantially outperform `PredBoids-4` on memoryless regular point neurons—and ablating the spine bank or causal conditioning should collapse that advantage.
4. **H4 (Deep Multi-Layer Scaling — `ContrastBoids-4`):** On multi-layer nonlinear classification where `NeuroBoids-4` struggles with scalar variance and `Boids-3` ignores class boundaries, `ContrastBoids-4` should achieve strong multi-layer learning without backprop on both substrates, while honestly revealing whether `DMCNv2`'s non-monotonic dendritic derivatives help or hurt local goodness optimization compared to standard ReLU/tanh point neurons.

---

## 9. Retrieved Sources & References

*(All sources below were retrieved during this research session or verified directly in `docs/FOUNDATIONS_NEURO_BIO_PSYCH.md`.)*
- **Local Learning & Biologically Plausible Deep Learning Reviews (2023–2025):** Predictive Coding (Rao & Ballard; Millidge, Salvatori, Song, Bogacz — infinitesimal inference unification), Equilibrium Propagation (Scellier & Bengio), SoftHebb & Competitive Hebbian Learning (Krotov & Hopfield, 2019 PNAS; Journé et al., SoftHebb), Hinton's Forward-Forward (2022), PEPITA, Najarro & Risi (2020) Hebbian meta-learning, Neural Cellular Automata (NCAs), Behavioral Timescale Synaptic Plasticity (BTSP; Magee & Grienberger), Three-Factor Learning Rules (Gerstner et al., 2018).
- **Dendritic Computation & Local Credit Assignment:** Gidon et al. (2020) human L2/3 dCaAPs; Larkum (2013) apical coincidence; Poirazi et al. (2003); Sacramento, Ponte Costa, Bengio & Senn (2018) dendritic cortical microcircuits; Song, Millidge, Salvatori, Lukasiewicz, Xu & Bogacz (2024) prospective configuration.
- **Free Energy Principle & Self-Organizing Canonical Neural Networks:** Friston (2010); Isomura & Friston canonical neural networks and *in vitro* free-energy minimization; *DishBrain* closed-loop self-organization.
- **Self-Organized Criticality & Homeostasis:** Beggs & Plenz (2003) neuronal avalanches; Turrigiano (1998) multiplicative synaptic scaling; Bienenstock, Cooper & Munro (1982) BCM sliding threshold; E/I balance criticality reviews.
- **Developmental Psychology & Embodied Learning:** Esther Thelen (Dynamic Systems Theory); Linda Smith (embodied cognition); Alison Gopnik (active causal learning in infants); Pierre-Yves Oudeyer (intrinsic motivation & learning progress); Jean Piaget (assimilation, accommodation, sensorimotor stages); synaptic pruning, critical periods, and sleep consolidation literature; Michael Levin (multi-scale collective intelligence).
- **Meaning, Understanding & Intelligence:** Stevan Harnad (1990) Symbol Grounding Problem; Francisco Varela, Evan Thompson & Eleanor Rosch (enactivism); Alva Noë & Kevin O'Regan (sensorimotor contingencies); François Chollet (2019) *On the Measure of Intelligence* & ARC-AGI.
- **Consciousness Science:** COGITATE Consortium adversarial collaboration (*Nature*, 2025, Vol. 642) testing Global Neuronal Workspace Theory (Dehaene, Changeux, Baars) vs. Integrated Information Theory (Tononi, Koch); Victor Lamme (Recurrent Processing Theory); Anil Seth (Predictive Processing & commentary on COGITATE).
