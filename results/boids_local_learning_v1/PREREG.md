# Pre-registration: boids_local_learning_v1

Written BEFORE any run. Changing anything below after seeing results = a NEW experiment ID (GEMINI.md section 2.2).

- **Claim (one sentence):** Predefined strictly local, backpropagation-free neuron rule families (`Boids-3`, `PredBoids-4`, `NeuroBoids-4`, `ContrastBoids-4`) exhibit distinct, predictable strengths and failure modes across relational credit assignment, visual representation learning, closed-loop embodied sensorimotor adaptation, and non-stationary temporal prediction—and comparing them across **Regular Point Neurons** vs. **`DMCNv2` Stateful Dendritic Neurons** reveals where active dendrites and oscillatory spines amplify or destabilize strictly local self-organization.
- **Headline task metrics (and direction):**
  1. **Task 1 (Distractor Noisy XOR):** Held-out test classification accuracy (`%`, higher is better).
  2. **Task 2 (Real `sklearn.datasets.load_digits` 8x8 Handwritten Digits, 10 classes):** Held-out test classification accuracy (`%`, higher is better).
  3. **Task 3 (Embodied Delayed-Effect 1D Sensorimotor Tracking + Mid-Episode Polarity Shock):** Post-shock held-out tracking MAE (`lower is better`) and overall episode MAE (`lower is better`).
  4. **Task 4 (Non-Stationary Continuous Multi-Frequency Stream + 5x Gain Shock):** Online causal post-shock Normalized MSE (`NMSE = MSE / Var(y)`, `lower is better`).
- **Falsifiers (results that would refute specific theoretical hypotheses):**
  - **H1 (`Boids-3` task-agnostic limit vs. perceptual utility):** Refuted if `Boids-3` solves Task 1 (Distractor XOR > 70% without labels) OR fails to beat Untrained Random features by >= +2.0 pp on Task 2 (Digits) under the identical local readout.
  - **H2 (`NeuroBoids-4` dendritic advantage under scalar neuromodulation):** Refuted if `NeuroBoids-4 + DMCNv2` fails to beat `NeuroBoids-4 + Regular` on Task 1 (Distractor XOR) by >= +5.0 pp OR fails to reach >= 75% accuracy on Task 1.
  - **H3 (`PredBoids-4` + `DMCNv2` temporal/shock advantage):** Refuted if `PredBoids-4 + DMCNv2` fails to beat `PredBoids-4 + Regular` AND fails to beat the Persistence baseline (`NMSE < 0.50`) post-shock on Task 4, OR if ablating `DMCNv2`'s spine bank / sensory conditioning does not worsen Task 4 post-shock NMSE.
  - **H4 (Multi-layer scaling via `ContrastBoids-4`):** Refuted if `ContrastBoids-4` fails to reach >= 80% accuracy on Task 2 (Digits, 10 classes, zero backprop, zero global readout solver).
  - **H5 (Closed-loop Baby-Loop Accommodation on Task 3):** Refuted if neither `NeuroBoids-4` nor `PredBoids-4` achieves post-shock tracking MAE < 0.45 (beating Blind, Random, Zero-Action, and Fixed P-Controller controls after the polarity flip).

## Frozen protocol
- **Data / environment / constants:**
  - **Task 1 (Distractor Noisy XOR):** $N_{\text{train}} = 400$, $N_{\text{test}} = 200$, $d = 8$. Informative features $x_0, x_1 \sim \mathcal{N}(\pm 1, 0.25^2)$ (sign uniform, label $y = \mathbb{I}[x_0 x_1 < 0]$); distractor features $x_{2..7} \sim \mathcal{N}(0, 2.5^2)$ (independent of label). Input channels are standardized using train-split global scalar RMS (preserving relative 6x distractor-to-signal variance ratio!).
  - **Task 2 (`load_digits` 10-class Vision):** 1,797 real 8x8 grayscale images ($d = 64$, 10 classes). Stratified 80/20 train/test split per seed ($N_{\text{train}} = 1437$, $N_{\text{test}} = 360$). Pixel intensities scaled to `[0, 1]` and centered using train-split mean only.
  - **Task 3 (Embodied Delayed-Effect 1D Sensorimotor Loop + Polarity Shock):** Episode length $T = 400$ steps (`dt = 0.1`). Smooth moving target $g_t = 0.8 \sin(0.08 t) + 0.4 \sin(0.19 t + \phi)$ with per-seed random phase $\phi$. Agent state $(p_t, v_t)$ obeys $v_{t+1} = 0.75 v_t + 0.35 \cdot s(t) \cdot \text{clip}(a_{t-2}, -1, 1)$, $p_{t+1} = \text{clip}(p_t + 0.25 v_{t+1}, -2.5, 2.5)$, with 2-step actuator delay and **unannounced polarity flip** $s(t) = +1$ for $t < 200$, $s(t) = -1$ for $t \ge 200$. Local observation $o_t = [g_t - p_t, v_t, a_{t-1}, g_t] \in \mathbb{R}^4$. Scalar comfort signal $r_t = -|g_t - p_t|$. Evaluated on pre-shock ($t \in [100, 200)$) and post-shock recovery ($t \in [280, 400)$) MAE.
  - **Task 4 (Non-Stationary Continuous Stream + 5x Gain Shock):** Length $T = 600$ steps. Multi-frequency nonlinear oscillator signal $y_t = A(t) [\sin(\omega_1 t + \phi_1) + 0.5 \cos(\omega_2 t + \phi_2) + 0.25 \sin((\omega_1+\omega_2) t)]$ with noise $\sigma = 0.03$. At $t = 300$, an unannounced regime + gain shock multiplies amplitude $A(t): 1.0 \to 5.0$ and shifts frequencies $(\omega_1, \omega_2) \to (1.35\omega_1, 0.75\omega_2)$. Strictly causal 1-step-ahead online prediction $\hat{y}_{t+1}$ from $y_t$ only; evaluated on pre-shock ($t \in [150, 300)$) and post-shock ($t \in [360, 600)$) NMSE (`MSE / Var(y)`).
- **Inputs / sensors / features (and which are oracles):**
  - No label-conditioned stimuli.
  - Declared protocol detail for `ContrastBoids-4` (Forward-Forward, Hinton 2022): during training, positive passes concatenate input $x$ with true one-hot class cue $c_{\text{true}}$; negative passes concatenate $x$ with a random wrong one-hot class cue $c_{\text{wrong}} \neq c_{\text{true}}$. At test time, NO label is given: every candidate class $c \in \{0..C-1\}$ is evaluated identically and prediction is $\arg\max_c \text{goodness}(x, c)$.
  - No other oracles; Task 3 provides only scalar comfort $r_t = -|g_t - p_t|$ (no oracle target action!).
- **Training budgets (frozen before test run):**
  - Task 1: Hidden width `24` (compact single hidden layer `[8, 24]` + readout or `[8+2, 24]` for ContrastBoids), 150 epochs, batch size 64.
  - Task 2: 2-layer architecture `[64, 64, 32]` (or `[64+10, 64, 32]` for ContrastBoids), 40 epochs, batch size 64.
  - Task 3: Strictly online single episode ($T = 400$ steps, zero offline pretraining, zero replay buffer!), hidden width `16`.
  - Task 4: Strictly online single stream ($T = 600$ steps, zero offline pretraining), hidden width `16`.
- **Seeds:**
  - Tuning / validation seeds: `[100, 101, 102]` (3 seeds, disjoint from test).
  - Held-out test seeds: `[2000, 2001, ..., 2019]` (20 independent seeds).

## Controls and baselines (run BEFORE the headline)
- **Null controls:**
  - Task 1: Untrained Random + LocalDeltaReadout, Blind (zeroed inputs), Shuffled-Label control, Majority class, Linear LocalDeltaReadout (cannot solve XOR).
  - Task 2: Untrained Random (`Regular` & `DMCNv2`) + identical `LocalDeltaReadout`, Blind (zeroed images), Shuffled-Label `ContrastBoids-4`, Majority class.
  - Task 3: Untrained Random policy, Zero-Action constant policy, Blind agent (zeroed sensors), Fixed Hand-Written Proportional (P) Controller (succeeds pre-shock, fails post-polarity-flip!).
  - Task 4: Persistence baseline ($\hat{y}_{t+1} = y_t$), Predict-Zero baseline (`NMSE = 1.0`), Shuffled-Time control, `DMCNv2` Ablations (`ablate_spine_bank`, `ablate_sensory_conditioning`).
- **Strong baselines:**
  - Task 1 & Task 2: Standard Backpropagation Adam MLP (matched widths, epochs, batch size) + Linear Logistic/Delta classifier.
  - Task 3: Online Backprop REINFORCE / Policy-Gradient MLP baseline (matched hidden width, online scalar reward only).
  - Task 4: Online Causal Ridge / Recursive AR(8) tapped-delay predictor.

## Tuning budget
- Maximum **4 hyperparameter configurations** per algorithm family on validation seeds `[100, 101, 102]` only.
- All tried validation configs and scores logged to `results/boids_local_learning_v1/tuning_log.json`.

## Reporting
- Results file with run metadata: `results/boids_local_learning_v1/results.json` (written via `.integrity/results_meta.py`).
- All positive, negative, and null-control results reported with mean, SD, 95% CI, min, and max across all 20 held-out test seeds.
