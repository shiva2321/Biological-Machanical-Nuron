"""Pre-registered 4-task comparative benchmark for Boids-like local learning rules.

Tests four strictly local, backpropagation-free neuron rule families:
  1. `Boids-3`       (Pure unsupervised SoftHebb + Separation + Homeostasis)
  2. `PredBoids-4`   (Local predictive coding + Accommodation + Separation + Homeostasis)
  3. `NeuroBoids-4`  (Developmental baby-loop: Babbling + BTSP eligibility + single scalar M(t))
  4. `ContrastBoids-4` (Wake-Sleep / Forward-Forward contrastive local goodness)

Across BOTH neuron substrates:
  - Regular point neurons (`substrate="regular"`)
  - `DMCNv2` stateful dendritic neurons (`substrate="dmcn_v2"`)

Alongside mandatory null controls and strong baselines (GEMINI.md §§4-7).
Pre-registration: `results/boids_local_learning_v1/PREREG.md`.

Usage:
    python rpn/benchmarks/boids_local_learning_benchmark.py --mode tune
    python rpn/benchmarks/boids_local_learning_benchmark.py --mode test
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedShuffleSplit

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / ".integrity"))

from results_meta import build_meta, write_results  # type: ignore
from rpn.dmcn_v2.local_boids import (
    Boids3Learner,
    BoidsLocalConfig,
    ContrastBoids4Learner,
    LocalDeltaReadout,
    NeuroBoids4Learner,
    PredBoids4Learner,
)

EXP_ID = "boids_local_learning_v1"
RESULTS_DIR = REPO_ROOT / "results" / EXP_ID
TUNING_SEEDS = [100, 101, 102]
TEST_SEEDS = list(range(2000, 2020))

# Cache digits dataset once (read-only raw arrays; splitting/scaling is per-seed train-only)
_DIGITS = load_digits()
_DIGITS_X_RAW = (_DIGITS.data / 16.0).astype(np.float32)
_DIGITS_Y_RAW = _DIGITS.target.astype(np.int64)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def summarize(values: List[float]) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci95 = float(1.96 * sd / math.sqrt(n)) if n > 1 else 0.0
    return {
        "mean": mean,
        "sd": sd,
        "ci95": ci95,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": n,
        "values": [float(v) for v in arr],
    }


def make_onehot(y: torch.Tensor, n_classes: int, scale: float = 1.0) -> torch.Tensor:
    out = torch.zeros((y.shape[0], n_classes), device=y.device, dtype=torch.float32)
    out.scatter_(1, y.unsqueeze(1), float(scale))
    return out


# =============================================================================
# Frozen Hyperparameters (selected solely on TUNING_SEEDS via --mode tune)
# =============================================================================
DEFAULT_HPARAMS: Dict[str, Any] = {
    "task1_boids3_lr": 0.05,
    "task1_pred_lr": 0.04,
    "task1_neuro_lr": 0.08,
    "task1_neuro_sigma": 0.20,
    "task1_contrast_lr": 0.08,
    "task2_boids3_lr": 0.04,
    "task2_pred_lr": 0.03,
    "task2_neuro_lr": 0.03,
    "task2_neuro_sigma": 0.15,
    "task2_contrast_lr": 0.06,
    "task3_neuro_lr": 0.04,
    "task3_neuro_sigma": 0.25,
    "task3_pred_lr": 0.08,
    "task4_pred_lr": 0.06,
    "task4_neuro_lr": 0.02,
}


# =============================================================================
# TASK 1: Distractor-Corrupted Noisy XOR (8D: 2 signal + 6 high-variance noise)
# =============================================================================
def generate_task1_data(seed: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    n_train, n_test = 400, 200
    n_tot = n_train + n_test

    s0 = rng.choice([-1.0, 1.0], size=n_tot)
    s1 = rng.choice([-1.0, 1.0], size=n_tot)
    x0 = s0 + rng.normal(0.0, 0.25, size=n_tot)
    x1 = s1 + rng.normal(0.0, 0.25, size=n_tot)
    # 6 high-variance distractors (std=2.5 vs signal ~1.0 -> >6x variance!)
    dist = rng.normal(0.0, 2.5, size=(n_tot, 6))
    x_all = np.concatenate([x0[:, None], x1[:, None], dist], axis=1).astype(np.float32)
    y_all = ((s0 * s1) < 0.0).astype(np.int64)

    x_tr, y_tr = x_all[:n_train], y_all[:n_train]
    x_te, y_te = x_all[n_train:], y_all[n_train:]

    # Single global scalar RMS normalization fitted on train ONLY (preserves 6x distractor ratio!)
    rms = float(np.sqrt(np.mean(x_tr ** 2)) + 1e-6)
    x_tr = x_tr / rms
    x_te = x_te / rms
    return (
        torch.from_numpy(x_tr).to(device),
        torch.from_numpy(y_tr).to(device),
        torch.from_numpy(x_te).to(device),
        torch.from_numpy(y_te).to(device),
    )


def _train_local_readout_acc(
    h_tr: torch.Tensor,
    y_tr: torch.Tensor,
    h_te: torch.Tensor,
    y_te: torch.Tensor,
    n_classes: int,
    seed: int,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 0.08,
) -> float:
    ro = LocalDeltaReadout(h_tr.shape[1], n_classes, lr=lr, l2=1e-4, seed=seed + 77, device=h_tr.device)
    y_oh = make_onehot(y_tr, n_classes)
    gen = torch.Generator(device="cpu").manual_seed(seed + 131)
    n = h_tr.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(h_tr.device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            ro.local_step(h_tr[idx], y_oh[idx])
    preds = ro(h_te).argmax(dim=1)
    return float((preds == y_te).float().mean().item() * 100.0)


def _run_backprop_mlp(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    hidden_dims: List[int],
    n_classes: int,
    seed: int,
    epochs: int,
    batch_size: int = 64,
    lr: float = 5e-3,
) -> float:
    seed_all(seed)
    layers: List[nn.Module] = []
    d_prev = x_tr.shape[1]
    for h in hidden_dims:
        layers.append(nn.Linear(d_prev, h))
        layers.append(nn.Tanh())
        d_prev = h
    layers.append(nn.Linear(d_prev, n_classes))
    net = nn.Sequential(*layers).to(x_tr.device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator(device="cpu").manual_seed(seed + 501)
    n = x_tr.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(x_tr.device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            loss = loss_fn(net(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
    with torch.no_grad():
        preds = net(x_te).argmax(dim=1)
        return float((preds == y_te).float().mean().item() * 100.0)


def _run_contrast_boids_classification(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    hidden_dims: List[int],
    n_classes: int,
    cfg: BoidsLocalConfig,
    epochs: int,
    batch_size: int = 64,
    shuffle_labels: bool = False,
) -> float:
    """Wake-Sleep / Forward-Forward local goodness classification (zero readout solver)."""
    d_in = x_tr.shape[1]
    cue_scale = 1.5
    dims = [d_in + n_classes, *hidden_dims]
    model = ContrastBoids4Learner(dims, cfg, device=x_tr.device)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 881)
    n = x_tr.shape[0]

    y_use = y_tr.clone()
    if shuffle_labels:
        perm_lbl = torch.randperm(n, generator=gen).to(x_tr.device)
        y_use = y_use[perm_lbl]

    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(x_tr.device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = x_tr[idx]
            yb = y_use[idx]
            # Random wrong class strictly != yb
            offset = torch.randint(1, n_classes, (yb.shape[0],), generator=gen).to(x_tr.device)
            y_neg = (yb + offset) % n_classes
            x_pos = torch.cat([xb, make_onehot(yb, n_classes, scale=cue_scale)], dim=1)
            x_neg = torch.cat([xb, make_onehot(y_neg, n_classes, scale=cue_scale)], dim=1)
            model.wake_sleep_step(x_pos, x_neg)

    # Test time: NO true label given; score EVERY candidate class identically
    scores = []
    for c in range(n_classes):
        yc = torch.full((x_te.shape[0],), c, dtype=torch.long, device=x_te.device)
        xc = torch.cat([x_te, make_onehot(yc, n_classes, scale=cue_scale)], dim=1)
        scores.append(model.layer_goodness(xc))
    score_mat = torch.stack(scores, dim=1)  # (N_test, C)
    preds = score_mat.argmax(dim=1)
    return float((preds == y_te).float().mean().item() * 100.0)


def _run_neuro_boids_classification(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    hidden_dims: List[int],
    n_classes: int,
    cfg: BoidsLocalConfig,
    epochs: int,
    batch_size: int = 64,
) -> float:
    """Strictly scalar-modulated local babbling classification (1 scalar reward per sample)."""
    dims = [x_tr.shape[1], *hidden_dims, n_classes]
    model = NeuroBoids4Learner(dims, cfg, device=x_tr.device)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 911)
    n = x_tr.shape[0]

    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(x_tr.device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = x_tr[idx]
            yb = y_tr[idx]

            def score_fn(logits: torch.Tensor) -> torch.Tensor:
                # Strictly ONE scalar log-probability reward per sample
                logp = torch.log_softmax(logits, dim=1)
                return logp.gather(1, yb.unsqueeze(1)).squeeze(1)

            model.antithetic_scalar_batch_step(xb, score_fn)

    preds = model(x_te, stateless_eval=True).argmax(dim=1)
    return float((preds == y_te).float().mean().item() * 100.0)


def eval_task1_seed(
    seed: int,
    hp: Dict[str, Any],
    device: torch.device,
    include_controls: bool = True,
    only_methods: Optional[Set[str]] = None,
) -> Dict[str, float]:
    seed_all(seed)
    x_tr, y_tr, x_te, y_te = generate_task1_data(seed, device)
    epochs = 150
    h_dims = [24]
    out: Dict[str, float] = {}

    if include_controls:
        # Majority class
        maj = int(torch.bincount(y_tr).argmax().item())
        out["ctrl_majority"] = float((y_te == maj).float().mean().item() * 100.0)
        # Blind (zeroed inputs)
        out["ctrl_blind"] = _train_local_readout_acc(
            torch.zeros_like(x_tr), y_tr, torch.zeros_like(x_te), y_te, 2, seed
        )
        # Linear local readout (cannot solve XOR)
        out["ctrl_linear"] = _train_local_readout_acc(x_tr, y_tr, x_te, y_te, 2, seed)
        # Untrained random features + same readout (both substrates)
        for sub in ("regular", "dmcn_v2"):
            cfg_u = BoidsLocalConfig(substrate=sub, n_spine_scales=0, seed=seed)
            m_u = Boids3Learner([8, 24], cfg_u, device=device)
            out[f"ctrl_untrained_{sub}"] = _train_local_readout_acc(
                m_u(x_tr), y_tr, m_u(x_te), y_te, 2, seed
            )
        # Shuffled-label control on ContrastBoids-4
        cfg_shuf = BoidsLocalConfig(substrate="regular", lr=hp["task1_contrast_lr"], seed=seed)
        out["ctrl_shuffled_contrast"] = _run_contrast_boids_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 2, cfg_shuf, epochs=epochs, shuffle_labels=True
        )
        # Strong baseline: Backprop Adam MLP
        out["base_backprop_mlp"] = _run_backprop_mlp(x_tr, y_tr, x_te, y_te, h_dims, 2, seed, epochs=epochs)

    # All 4 Boids-like local algorithms x Both substrates
    gen_b = torch.Generator(device="cpu").manual_seed(seed + 401)
    for sub in ("regular", "dmcn_v2"):
        if only_methods is None or "boids3" in only_methods:
            cfg_b3 = BoidsLocalConfig(substrate=sub, n_spine_scales=0, lr=hp["task1_boids3_lr"], seed=seed)
            m_b3 = Boids3Learner([8, 24], cfg_b3, device=device)
            for _ in range(60):
                perm = torch.randperm(x_tr.shape[0], generator=gen_b).to(device)
                for i in range(0, x_tr.shape[0], 64):
                    m_b3.self_organize_step(x_tr[perm[i : i + 64]])
            out[f"boids3_{sub}"] = _train_local_readout_acc(m_b3(x_tr), y_tr, m_b3(x_te), y_te, 2, seed)

        if only_methods is None or "predboids4" in only_methods:
            cfg_p4 = BoidsLocalConfig(substrate=sub, n_spine_scales=0, lr=hp["task1_pred_lr"], pred_lr_gen=hp["task1_pred_lr"], seed=seed)
            m_p4 = PredBoids4Learner([8, 24], cfg_p4, device=device)
            for _ in range(60):
                perm = torch.randperm(x_tr.shape[0], generator=gen_b).to(device)
                for i in range(0, x_tr.shape[0], 64):
                    m_p4.local_predict_and_accommodate(x_tr[perm[i : i + 64]])
            out[f"predboids4_{sub}"] = _train_local_readout_acc(m_p4(x_tr), y_tr, m_p4(x_te), y_te, 2, seed)

        if only_methods is None or "neuroboids4" in only_methods:
            cfg_n4 = BoidsLocalConfig(
                substrate=sub, n_spine_scales=0, lr=hp["task1_neuro_lr"], babble_std=hp["task1_neuro_sigma"], seed=seed
            )
            out[f"neuroboids4_{sub}"] = _run_neuro_boids_classification(
                x_tr, y_tr, x_te, y_te, h_dims, 2, cfg_n4, epochs=epochs
            )

        if only_methods is None or "contrastboids4" in only_methods:
            cfg_c4 = BoidsLocalConfig(substrate=sub, n_spine_scales=0, lr=hp["task1_contrast_lr"], seed=seed)
            out[f"contrastboids4_{sub}"] = _run_contrast_boids_classification(
                x_tr, y_tr, x_te, y_te, h_dims, 2, cfg_c4, epochs=epochs
            )

    # Causal dendritic ablation on Task 1 NeuroBoids-4 (ablate dCaAP + multiplicative)
    if include_controls:
        cfg_abl = BoidsLocalConfig(
            substrate="dmcn_v2",
            n_spine_scales=0,
            lr=hp["task1_neuro_lr"],
            babble_std=hp["task1_neuro_sigma"],
            ablate_dcaap=True,
            ablate_multiplicative=True,
            seed=seed,
        )
        out["abl_neuroboids4_dmcn_no_active_dendrite"] = _run_neuro_boids_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 2, cfg_abl, epochs=epochs
        )
    return out


# =============================================================================
# TASK 2: Real 8x8 Handwritten Digits (10 Classes, 2-Layer Representation)
# =============================================================================
def generate_task2_data(seed: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, te_idx = next(sss.split(_DIGITS_X_RAW, _DIGITS_Y_RAW))
    x_tr = _DIGITS_X_RAW[tr_idx].copy()
    x_te = _DIGITS_X_RAW[te_idx].copy()
    mean_tr = x_tr.mean(axis=0, keepdims=True)
    x_tr -= mean_tr
    x_te -= mean_tr
    return (
        torch.from_numpy(x_tr).to(device),
        torch.from_numpy(_DIGITS_Y_RAW[tr_idx]).to(device),
        torch.from_numpy(x_te).to(device),
        torch.from_numpy(_DIGITS_Y_RAW[te_idx]).to(device),
    )


def eval_task2_seed(
    seed: int,
    hp: Dict[str, Any],
    device: torch.device,
    include_controls: bool = True,
    only_methods: Optional[Set[str]] = None,
) -> Dict[str, float]:
    seed_all(seed)
    x_tr, y_tr, x_te, y_te = generate_task2_data(seed, device)
    epochs = 40
    h_dims = [64, 32]
    out: Dict[str, float] = {}

    if include_controls:
        maj = int(torch.bincount(y_tr).argmax().item())
        out["ctrl_majority"] = float((y_te == maj).float().mean().item() * 100.0)
        out["ctrl_blind"] = _train_local_readout_acc(
            torch.zeros_like(x_tr), y_tr, torch.zeros_like(x_te), y_te, 10, seed, epochs=60
        )
        out["base_linear_delta"] = _train_local_readout_acc(x_tr, y_tr, x_te, y_te, 10, seed, epochs=60)
        for sub in ("regular", "dmcn_v2"):
            cfg_u = BoidsLocalConfig(substrate=sub, n_spine_scales=0, seed=seed)
            m_u = Boids3Learner([64, 64, 32], cfg_u, device=device)
            out[f"ctrl_untrained_{sub}"] = _train_local_readout_acc(
                m_u(x_tr), y_tr, m_u(x_te), y_te, 10, seed, epochs=60
            )
        cfg_shuf = BoidsLocalConfig(substrate="regular", lr=hp["task2_contrast_lr"], seed=seed)
        out["ctrl_shuffled_contrast"] = _run_contrast_boids_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 10, cfg_shuf, epochs=epochs, shuffle_labels=True
        )
        out["base_backprop_mlp"] = _run_backprop_mlp(
            x_tr, y_tr, x_te, y_te, h_dims, 10, seed, epochs=epochs, lr=3e-3
        )

    gen_b = torch.Generator(device="cpu").manual_seed(seed + 402)
    for sub in ("regular", "dmcn_v2"):
        if only_methods is None or "boids3" in only_methods:
            cfg_b3 = BoidsLocalConfig(substrate=sub, n_spine_scales=0, lr=hp["task2_boids3_lr"], seed=seed)
            m_b3 = Boids3Learner([64, 64, 32], cfg_b3, device=device)
            for _ in range(epochs):
                perm = torch.randperm(x_tr.shape[0], generator=gen_b).to(device)
                for i in range(0, x_tr.shape[0], 64):
                    m_b3.self_organize_step(x_tr[perm[i : i + 64]])
            out[f"boids3_{sub}"] = _train_local_readout_acc(m_b3(x_tr), y_tr, m_b3(x_te), y_te, 10, seed, epochs=60)

        if only_methods is None or "predboids4" in only_methods:
            cfg_p4 = BoidsLocalConfig(
                substrate=sub, n_spine_scales=0, lr=hp["task2_pred_lr"], pred_lr_gen=hp["task2_pred_lr"], seed=seed
            )
            m_p4 = PredBoids4Learner([64, 64, 32], cfg_p4, device=device)
            for _ in range(epochs):
                perm = torch.randperm(x_tr.shape[0], generator=gen_b).to(device)
                for i in range(0, x_tr.shape[0], 64):
                    m_p4.local_predict_and_accommodate(x_tr[perm[i : i + 64]])
            out[f"predboids4_{sub}"] = _train_local_readout_acc(m_p4(x_tr), y_tr, m_p4(x_te), y_te, 10, seed, epochs=60)

        if only_methods is None or "neuroboids4" in only_methods:
            cfg_n4 = BoidsLocalConfig(
                substrate=sub, n_spine_scales=0, lr=hp["task2_neuro_lr"], babble_std=hp["task2_neuro_sigma"], seed=seed
            )
            out[f"neuroboids4_{sub}"] = _run_neuro_boids_classification(
                x_tr, y_tr, x_te, y_te, h_dims, 10, cfg_n4, epochs=epochs
            )

        if only_methods is None or "contrastboids4" in only_methods:
            cfg_c4 = BoidsLocalConfig(substrate=sub, n_spine_scales=0, lr=hp["task2_contrast_lr"], seed=seed)
            out[f"contrastboids4_{sub}"] = _run_contrast_boids_classification(
                x_tr, y_tr, x_te, y_te, h_dims, 10, cfg_c4, epochs=epochs
            )
    return out


# =============================================================================
# TASK 3: Closed-Loop Embodied Delayed-Effect Sensorimotor Tracking + Polarity Shock
# =============================================================================
def _run_sensorimotor_episode(
    seed: int,
    step_fn: Callable[[int, np.ndarray, float], float],
    blind: bool = False,
) -> Dict[str, float]:
    """Run one frozen 400-step embodied sensorimotor episode with polarity flip at t=200."""
    rng = np.random.default_rng(seed + 3000)
    phi = float(rng.uniform(0.0, 2.0 * math.pi))
    p = 0.0
    v = 0.0
    act_hist = [0.0, 0.0]
    errs: List[float] = []
    prev_r = 0.0

    for t in range(400):
        g = 0.8 * math.sin(0.08 * t) + 0.4 * math.sin(0.19 * t + phi)
        obs = np.zeros(4, dtype=np.float32) if blind else np.array([g - p, v, act_hist[-1], g], dtype=np.float32)
        a = float(np.clip(step_fn(t, obs, prev_r), -1.0, 1.0))
        # 2-step actuator delay + unannounced polarity flip at t=200
        a_eff = act_hist[-2]
        sign_t = 1.0 if t < 200 else -1.0
        v = 0.75 * v + 0.35 * sign_t * a_eff
        p = float(np.clip(p + 0.25 * v, -2.5, 2.5))
        act_hist.append(a)

        g_next = 0.8 * math.sin(0.08 * (t + 1)) + 0.4 * math.sin(0.19 * (t + 1) + phi)
        abs_err = abs(g_next - p)
        errs.append(abs_err)
        prev_r = -abs_err

    arr = np.asarray(errs, dtype=np.float64)
    return {
        "pre_mae": float(arr[100:200].mean()),
        "post_mae": float(arr[280:400].mean()),
        "all_mae": float(arr.mean()),
    }


def eval_task3_seed(seed: int, hp: Dict[str, Any], device: torch.device, include_controls: bool = True) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    # Single-step online tasks run faster and cleaner on CPU (avoids tiny-tensor CUDA launch overhead)
    cpu = torch.device("cpu")
    res: Dict[str, Dict[str, float]] = {}

    if include_controls:
        # 1. Zero-action constant control
        res["ctrl_zero_action"] = _run_sensorimotor_episode(seed, lambda t, o, r: 0.0)
        # 2. Random policy
        rng_r = np.random.default_rng(seed + 3101)
        res["ctrl_random"] = _run_sensorimotor_episode(seed, lambda t, o, r: float(rng_r.uniform(-1.0, 1.0)))
        # 3. Fixed Proportional controller (good pre-shock, breaks on polarity flip!)
        res["ctrl_fixed_p"] = _run_sensorimotor_episode(seed, lambda t, o, r: float(np.clip(2.0 * o[0], -1.0, 1.0)))

        # 4. Pure Boids-3 unsupervised (no scalar reward / no forward action model)
        cfg_b3 = BoidsLocalConfig(substrate="dmcn_v2", n_spine_scales=4, lr=0.05, seed=seed)
        m_b3 = Boids3Learner([4, 16], cfg_b3, device=cpu)
        w_rand = torch.randn((1, 16), generator=torch.Generator().manual_seed(seed + 3109)) * 0.5

        def b3_step(t: int, o: np.ndarray, r: float) -> float:
            ot = torch.from_numpy(o)
            m_b3.self_organize_step(ot.unsqueeze(0), dt=1.0)
            h = m_b3(ot, stateless_eval=True)
            return float(torch.tanh((w_rand @ h)[0]).item())

        res["boids3_dmcn_v2"] = _run_sensorimotor_episode(seed, b3_step)

        # 5. Online Backprop REINFORCE MLP baseline (matched hidden width 16, scalar reward only)
        seed_all(seed + 3120)
        pg_net = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 1))
        pg_opt = torch.optim.Adam(pg_net.parameters(), lr=0.02)
        pg_rng = np.random.default_rng(seed + 3121)
        pg_state = {"logp_hist": [], "r_ema": -0.5}

        def pg_step(t: int, o: np.ndarray, r: float) -> float:
            if t > 0 and len(pg_state["logp_hist"]) > 0:
                adv = r - pg_state["r_ema"]
                pg_state["r_ema"] = 0.92 * pg_state["r_ema"] + 0.08 * r
                # Backprop over last 3 steps to bridge 2-step delay
                loss = 0.0
                for k, lp in enumerate(reversed(pg_state["logp_hist"][-3:])):
                    loss = loss - (0.7 ** k) * adv * lp
                pg_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pg_net.parameters(), 2.0)
                pg_opt.step()
                pg_state["logp_hist"] = []
            ot = torch.from_numpy(o).unsqueeze(0)
            mu = torch.tanh(pg_net(ot)[0, 0])
            eps = float(pg_rng.normal(0.0, 0.25))
            a_val = float(np.clip(mu.item() + eps, -1.0, 1.0))
            logp = -0.5 * ((a_val - mu) / 0.25) ** 2
            pg_state["logp_hist"].append(logp)
            return a_val

        res["base_online_reinforce_mlp"] = _run_sensorimotor_episode(seed, pg_step)

    # NeuroBoids-4 (Baby-loop: babbling + BTSP eligibility + single scalar comfort signal)
    for sub in ("regular", "dmcn_v2"):
        for blind_flag in ((True, False) if (include_controls and sub == "dmcn_v2") else (False,)):
            cfg_n = BoidsLocalConfig(
                substrate=sub,
                n_spine_scales=4 if sub == "dmcn_v2" else 0,
                lr=hp["task3_neuro_lr"],
                babble_std=hp["task3_neuro_sigma"],
                elig_decay=0.65,
                rpe_ema=0.12,
                seed=seed,
            )
            m_n = NeuroBoids4Learner([4, 16, 1], cfg_n, device=cpu)
            prev_r_box = [0.0]

            def neuro_step(t: int, o: np.ndarray, r: float, _m=m_n, _pr=prev_r_box) -> float:
                if t > 0:
                    # Strictly scalar comfort + comfort-progress (Oudeyer learning-progress analog)
                    scalar_m = r + 0.5 * (r - _pr[0])
                    _m.modulate_scalar(scalar_m, use_baseline=True)
                    _pr[0] = r
                ot = torch.from_numpy(o)
                out_a = _m.babble_step(ot, dt=1.0)
                return float(torch.tanh(out_a[0]).item())

            key = "ctrl_blind_neuroboids4" if blind_flag else f"neuroboids4_{sub}"
            res[key] = _run_sensorimotor_episode(seed, neuro_step, blind=blind_flag)

    # PredBoids-4 Active Inference (local forward sensorimotor predictor + minimize predicted |err|)
    cand_actions = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float32)
    for sub in ("regular", "dmcn_v2"):
        cfg_p = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=4 if sub == "dmcn_v2" else 0,
            lr=hp["task3_pred_lr"],
            pred_lr_gen=hp["task3_pred_lr"] * 1.5,
            pred_settle_steps=3,
            pred_settle_lr=0.25,
            seed=seed,
        )
        # Input: [obs(4), action(1)] -> predicts next [g-p, v] (2D)
        m_p = PredBoids4Learner([5, 16], cfg_p, pred_dim_0=2, device=cpu)
        rng_p = np.random.default_rng(seed + 3200 + (1 if sub == "dmcn_v2" else 0))
        prev_in: List[Optional[torch.Tensor]] = [None]

        def pred_step(t: int, o: np.ndarray, r: float, _m=m_p, _rng=rng_p, _prev=prev_in) -> float:
            ot = torch.from_numpy(o)
            # First accommodate local forward model from (prev_obs, prev_act) -> current [g-p, v]
            if _prev[0] is not None:
                target_2d = ot[:2].unsqueeze(0)
                _m.local_predict_and_accommodate(_prev[0].unsqueeze(0), target_next=target_2d, dt=1.0)

            # Active inference: evaluate candidate actions under local forward model
            best_a = 0.0
            best_cost = 1e9
            for a_c in cand_actions:
                x_cand = torch.cat([ot, a_c.unsqueeze(0)])
                pred_next = _m.predict_local_obs(x_cand, dt=1.0, stateless_eval=True)
                cost = float(abs(pred_next[0].item()))
                if cost < best_cost:
                    best_cost = cost
                    best_a = float(a_c.item())
            # Small motor babbling so model discovers polarity flips immediately
            a_chosen = float(np.clip(best_a + _rng.normal(0.0, 0.12), -1.0, 1.0))
            _prev[0] = torch.cat([ot, torch.tensor([a_chosen], dtype=torch.float32)])
            return a_chosen

        res[f"predboids4_activeinf_{sub}"] = _run_sensorimotor_episode(seed, pred_step)

    return res


# =============================================================================
# TASK 4: Non-Stationary Continuous Stream + 5x Gain & Frequency Shock
# =============================================================================
def generate_task4_stream(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 4000)
    phi1 = float(rng.uniform(0.0, 2.0 * math.pi))
    phi2 = float(rng.uniform(0.0, 2.0 * math.pi))
    t_steps = 601
    y = np.zeros(t_steps, dtype=np.float32)
    w1, w2 = 0.17, 0.43
    for t in range(t_steps):
        if t < 300:
            amp, f1, f2 = 1.0, w1, w2
        else:
            amp, f1, f2 = 5.0, 1.35 * w1, 0.75 * w2
        val = amp * (
            math.sin(f1 * t + phi1) + 0.5 * math.cos(f2 * t + phi2) + 0.25 * math.sin((f1 + f2) * t)
        )
        y[t] = float(val + rng.normal(0.0, 0.03 * amp))
    return y


def _nmse(preds: np.ndarray, trues: np.ndarray) -> float:
    var = float(np.var(trues))
    if var < 1e-12:
        return 1.0
    return float(np.mean((preds - trues) ** 2) / var)


def eval_task4_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    cpu = torch.device("cpu")
    y = generate_task4_stream(seed)
    y_curr = y[:-1]  # len 600
    y_next = y[1:]   # len 600
    pre_sl = slice(150, 300)
    post_sl = slice(360, 600)
    res: Dict[str, Dict[str, float]] = {}

    def score_preds(p_arr: np.ndarray) -> Dict[str, float]:
        return {
            "pre_nmse": _nmse(p_arr[pre_sl], y_next[pre_sl]),
            "post_nmse": _nmse(p_arr[post_sl], y_next[post_sl]),
        }

    if include_controls:
        res["ctrl_predict_zero"] = score_preds(np.zeros_like(y_next))
        res["ctrl_persistence"] = score_preds(y_curr)

        # Online Recursive AR(8) RLS baseline (strong classical time-series baseline!)
        k_taps = 8
        w_ar = np.zeros(k_taps + 1, dtype=np.float64)
        p_inv = np.eye(k_taps + 1, dtype=np.float64) * 10.0
        lam_f = 0.985  # exponential forgetting for non-stationary adaptation
        buf = np.zeros(k_taps, dtype=np.float64)
        ar_preds = np.zeros_like(y_next)
        for t in range(len(y_curr)):
            buf = np.roll(buf, 1)
            buf[0] = float(y_curr[t])
            phi = np.concatenate([buf, [1.0]])
            pred = float(w_ar @ phi)
            ar_preds[t] = float(np.clip(pred, -50.0, 50.0))
            err = float(y_next[t]) - pred
            k_gain = (p_inv @ phi) / (lam_f + float(phi @ p_inv @ phi))
            w_ar = w_ar + k_gain * err
            p_inv = (p_inv - np.outer(k_gain, phi @ p_inv)) / lam_f
        res["base_online_ar8_rls"] = score_preds(ar_preds)

    # PredBoids-4 on Regular vs DMCNv2 (+ causal ablations & shuffled-time control!)
    variants = [
        ("predboids4_regular", "regular", 0, False, False, False),
        ("predboids4_dmcn_v2", "dmcn_v2", 4, False, False, False),
    ]
    if include_controls:
        variants.extend(
            [
                ("abl_predboids4_dmcn_no_spines", "dmcn_v2", 4, True, False, False),
                ("abl_predboids4_dmcn_no_rms", "dmcn_v2", 4, False, True, False),
                ("ctrl_shuffled_time_dmcn_v2", "dmcn_v2", 4, False, False, True),
            ]
        )

    for name, sub, n_sp, abl_sp, abl_rms, shuf_time in variants:
        cfg_p = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=n_sp,
            lr=hp["task4_pred_lr"],
            pred_lr_gen=hp["task4_pred_lr"] * 1.5,
            pred_settle_steps=3,
            pred_settle_lr=0.25,
            ablate_spine_bank=abl_sp,
            ablate_sensory_conditioning=abl_rms,
            seed=seed,
        )
        m_p = PredBoids4Learner([1, 16], cfg_p, pred_dim_0=1, device=cpu)
        # Scale-adaptive online target normalization for causal predictive readout (uses causal RMS of input!)
        preds = np.zeros_like(y_next)
        y_src = y_curr.copy()
        if shuf_time:
            rng_s = np.random.default_rng(seed + 4555)
            rng_s.shuffle(y_src)
        e_rms = 1.0
        for t in range(len(y_curr)):
            xt = torch.tensor([float(y_src[t])], dtype=torch.float32)
            # Causal prediction BEFORE seeing y_next[t]
            raw_pred = float(m_p.predict_local_obs(xt, dt=1.0, stateless_eval=True)[0].item())
            # For DMCNv2 with causal RMS, rescale normalized prediction by causal RMS envelope
            if sub == "dmcn_v2" and (not abl_rms):
                e_rms = max(0.95 * e_rms, float(y_src[t]) ** 2)
                s_env = math.sqrt(e_rms + 1e-6)
                preds[t] = float(np.clip(raw_pred * s_env, -50.0, 50.0))
                targ_norm = float(y_next[t]) / s_env
            else:
                preds[t] = float(np.clip(raw_pred, -50.0, 50.0))
                targ_norm = float(y_next[t])
            m_p.local_predict_and_accommodate(
                xt.unsqueeze(0), target_next=torch.tensor([[targ_norm]], dtype=torch.float32), dt=1.0
            )
        res[name] = score_preds(preds)

    # NeuroBoids-4 on Regular vs DMCNv2 (scalar surprise signal only!)
    for sub in ("regular", "dmcn_v2"):
        cfg_n = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=4 if sub == "dmcn_v2" else 0,
            lr=hp["task4_neuro_lr"],
            babble_std=0.15,
            elig_decay=0.5,
            rpe_ema=0.1,
            seed=seed,
        )
        m_n = NeuroBoids4Learner([1, 16, 1], cfg_n, device=cpu)
        preds = np.zeros_like(y_next)
        e_rms = 1.0
        for t in range(len(y_curr)):
            xt = torch.tensor([float(y_curr[t])], dtype=torch.float32)
            raw_p = float(m_n.babble_step(xt, dt=1.0)[0].item())
            if sub == "dmcn_v2":
                e_rms = max(0.95 * e_rms, float(y_curr[t]) ** 2)
                s_env = math.sqrt(e_rms + 1e-6)
                pred_v = float(np.clip(raw_p * s_env, -50.0, 50.0))
                err_norm = abs(float(y_next[t]) / s_env - raw_p)
            else:
                pred_v = float(np.clip(raw_p, -50.0, 50.0))
                err_norm = abs(float(y_next[t]) - pred_v)
            preds[t] = pred_v
            m_n.modulate_scalar(-err_norm, use_baseline=True)
        res[f"neuroboids4_{sub}"] = score_preds(preds)

    return res


def _worker_run_one_seed(args: Tuple[int, Dict[str, Any]]) -> Tuple[int, Dict[str, float], Dict[str, float], Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    seed, hp = args
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    r1 = eval_task1_seed(seed, hp, cpu, include_controls=True)
    r2 = eval_task2_seed(seed, hp, cpu, include_controls=True)
    r3 = eval_task3_seed(seed, hp, cpu, include_controls=True)
    r4 = eval_task4_seed(seed, hp, include_controls=True)
    return seed, r1, r2, r3, r4


# =============================================================================
# Validation Tuning (strictly on TUNING_SEEDS = [100, 101, 102])
# =============================================================================
def run_tuning(device: torch.device) -> Dict[str, Any]:
    """Tune within pre-registered budget (<= 4 configs per algorithm family) on validation seeds."""
    tuning_log: Dict[str, Any] = {"tuning_seeds": TUNING_SEEDS, "trials": []}
    best_hp = dict(DEFAULT_HPARAMS)
    t_start = time.perf_counter()

    # 1. Tune Task 1 NeuroBoids-4 & ContrastBoids-4 (<= 4 configs each)
    t1_neuro_grid = [(0.05, 0.15), (0.08, 0.20), (0.12, 0.25), (0.04, 0.25)]
    best_s = -1e9
    for lr, sig in t1_neuro_grid:
        hp_try = dict(best_hp, task1_neuro_lr=lr, task1_neuro_sigma=sig)
        vals = []
        for s in TUNING_SEEDS:
            r = eval_task1_seed(s, hp_try, device, include_controls=False, only_methods={"neuroboids4"})
            vals.append(0.5 * (r["neuroboids4_regular"] + r["neuroboids4_dmcn_v2"]))
        sc = float(np.mean(vals))
        tuning_log["trials"].append({"task": "task1_neuro", "lr": lr, "sigma": sig, "val_mean_acc": sc})
        if sc > best_s:
            best_s = sc
            best_hp["task1_neuro_lr"] = lr
            best_hp["task1_neuro_sigma"] = sig
    print(f"[TUNE] Task1 Neuro done ({time.perf_counter()-t_start:.1f}s), best={best_s:.2f}%", flush=True)

    t1_con_grid = [0.04, 0.08, 0.12, 0.16]
    best_s = -1e9
    for lr in t1_con_grid:
        hp_try = dict(best_hp, task1_contrast_lr=lr)
        vals = []
        for s in TUNING_SEEDS:
            r = eval_task1_seed(s, hp_try, device, include_controls=False, only_methods={"contrastboids4"})
            vals.append(0.5 * (r["contrastboids4_regular"] + r["contrastboids4_dmcn_v2"]))
        sc = float(np.mean(vals))
        tuning_log["trials"].append({"task": "task1_contrast", "lr": lr, "val_mean_acc": sc})
        if sc > best_s:
            best_s = sc
            best_hp["task1_contrast_lr"] = lr
    print(f"[TUNE] Task1 Contrast done ({time.perf_counter()-t_start:.1f}s), best={best_s:.2f}%", flush=True)

    # 2. Tune Task 2 ContrastBoids-4 (<= 4 configs)
    t2_con_grid = [0.03, 0.06, 0.10, 0.15]
    best_s = -1e9
    for lr in t2_con_grid:
        hp_try = dict(best_hp, task2_contrast_lr=lr)
        vals = []
        for s in TUNING_SEEDS:
            r = eval_task2_seed(s, hp_try, device, include_controls=False, only_methods={"contrastboids4"})
            vals.append(0.5 * (r["contrastboids4_regular"] + r["contrastboids4_dmcn_v2"]))
        sc = float(np.mean(vals))
        tuning_log["trials"].append({"task": "task2_contrast", "lr": lr, "val_mean_acc": sc})
        if sc > best_s:
            best_s = sc
            best_hp["task2_contrast_lr"] = lr
    print(f"[TUNE] Task2 Contrast done ({time.perf_counter()-t_start:.1f}s), best={best_s:.2f}%", flush=True)

    # 3. Tune Task 3 NeuroBoids-4 & PredBoids-4 (<= 4 configs each)
    t3_neuro_grid = [(0.02, 0.20), (0.04, 0.25), (0.06, 0.30), (0.08, 0.25)]
    best_err = 1e9
    for lr, sig in t3_neuro_grid:
        hp_try = dict(best_hp, task3_neuro_lr=lr, task3_neuro_sigma=sig)
        vals = []
        for s in TUNING_SEEDS:
            r = eval_task3_seed(s, hp_try, device, include_controls=False)
            vals.append(0.5 * (r["neuroboids4_regular"]["post_mae"] + r["neuroboids4_dmcn_v2"]["post_mae"]))
        sc = float(np.mean(vals))
        tuning_log["trials"].append({"task": "task3_neuro", "lr": lr, "sigma": sig, "val_post_mae": sc})
        if sc < best_err:
            best_err = sc
            best_hp["task3_neuro_lr"] = lr
            best_hp["task3_neuro_sigma"] = sig
    print(f"[TUNE] Task3 Neuro done ({time.perf_counter()-t_start:.1f}s), best_post_mae={best_err:.3f}", flush=True)

    t3_pred_grid = [0.04, 0.08, 0.12, 0.18]
    best_err = 1e9
    for lr in t3_pred_grid:
        hp_try = dict(best_hp, task3_pred_lr=lr)
        vals = []
        for s in TUNING_SEEDS:
            r = eval_task3_seed(s, hp_try, device, include_controls=False)
            vals.append(0.5 * (r["predboids4_activeinf_regular"]["post_mae"] + r["predboids4_activeinf_dmcn_v2"]["post_mae"]))
        sc = float(np.mean(vals))
        tuning_log["trials"].append({"task": "task3_pred", "lr": lr, "val_post_mae": sc})
        if sc < best_err:
            best_err = sc
            best_hp["task3_pred_lr"] = lr
    print(f"[TUNE] Task3 Pred done ({time.perf_counter()-t_start:.1f}s), best_post_mae={best_err:.3f}", flush=True)

    # 4. Tune Task 4 PredBoids-4 (<= 4 configs)
    t4_pred_grid = [0.03, 0.06, 0.10, 0.15]
    best_err = 1e9
    for lr in t4_pred_grid:
        hp_try = dict(best_hp, task4_pred_lr=lr)
        vals = []
        for s in TUNING_SEEDS:
            r = eval_task4_seed(s, hp_try, include_controls=False)
            vals.append(r["predboids4_dmcn_v2"]["post_nmse"])
        sc = float(np.mean(vals))
        tuning_log["trials"].append({"task": "task4_pred", "lr": lr, "val_post_nmse": sc})
        if sc < best_err:
            best_err = sc
            best_hp["task4_pred_lr"] = lr
    print(f"[TUNE] Task4 Pred done ({time.perf_counter()-t_start:.1f}s), best_post_nmse={best_err:.4f}", flush=True)

    tuning_log["selected_hparams"] = best_hp
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta_tune = build_meta(
        exp_id=EXP_ID,
        seeds=TEST_SEEDS,
        tuning_seeds=TUNING_SEEDS,
        config={"purpose": "validation_tuning", "selected_hparams": best_hp},
        repo_root=REPO_ROOT,
    )
    write_results(RESULTS_DIR / "tuning_log.json", tuning_log, meta_tune)
    print(f"[TUNE] Saved {len(tuning_log['trials'])} trials to {RESULTS_DIR / 'tuning_log.json'}", flush=True)
    print("[TUNE] Selected hparams:", json.dumps(best_hp, indent=2), flush=True)
    return best_hp


# =============================================================================
# Frozen 20-Seed Held-Out Test Run
# =============================================================================
def run_frozen_test(device: torch.device, workers: int = 4) -> None:
    t0 = time.perf_counter()
    tune_file = RESULTS_DIR / "tuning_log.json"
    if tune_file.exists():
        hp = json.loads(tune_file.read_text(encoding="utf-8"))["selected_hparams"]
    else:
        hp = dict(DEFAULT_HPARAMS)

    t1_per_seed: Dict[str, List[float]] = {}
    t2_per_seed: Dict[str, List[float]] = {}
    t3_per_seed: Dict[str, Dict[str, List[float]]] = {}
    t4_per_seed: Dict[str, Dict[str, List[float]]] = {}

    if device.type == "cpu" and workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            results_ordered = list(ex.map(_worker_run_one_seed, [(s, hp) for s in TEST_SEEDS]))
        for idx, (s, r1, r2, r3, r4) in enumerate(results_ordered):
            for k, v in r1.items():
                t1_per_seed.setdefault(k, []).append(v)
            for k, v in r2.items():
                t2_per_seed.setdefault(k, []).append(v)
            for k, d in r3.items():
                t3_per_seed.setdefault(k, {"pre_mae": [], "post_mae": [], "all_mae": []})
                for m, v in d.items():
                    t3_per_seed[k][m].append(v)
            for k, d in r4.items():
                t4_per_seed.setdefault(k, {"pre_nmse": [], "post_nmse": []})
                for m, v in d.items():
                    t4_per_seed[k][m].append(v)
        print(f"[TEST] Completed all {len(TEST_SEEDS)} seeds on {workers} CPU workers ({time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        for idx, s in enumerate(TEST_SEEDS):
            r1 = eval_task1_seed(s, hp, device, include_controls=True)
            for k, v in r1.items():
                t1_per_seed.setdefault(k, []).append(v)

            r2 = eval_task2_seed(s, hp, device, include_controls=True)
            for k, v in r2.items():
                t2_per_seed.setdefault(k, []).append(v)

            r3 = eval_task3_seed(s, hp, device, include_controls=True)
            for k, d in r3.items():
                t3_per_seed.setdefault(k, {"pre_mae": [], "post_mae": [], "all_mae": []})
                for m, v in d.items():
                    t3_per_seed[k][m].append(v)

            r4 = eval_task4_seed(s, hp, include_controls=True)
            for k, d in r4.items():
                t4_per_seed.setdefault(k, {"pre_nmse": [], "post_nmse": []})
                for m, v in d.items():
                    t4_per_seed[k][m].append(v)

            if (idx + 1) % 5 == 0 or idx == 0:
                print(f"[TEST] Completed {idx + 1}/{len(TEST_SEEDS)} seeds ({time.perf_counter() - t0:.1f}s)", flush=True)

    payload: Dict[str, Any] = {
        "device": str(device),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "selected_hparams": hp,
        "task1_distractor_xor_acc_pct": {k: summarize(v) for k, v in sorted(t1_per_seed.items())},
        "task2_digits_10class_acc_pct": {k: summarize(v) for k, v in sorted(t2_per_seed.items())},
        "task3_embodied_sensorimotor_mae": {
            k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(t3_per_seed.items())
        },
        "task4_nonstationary_stream_nmse": {
            k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(t4_per_seed.items())
        },
    }

    meta = build_meta(
        exp_id=EXP_ID,
        seeds=TEST_SEEDS,
        tuning_seeds=TUNING_SEEDS,
        config={"hparams": hp, "device": str(device)},
        repo_root=REPO_ROOT,
    )
    out_path = write_results(RESULTS_DIR / "results.json", payload, meta)
    print(f"\n[TEST] Wrote compliant 20-seed results to {out_path} in {payload['elapsed_sec']}s\n")

    # Print clean summary tables strictly from computed payload
    print("=== TASK 1: Distractor Noisy XOR (Test Acc %, higher better) ===")
    for k, s in payload["task1_distractor_xor_acc_pct"].items():
        print(f"  {k:44s}: {s['mean']:6.2f}% +/- {s['ci95']:5.2f}%  [min {s['min']:5.1f}, max {s['max']:5.1f}]")

    print("\n=== TASK 2: Real 8x8 Handwritten Digits 10-Class (Test Acc %, higher better) ===")
    for k, s in payload["task2_digits_10class_acc_pct"].items():
        print(f"  {k:44s}: {s['mean']:6.2f}% +/- {s['ci95']:5.2f}%  [min {s['min']:5.1f}, max {s['max']:5.1f}]")

    print("\n=== TASK 3: Embodied Delayed Sensorimotor + Polarity Flip (MAE, lower better) ===")
    for k, d in payload["task3_embodied_sensorimotor_mae"].items():
        pre, post = d["pre_mae"], d["post_mae"]
        print(f"  {k:44s}: pre {pre['mean']:.3f} +/- {pre['ci95']:.3f} | post-flip {post['mean']:.3f} +/- {post['ci95']:.3f}")

    print("\n=== TASK 4: Non-Stationary Stream + Gain Shock (NMSE, lower better) ===")
    for k, d in payload["task4_nonstationary_stream_nmse"].items():
        pre, post = d["pre_nmse"], d["post_nmse"]
        print(f"  {k:44s}: pre {pre['mean']:.4f} +/- {pre['ci95']:.4f} | post-shock {post['mean']:.4f} +/- {post['ci95']:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["tune", "test", "both"], default="both")
    ap.add_argument("--cpu", action="store_true", help="Force CPU execution")
    ap.add_argument("--workers", type=int, default=4, help="CPU worker processes for --mode test")
    args = ap.parse_args()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print(f"[ENV] Using device: {device}", flush=True)
    if args.mode in ("tune", "both"):
        run_tuning(device)
    if args.mode in ("test", "both"):
        run_frozen_test(device, workers=args.workers)


if __name__ == "__main__":
    main()
