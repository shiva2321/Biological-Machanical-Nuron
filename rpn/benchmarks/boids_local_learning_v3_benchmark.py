"""Pre-registered v3 learning-algorithm benchmark evaluating `BioBoids-v3`.

Focused strictly on advancing the backpropagation-free local training algorithm
(zero edits to neuron architecture), tested identically on both:
  - Regular point neurons (`substrate="regular"`)
  - `DMCNv2` stateful dendritic neurons (`substrate="dmcn_v2"`)

Evaluates 3 targeted algorithmic upgrades directly fixing v2 failure modes:
  1. Per-synapse Local Metaplasticity (CaMKII momentum + homeostatic RMS scaling)
  2. Decoupled Phasic Noradrenaline Network-Reset Reflex (1D & 2D inversion + shock)
  3. Boundary-Free Local Mushroom-Spine Synaptic Consolidation (continual learning)

Pre-registration: `results/boids_local_learning_v3/PREREG.md`.

Usage:
    python -u rpn/benchmarks/boids_local_learning_v3_benchmark.py --mode both --workers 6
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedShuffleSplit

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / ".integrity"))

from results_meta import build_meta, write_results  # type: ignore
from rpn.benchmarks.boids_local_learning_benchmark import (
    _DIGITS_X_RAW,
    _DIGITS_Y_RAW,
    TEST_SEEDS,
    TUNING_SEEDS,
    _nmse,
    _run_backprop_mlp,
    _train_local_readout_acc,
    generate_task1_data,
    generate_task2_data,
    generate_task4_stream,
    seed_all,
    summarize,
)
from rpn.benchmarks.boids_local_learning_v2_benchmark import (
    _run_damped_embodied_episode,
    _run_hybrid5_classification,
)
from rpn.dmcn_v2.local_boids import (
    BioBoidsV3Learner,
    BoidsLocalConfig,
)

EXP_ID = "boids_local_learning_v3"
RESULTS_DIR = REPO_ROOT / "results" / EXP_ID

DEFAULT_V3_HPARAMS: Dict[str, Any] = {
    "taskA_lr": 0.015,
    "taskA_sigma": 0.25,
    "taskB_lr": 0.008,
    "taskB_sigma": 0.16,
    "taskC1_lr": 0.05,
    "taskC1_rebabble": 16,
    "taskC2_lr": 0.05,
    "taskC2_rebabble": 20,
    "taskD_lr": 0.09,
    "taskE_lr": 0.012,
    "taskE_stiffness": 4.0,
    "taskE_anchor_pull": 0.03,
}


def _run_v3_classification(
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
    dims = [x_tr.shape[1], *hidden_dims, n_classes]
    model = BioBoidsV3Learner(dims, cfg, is_classifier=True, device=x_tr.device)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 931)
    n = x_tr.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(x_tr.device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = x_tr[idx]
            yb = y_tr[idx]

            def score_fn(logits: torch.Tensor) -> torch.Tensor:
                logp = torch.log_softmax(logits, dim=1)
                return logp.gather(1, yb.unsqueeze(1)).squeeze(1)

            model.local_batch_step(xb, score_fn)

    preds = model(x_te, stateless_eval=True).argmax(dim=1)
    return float((preds == y_te).float().mean().item() * 100.0)


# =============================================================================
# TASK A: Distractor Noisy XOR (identical to v1/v2)
# =============================================================================
def eval_v3_taskA_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, float]:
    seed_all(seed)
    cpu = torch.device("cpu")
    x_tr, y_tr, x_te, y_te = generate_task1_data(seed, cpu)
    epochs = 150
    h_dims = [24]
    out: Dict[str, float] = {}

    if include_controls:
        maj = int(torch.bincount(y_tr).argmax().item())
        out["ctrl_majority"] = float((y_te == maj).float().mean().item() * 100.0)
        out["ctrl_blind"] = _train_local_readout_acc(
            torch.zeros_like(x_tr), y_tr, torch.zeros_like(x_te), y_te, 2, seed
        )
        out["base_backprop_mlp"] = _run_backprop_mlp(x_tr, y_tr, x_te, y_te, h_dims, 2, seed, epochs=epochs)
        cfg_v2 = BoidsLocalConfig(
            substrate="dmcn_v2", n_spine_scales=0, lr=0.16, babble_std=0.28, pred_aux_weight=0.02, seed=seed
        )
        out["v2_hybrid5_dmcn_v2"] = _run_hybrid5_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 2, cfg_v2, epochs=epochs
        )

    for sub in ("regular", "dmcn_v2"):
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=0,
            lr=hp["taskA_lr"],
            babble_std=hp["taskA_sigma"],
            pred_aux_weight=0.0,
            ablate_consolidation=True,
            seed=seed,
        )
        out[f"bioboids_v3_{sub}"] = _run_v3_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 2, cfg, epochs=epochs
        )

    if include_controls:
        # Causal ablation: disable local metaplasticity (uses v2-like raw step at matched v2 lr=0.16)
        cfg_abl = BoidsLocalConfig(
            substrate="dmcn_v2",
            n_spine_scales=0,
            lr=0.16,
            babble_std=hp["taskA_sigma"],
            pred_aux_weight=0.0,
            ablate_metaplasticity=True,
            ablate_consolidation=True,
            seed=seed,
        )
        out["abl_v3_dmcn_no_metaplasticity"] = _run_v3_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 2, cfg_abl, epochs=epochs
        )
    return out


# =============================================================================
# TASK B: Depth-4 10-Class Handwritten Digits ([64, 64, 48, 32, 10])
# =============================================================================
def eval_v3_taskB_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, float]:
    seed_all(seed)
    cpu = torch.device("cpu")
    x_tr, y_tr, x_te, y_te = generate_task2_data(seed, cpu)
    epochs = 40
    h_dims = [64, 48, 32]  # 3 hidden layers + readout = 4 weight layers!
    out: Dict[str, float] = {}

    if include_controls:
        maj = int(torch.bincount(y_tr).argmax().item())
        out["ctrl_majority"] = float((y_te == maj).float().mean().item() * 100.0)
        out["ctrl_blind"] = _train_local_readout_acc(
            torch.zeros_like(x_tr), y_tr, torch.zeros_like(x_te), y_te, 10, seed, epochs=60
        )
        out["base_backprop_depth4_mlp"] = _run_backprop_mlp(
            x_tr, y_tr, x_te, y_te, h_dims, 10, seed, epochs=epochs, lr=3e-3
        )
        for sub in ("regular", "dmcn_v2"):
            cfg_v2 = BoidsLocalConfig(
                substrate=sub, n_spine_scales=0, lr=0.03, babble_std=0.15, pred_aux_weight=0.05, seed=seed
            )
            out[f"v2_hybrid5_{sub}"] = _run_hybrid5_classification(
                x_tr, y_tr, x_te, y_te, h_dims, 10, cfg_v2, epochs=epochs
            )

    for sub in ("regular", "dmcn_v2"):
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=0,
            lr=hp["taskB_lr"],
            babble_std=hp["taskB_sigma"],
            pred_aux_weight=0.0,
            ablate_consolidation=True,
            seed=seed,
        )
        out[f"bioboids_v3_{sub}"] = _run_v3_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 10, cfg, epochs=epochs
        )

    if include_controls:
        for sub in ("regular", "dmcn_v2"):
            cfg_abl = BoidsLocalConfig(
                substrate=sub,
                n_spine_scales=0,
                lr=0.03,
                babble_std=hp["taskB_sigma"],
                pred_aux_weight=0.0,
                ablate_metaplasticity=True,
                ablate_consolidation=True,
                seed=seed,
            )
            out[f"abl_v3_{sub}_no_metaplasticity"] = _run_v3_classification(
                x_tr, y_tr, x_te, y_te, h_dims, 10, cfg_abl, epochs=epochs
            )
    return out


# =============================================================================
# TASK C1: 1D Damped Embodied Polarity Flip (identical to v2 Task 3v2)
# =============================================================================
def eval_v3_taskC1_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    cpu = torch.device("cpu")
    cand_actions = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float32)
    res: Dict[str, Dict[str, float]] = {}

    if include_controls:
        res["ctrl_zero_action"] = _run_damped_embodied_episode(seed, lambda t, o: 0.0)
        res["ctrl_fixed_p"] = _run_damped_embodied_episode(seed, lambda t, o: float(np.clip(1.8 * o[2], -1.0, 1.0)))

    variants = [
        ("bioboids_v3_regular", "regular", 0, False, False),
        ("bioboids_v3_dmcn_v2", "dmcn_v2", 4, False, False),
    ]
    if include_controls:
        variants.extend(
            [
                ("abl_v3_dmcn_no_ne_reset", "dmcn_v2", 4, True, False),
                ("abl_v3_regular_no_ne_reset", "regular", 0, True, False),
                ("ctrl_blind_v3_dmcn_v2", "dmcn_v2", 4, False, True),
            ]
        )

    for name, sub, n_sp, abl_ne, blind_flag in variants:
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=n_sp,
            lr=hp["taskC1_lr"],
            pred_lr_gen=hp["taskC1_lr"] * 1.5,
            pred_settle_steps=3,
            pred_settle_lr=0.25,
            ne_reset_thresh=2.2,
            ne_reset_streak=2,
            ne_rebabble_steps=int(hp["taskC1_rebabble"]),
            ne_gen_decay=0.55,
            ne_lr_cap=1.25,
            ablate_ne_reset=abl_ne,
            ablate_sensory_conditioning=True,
            seed=seed,
        )
        m = BioBoidsV3Learner([3, 16], cfg, pred_dim_0=2, is_classifier=False, device=cpu)
        rng_m = np.random.default_rng(seed + 3700)
        prev_in: List[Optional[torch.Tensor]] = [None]
        rebabble_box = [False]

        def step_1d(
            t: int,
            o: np.ndarray,
            _m=m,
            _rng=rng_m,
            _prev=prev_in,
            _rb=rebabble_box,
        ) -> float:
            pv_now = torch.tensor([[o[0], o[1]]], dtype=torch.float32)
            if _prev[0] is not None:
                _, _, in_rb = _m.online_predictive_step(
                    _prev[0].unsqueeze(0), pv_now, dt=1.0, allow_reset_reflex=(t >= 60)
                )
                _rb[0] = in_rb

            if t < 50 or _rb[0]:
                # Initial infant babbling OR Phasic NE Network-Reset Re-Babble Reflex!
                a_ch = float(_rng.uniform(-0.85, 0.85))
            else:
                g_t = float(o[3])
                best_a, best_c = 0.0, 1e9
                for a_c in cand_actions:
                    xin = torch.tensor([o[0], o[1], float(a_c.item())], dtype=torch.float32)
                    p_hat = float(_m.predict_local_obs(xin, dt=1.0, stateless_eval=True)[0].item())
                    cost = abs(p_hat - g_t)
                    if cost < best_c:
                        best_c, best_a = cost, float(a_c.item())
                a_ch = float(np.clip(best_a + _rng.normal(0.0, 0.05), -1.0, 1.0))

            _prev[0] = torch.tensor([o[0], o[1], a_ch], dtype=torch.float32)
            return a_ch

        res[name] = _run_damped_embodied_episode(seed, step_1d, blind=blind_flag)

    return res


# =============================================================================
# TASK C2: 2D Embodied Reaching + Unannounced 180° Motor Inversion
# =============================================================================
def _run_2d_embodied_episode(
    seed: int,
    step_fn: Callable[[int, np.ndarray], np.ndarray],
    blind: bool = False,
) -> Dict[str, float]:
    """500-step 2D damped limb reaching episode with unannounced 180° motor inversion at t=250."""
    rng = np.random.default_rng(seed + 3800)
    phi_x = float(rng.uniform(0.0, 2.0 * math.pi))
    phi_y = float(rng.uniform(0.0, 2.0 * math.pi))
    p = np.zeros(2, dtype=np.float64)
    v = np.zeros(2, dtype=np.float64)
    errs: List[float] = []

    for t in range(500):
        g = np.array([0.85 * math.sin(0.05 * t + phi_x), 0.85 * math.cos(0.07 * t + phi_y)], dtype=np.float64)
        obs = (
            np.zeros(6, dtype=np.float32)
            if blind
            else np.array([p[0], p[1], v[0], v[1], g[0], g[1]], dtype=np.float32)
        )
        a = np.clip(np.asarray(step_fn(t, obs), dtype=np.float64), -1.0, 1.0)
        sign_t = 1.0 if t < 250 else -1.0
        v = 0.45 * v - 0.15 * p + 0.95 * sign_t * a
        p = np.clip(p + 0.40 * v, -2.2, 2.2)

        g_next = np.array(
            [0.85 * math.sin(0.05 * (t + 1) + phi_x), 0.85 * math.cos(0.07 * (t + 1) + phi_y)], dtype=np.float64
        )
        errs.append(float(np.linalg.norm(g_next - p)))

    arr = np.asarray(errs, dtype=np.float64)
    return {
        "pre_err": float(arr[100:250].mean()),
        "imm_post_err": float(arr[250:330].mean()),
        "post_err": float(arr[330:500].mean()),
    }


def eval_v3_taskC2_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    cpu = torch.device("cpu")
    # 9 discrete 2D candidate actions {-1, 0, +1}^2
    cand_2d = torch.tensor(
        [[ax, ay] for ax in (-1.0, 0.0, 1.0) for ay in (-1.0, 0.0, 1.0)], dtype=torch.float32
    )
    res: Dict[str, Dict[str, float]] = {}

    if include_controls:
        res["ctrl_zero_action"] = _run_2d_embodied_episode(seed, lambda t, o: np.zeros(2))
        rng_r = np.random.default_rng(seed + 3801)
        res["ctrl_random"] = _run_2d_embodied_episode(seed, lambda t, o: rng_r.uniform(-1.0, 1.0, size=2))
        res["ctrl_fixed_p_2d"] = _run_2d_embodied_episode(
            seed, lambda t, o: np.clip(1.8 * np.array([o[4] - o[0], o[5] - o[1]]), -1.0, 1.0)
        )

        # Strong Baseline: Online Backprop Adam 2D Forward-Model Active Inference
        seed_all(seed + 3810)
        bp_net = nn.Sequential(nn.Linear(6, 24), nn.Tanh(), nn.Linear(24, 4))
        bp_opt = torch.optim.Adam(bp_net.parameters(), lr=0.04)
        bp_rng = np.random.default_rng(seed + 3811)
        bp_prev: List[Optional[torch.Tensor]] = [None]

        def bp_step_2d(t: int, o: np.ndarray) -> np.ndarray:
            pv_now = torch.tensor([o[0], o[1], o[2], o[3]], dtype=torch.float32).unsqueeze(0)
            if bp_prev[0] is not None:
                pred = bp_net(bp_prev[0].unsqueeze(0))
                loss = ((pred - pv_now) ** 2).mean()
                bp_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(bp_net.parameters(), 2.0)
                bp_opt.step()
            if t < 60:
                a_ch = bp_rng.uniform(-0.85, 0.85, size=2)
            else:
                with torch.no_grad():
                    pv_rep = torch.tensor([o[0], o[1], o[2], o[3]], dtype=torch.float32).unsqueeze(0).expand(9, 4)
                    x_cands = torch.cat([pv_rep, cand_2d], dim=1)
                    preds = bp_net(x_cands)[:, :2]
                    g_t = torch.tensor([o[4], o[5]], dtype=torch.float32).unsqueeze(0)
                    dists = torch.linalg.norm(preds - g_t, dim=1)
                    best_idx = int(torch.argmin(dists).item())
                    a_ch = cand_2d[best_idx].numpy() + bp_rng.normal(0.0, 0.06, size=2)
                a_ch = np.clip(a_ch, -1.0, 1.0)
            bp_prev[0] = torch.tensor([o[0], o[1], o[2], o[3], float(a_ch[0]), float(a_ch[1])], dtype=torch.float32)
            return a_ch

        res["base_online_backprop_2d"] = _run_2d_embodied_episode(seed, bp_step_2d)

    variants = [
        ("bioboids_v3_regular", "regular", 0, False, False),
        ("bioboids_v3_dmcn_v2", "dmcn_v2", 4, False, False),
    ]
    if include_controls:
        variants.extend(
            [
                ("abl_v3_dmcn_no_ne_reset", "dmcn_v2", 4, True, False),
                ("ctrl_blind_v3_dmcn_v2", "dmcn_v2", 4, False, True),
            ]
        )

    for name, sub, n_sp, abl_ne, blind_flag in variants:
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=n_sp,
            lr=hp["taskC2_lr"],
            pred_lr_gen=hp["taskC2_lr"] * 1.5,
            pred_settle_steps=3,
            pred_settle_lr=0.25,
            ne_reset_thresh=2.2,
            ne_reset_streak=2,
            ne_rebabble_steps=int(hp["taskC2_rebabble"]),
            ne_gen_decay=0.55,
            ne_lr_cap=1.25,
            ablate_ne_reset=abl_ne,
            ablate_sensory_conditioning=True,
            seed=seed,
        )
        m = BioBoidsV3Learner([6, 24], cfg, pred_dim_0=4, is_classifier=False, device=cpu)
        rng_m = np.random.default_rng(seed + 3900)
        prev_in: List[Optional[torch.Tensor]] = [None]
        rebabble_box = [False]

        def step_2d(
            t: int,
            o: np.ndarray,
            _m=m,
            _rng=rng_m,
            _prev=prev_in,
            _rb=rebabble_box,
        ) -> np.ndarray:
            pv_now = torch.tensor([[o[0], o[1], o[2], o[3]]], dtype=torch.float32)
            if _prev[0] is not None:
                _, _, in_rb = _m.online_predictive_step(
                    _prev[0].unsqueeze(0), pv_now, dt=1.0, allow_reset_reflex=(t >= 70)
                )
                _rb[0] = in_rb

            if t < 60 or _rb[0]:
                a_ch = _rng.uniform(-0.85, 0.85, size=2)
            else:
                g_t = torch.tensor([o[4], o[5]], dtype=torch.float32)
                best_idx = 4
                best_d = 1e9
                for idx_c in range(9):
                    xin = torch.tensor(
                        [o[0], o[1], o[2], o[3], float(cand_2d[idx_c, 0].item()), float(cand_2d[idx_c, 1].item())],
                        dtype=torch.float32,
                    )
                    p_hat = _m.predict_local_obs(xin, dt=1.0, stateless_eval=True)[:2]
                    d_val = float(torch.linalg.norm(p_hat - g_t).item())
                    if d_val < best_d:
                        best_d = d_val
                        best_idx = idx_c
                a_ch = np.clip(cand_2d[best_idx].numpy() + _rng.normal(0.0, 0.05, size=2), -1.0, 1.0)

            _prev[0] = torch.tensor([o[0], o[1], o[2], o[3], float(a_ch[0]), float(a_ch[1])], dtype=torch.float32)
            return a_ch

        res[name] = _run_2d_embodied_episode(seed, step_2d, blind=blind_flag)

    return res


# =============================================================================
# TASK D: Non-Stationary Stream + 5x Gain & Frequency Shock (identical to v1/v2)
# =============================================================================
def eval_v3_taskD_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    cpu = torch.device("cpu")
    y = generate_task4_stream(seed)
    y_curr = y[:-1]
    y_next = y[1:]
    pre_sl = slice(150, 300)
    imm_sl = slice(305, 360)
    post_sl = slice(360, 600)
    res: Dict[str, Dict[str, float]] = {}

    def score_preds(p_arr: np.ndarray) -> Dict[str, float]:
        return {
            "pre_nmse": _nmse(p_arr[pre_sl], y_next[pre_sl]),
            "imm_post_nmse": _nmse(p_arr[imm_sl], y_next[imm_sl]),
            "post_nmse": _nmse(p_arr[post_sl], y_next[post_sl]),
        }

    if include_controls:
        res["ctrl_persistence"] = score_preds(y_curr)
        # Online AR(8) RLS baseline
        k_taps = 8
        w_ar = np.zeros(k_taps + 1, dtype=np.float64)
        p_inv = np.eye(k_taps + 1, dtype=np.float64) * 10.0
        lam_f = 0.985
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

    variants = [
        ("bioboids_v3_regular", "regular", 0, False),
        ("bioboids_v3_dmcn_v2", "dmcn_v2", 4, False),
    ]
    if include_controls:
        variants.append(("abl_v3_dmcn_no_ne_reset", "dmcn_v2", 4, True))

    for name, sub, n_sp, abl_ne in variants:
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=n_sp,
            lr=hp["taskD_lr"],
            pred_lr_gen=hp["taskD_lr"] * 1.5,
            pred_settle_steps=3,
            pred_settle_lr=0.25,
            ne_lr_cap=1.25,
            ablate_ne_reset=abl_ne,
            seed=seed,
        )
        m = BioBoidsV3Learner([1, 16], cfg, pred_dim_0=1, is_classifier=False, device=cpu)
        preds = np.zeros_like(y_next)
        e_rms = 1.0
        for t in range(len(y_curr)):
            xt = torch.tensor([float(y_curr[t])], dtype=torch.float32)
            raw_pred = float(m.predict_local_obs(xt, dt=1.0, stateless_eval=True)[0].item())
            if sub == "dmcn_v2":
                e_rms = max(0.95 * e_rms, float(y_curr[t]) ** 2)
                s_env = math.sqrt(e_rms + 1e-6)
                preds[t] = float(np.clip(raw_pred * s_env, -50.0, 50.0))
                targ_norm = float(y_next[t]) / s_env
            else:
                preds[t] = float(np.clip(raw_pred, -50.0, 50.0))
                targ_norm = float(y_next[t])
            # Pure passive signal observation: decoupled bounded NE, no motor reset reflex
            m.online_predictive_step(
                xt.unsqueeze(0), torch.tensor([[targ_norm]], dtype=torch.float32), dt=1.0, allow_reset_reflex=False
            )
        res[name] = score_preds(preds)

    return res


# =============================================================================
# TASK E: 3-Task Rotated Digits Continual Learning (0° -> 90° -> 180°, 0 replay, 0 task IDs)
# =============================================================================
def generate_rotated_digits_tasks(
    seed: int,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, te_idx = next(sss.split(_DIGITS_X_RAW, _DIGITS_Y_RAW))
    x_tr_0 = _DIGITS_X_RAW[tr_idx].reshape(-1, 8, 8)
    x_te_0 = _DIGITS_X_RAW[te_idx].reshape(-1, 8, 8)
    y_tr = torch.from_numpy(_DIGITS_Y_RAW[tr_idx])
    y_te = torch.from_numpy(_DIGITS_Y_RAW[te_idx])

    # Mean computed STRICTLY on Task 0 train split (zero future/test leakage)
    mean_tr0 = x_tr_0.reshape(-1, 64).mean(axis=0, keepdims=True)
    tasks = []
    for k_rot in (0, 1, 2):  # 0°, 90°, 180°
        xt = np.rot90(x_tr_0, k=k_rot, axes=(1, 2)).reshape(-1, 64).copy() - mean_tr0
        xe = np.rot90(x_te_0, k=k_rot, axes=(1, 2)).reshape(-1, 64).copy() - mean_tr0
        tasks.append((torch.from_numpy(xt), y_tr, torch.from_numpy(xe), y_te))
    return tasks


def eval_v3_taskE_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    tasks = generate_rotated_digits_tasks(seed)
    epochs_per_task = 15
    res: Dict[str, Dict[str, float]] = {}

    if include_controls:
        # Backprop Adam MLP baseline (no replay, no task IDs)
        seed_all(seed + 5001)
        bp = nn.Sequential(nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 10))
        opt = torch.optim.Adam(bp.parameters(), lr=3e-3)
        loss_fn = nn.CrossEntropyLoss()
        gen = torch.Generator(device="cpu").manual_seed(seed + 5002)
        for x_tr, y_tr, _, _ in tasks:
            n = x_tr.shape[0]
            for _ in range(epochs_per_task):
                perm = torch.randperm(n, generator=gen)
                for i in range(0, n, 64):
                    idx = perm[i : i + 64]
                    opt.zero_grad()
                    loss = loss_fn(bp(x_tr[idx]), y_tr[idx])
                    loss.backward()
                    opt.step()
        with torch.no_grad():
            accs = [float((bp(xe).argmax(dim=1) == ye).float().mean().item() * 100.0) for _, _, xe, ye in tasks]
        res["base_backprop_adam_cl"] = {"t0_ret": accs[0], "avg_acc": float(np.mean(accs)), "t2_acc": accs[2]}

    variants = [
        ("bioboids_v3_regular", "regular", False),
        ("bioboids_v3_dmcn_v2", "dmcn_v2", False),
    ]
    if include_controls:
        variants.extend(
            [
                ("abl_v3_regular_no_consolidation", "regular", True),
                ("abl_v3_dmcn_no_consolidation", "dmcn_v2", True),
            ]
        )

    for name, sub, abl_cons in variants:
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=0,
            lr=hp["taskE_lr"],
            babble_std=0.16,
            pred_aux_weight=0.0,
            consol_rate=0.06,
            consol_stiffness=hp["taskE_stiffness"],
            consol_anchor_pull=hp["taskE_anchor_pull"],
            ablate_consolidation=abl_cons,
            seed=seed,
        )
        m = BioBoidsV3Learner([64, 64, 10], cfg, is_classifier=True)
        gen = torch.Generator(device="cpu").manual_seed(seed + 5100)
        for x_tr, y_tr, _, _ in tasks:
            n = x_tr.shape[0]
            for _ in range(epochs_per_task):
                perm = torch.randperm(n, generator=gen)
                for i in range(0, n, 64):
                    idx = perm[i : i + 64]
                    xb = x_tr[idx]
                    yb = y_tr[idx]

                    def score_fn(logits: torch.Tensor, _yb=yb) -> torch.Tensor:
                        return torch.log_softmax(logits, dim=1).gather(1, _yb.unsqueeze(1)).squeeze(1)

                    m.local_batch_step(xb, score_fn)
        accs = [float((m(xe, stateless_eval=True).argmax(dim=1) == ye).float().mean().item() * 100.0) for _, _, xe, ye in tasks]
        res[name] = {"t0_ret": accs[0], "avg_acc": float(np.mean(accs)), "t2_acc": accs[2]}

    return res


def _worker_v3_seed(args: Tuple[int, Dict[str, Any]]):
    seed, hp = args
    torch.set_num_threads(1)
    rA = eval_v3_taskA_seed(seed, hp, include_controls=True)
    rB = eval_v3_taskB_seed(seed, hp, include_controls=True)
    rC1 = eval_v3_taskC1_seed(seed, hp, include_controls=True)
    rC2 = eval_v3_taskC2_seed(seed, hp, include_controls=True)
    rD = eval_v3_taskD_seed(seed, hp, include_controls=True)
    rE = eval_v3_taskE_seed(seed, hp, include_controls=True)
    return seed, rA, rB, rC1, rC2, rD, rE


# =============================================================================
# Validation Tuning (<= 4 configs per task on TUNING_SEEDS = [100, 101, 102])
# =============================================================================
def run_v3_tuning() -> Dict[str, Any]:
    t0 = time.perf_counter()
    log: Dict[str, Any] = {"tuning_seeds": TUNING_SEEDS, "trials": []}
    best_hp = dict(DEFAULT_V3_HPARAMS)

    # Task A (4 configs)
    best_s = -1e9
    for lr, sig in [(0.010, 0.22), (0.015, 0.25), (0.020, 0.25), (0.025, 0.28)]:
        hp_try = dict(best_hp, taskA_lr=lr, taskA_sigma=sig)
        vals = [eval_v3_taskA_seed(s, hp_try, include_controls=False)["bioboids_v3_dmcn_v2"] for s in TUNING_SEEDS]
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskA", "lr": lr, "sigma": sig, "val_dmcn_acc": sc})
        if sc > best_s:
            best_s = sc
            best_hp["taskA_lr"], best_hp["taskA_sigma"] = lr, sig
    print(f"[V3-TUNE] TaskA done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}%", flush=True)

    # Task B Depth-4 Digits (4 configs)
    best_s = -1e9
    for lr, sig in [(0.005, 0.15), (0.008, 0.16), (0.012, 0.18), (0.016, 0.20)]:
        hp_try = dict(best_hp, taskB_lr=lr, taskB_sigma=sig)
        vals = [eval_v3_taskB_seed(s, hp_try, include_controls=False)["bioboids_v3_dmcn_v2"] for s in TUNING_SEEDS]
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskB", "lr": lr, "sigma": sig, "val_dmcn_acc": sc})
        if sc > best_s:
            best_s = sc
            best_hp["taskB_lr"], best_hp["taskB_sigma"] = lr, sig
    print(f"[V3-TUNE] TaskB done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}%", flush=True)

    # Task C1 1D Embodied (4 configs)
    best_e = 1e9
    for lr, rb in [(0.04, 14), (0.05, 18), (0.06, 22), (0.07, 16)]:
        hp_try = dict(best_hp, taskC1_lr=lr, taskC1_rebabble=rb)
        vals = [eval_v3_taskC1_seed(s, hp_try, include_controls=False)["bioboids_v3_dmcn_v2"]["post_mae"] for s in TUNING_SEEDS]
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskC1", "lr": lr, "rebabble": rb, "val_post_mae": sc})
        if sc < best_e:
            best_e = sc
            best_hp["taskC1_lr"], best_hp["taskC1_rebabble"] = lr, rb
    print(f"[V3-TUNE] TaskC1 done ({time.perf_counter()-t0:.1f}s), best_post_mae={best_e:.3f}", flush=True)

    # Task C2 2D Embodied (4 configs)
    best_e = 1e9
    for lr, rb in [(0.04, 18), (0.05, 22), (0.06, 26), (0.07, 20)]:
        hp_try = dict(best_hp, taskC2_lr=lr, taskC2_rebabble=rb)
        vals = [eval_v3_taskC2_seed(s, hp_try, include_controls=False)["bioboids_v3_dmcn_v2"]["post_err"] for s in TUNING_SEEDS]
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskC2", "lr": lr, "rebabble": rb, "val_post_err": sc})
        if sc < best_e:
            best_e = sc
            best_hp["taskC2_lr"], best_hp["taskC2_rebabble"] = lr, rb
    print(f"[V3-TUNE] TaskC2 done ({time.perf_counter()-t0:.1f}s), best_post_err={best_e:.3f}", flush=True)

    # Task D Stream + Shock (4 configs)
    best_e = 1e9
    for lr in [0.06, 0.08, 0.10, 0.12]:
        hp_try = dict(best_hp, taskD_lr=lr)
        vals = []
        for s in TUNING_SEEDS:
            r = eval_v3_taskD_seed(s, hp_try, include_controls=False)["bioboids_v3_dmcn_v2"]
            vals.append(0.5 * (r["imm_post_nmse"] + r["post_nmse"]))
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskD", "lr": lr, "val_nmse": sc})
        if sc < best_e:
            best_e = sc
            best_hp["taskD_lr"] = lr
    print(f"[V3-TUNE] TaskD done ({time.perf_counter()-t0:.1f}s), best_nmse={best_e:.4f}", flush=True)

    # Task E Continual Learning (4 configs)
    best_s = -1e9
    for lr, stiff, pull in [(0.010, 3.0, 0.02), (0.012, 6.0, 0.04), (0.012, 12.0, 0.08), (0.015, 20.0, 0.12)]:
        hp_try = dict(best_hp, taskE_lr=lr, taskE_stiffness=stiff, taskE_anchor_pull=pull)
        vals = []
        for s in TUNING_SEEDS:
            r = eval_v3_taskE_seed(s, hp_try, include_controls=False)["bioboids_v3_dmcn_v2"]
            vals.append(0.5 * (r["t0_ret"] + r["avg_acc"]))
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskE", "lr": lr, "stiffness": stiff, "pull": pull, "val_score": sc})
        if sc > best_s:
            best_s = sc
            best_hp["taskE_lr"], best_hp["taskE_stiffness"], best_hp["taskE_anchor_pull"] = lr, stiff, pull
    print(f"[V3-TUNE] TaskE done ({time.perf_counter()-t0:.1f}s), best_score={best_s:.2f}%", flush=True)

    log["selected_hparams"] = best_hp
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta_tune = build_meta(
        exp_id=EXP_ID,
        seeds=TEST_SEEDS,
        tuning_seeds=TUNING_SEEDS,
        config={"purpose": "validation_tuning", "selected_hparams": best_hp},
        repo_root=REPO_ROOT,
    )
    write_results(RESULTS_DIR / "tuning_log.json", log, meta_tune)
    print("[V3-TUNE] Selected hparams:", json.dumps(best_hp, indent=2), flush=True)
    return best_hp


def run_v3_test(workers: int = 6) -> None:
    t0 = time.perf_counter()
    tune_file = RESULTS_DIR / "tuning_log.json"
    hp = json.loads(tune_file.read_text(encoding="utf-8"))["selected_hparams"] if tune_file.exists() else dict(DEFAULT_V3_HPARAMS)

    tA: Dict[str, List[float]] = {}
    tB: Dict[str, List[float]] = {}
    tC1: Dict[str, Dict[str, List[float]]] = {}
    tC2: Dict[str, Dict[str, List[float]]] = {}
    tD: Dict[str, Dict[str, List[float]]] = {}
    tE: Dict[str, Dict[str, List[float]]] = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        ordered = list(ex.map(_worker_v3_seed, [(s, hp) for s in TEST_SEEDS]))

    for _, rA, rB, rC1, rC2, rD, rE in ordered:
        for k, v in rA.items():
            tA.setdefault(k, []).append(v)
        for k, v in rB.items():
            tB.setdefault(k, []).append(v)
        for k, d in rC1.items():
            tC1.setdefault(k, {"pre_mae": [], "imm_post_mae": [], "post_mae": []})
            for m, v in d.items():
                tC1[k][m].append(v)
        for k, d in rC2.items():
            tC2.setdefault(k, {"pre_err": [], "imm_post_err": [], "post_err": []})
            for m, v in d.items():
                tC2[k][m].append(v)
        for k, d in rD.items():
            tD.setdefault(k, {"pre_nmse": [], "imm_post_nmse": [], "post_nmse": []})
            for m, v in d.items():
                tD[k][m].append(v)
        for k, d in rE.items():
            tE.setdefault(k, {"t0_ret": [], "avg_acc": [], "t2_acc": []})
            for m, v in d.items():
                tE[k][m].append(v)

    payload: Dict[str, Any] = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "selected_hparams": hp,
        "taskA_distractor_xor_acc_pct": {k: summarize(v) for k, v in sorted(tA.items())},
        "taskB_depth4_digits_acc_pct": {k: summarize(v) for k, v in sorted(tB.items())},
        "taskC1_1d_polarity_flip_mae": {
            k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tC1.items())
        },
        "taskC2_2d_inversion_err": {
            k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tC2.items())
        },
        "taskD_stream_shock_nmse": {
            k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tD.items())
        },
        "taskE_rotated_digits_cl_pct": {
            k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tE.items())
        },
    }
    meta = build_meta(
        exp_id=EXP_ID,
        seeds=TEST_SEEDS,
        tuning_seeds=TUNING_SEEDS,
        config={"hparams": hp, "workers": workers},
        repo_root=REPO_ROOT,
    )
    out_path = write_results(RESULTS_DIR / "results.json", payload, meta)
    print(f"\n[V3-TEST] Wrote compliant 20-seed results to {out_path} in {payload['elapsed_sec']}s\n", flush=True)

    print("=== TASK A: Distractor Noisy XOR (Test Acc %, higher better) ===")
    for k, s in payload["taskA_distractor_xor_acc_pct"].items():
        print(f"  {k:38s}: {s['mean']:6.2f}% +/- {s['ci95']:5.2f}% (SD {s['sd']:5.2f}) [{s['min']:5.1f}, {s['max']:5.1f}]")

    print("\n=== TASK B: Depth-4 Handwritten Digits 10-Class (Test Acc %, higher better) ===")
    for k, s in payload["taskB_depth4_digits_acc_pct"].items():
        print(f"  {k:38s}: {s['mean']:6.2f}% +/- {s['ci95']:5.2f}% (SD {s['sd']:5.2f}) [{s['min']:5.1f}, {s['max']:5.1f}]")

    print("\n=== TASK C1: 1D Damped Embodied Polarity Flip (MAE, lower better) ===")
    for k, d in payload["taskC1_1d_polarity_flip_mae"].items():
        pre, imm, post = d["pre_mae"], d["imm_post_mae"], d["post_mae"]
        rec = sum(v < 0.35 for v in post["values"])
        print(
            f"  {k:34s}: pre {pre['mean']:.3f} | imm {imm['mean']:.3f} | "
            f"steady {post['mean']:.3f} +/- {post['ci95']:.3f} | rec(<0.35): {rec:2d}/20"
        )

    print("\n=== TASK C2: 2D Embodied Reaching + 180-deg Motor Inversion (2D Err, lower better) ===")
    for k, d in payload["taskC2_2d_inversion_err"].items():
        pre, imm, post = d["pre_err"], d["imm_post_err"], d["post_err"]
        rec = sum(v < 0.45 for v in post["values"])
        print(
            f"  {k:34s}: pre {pre['mean']:.3f} | imm {imm['mean']:.3f} | "
            f"steady {post['mean']:.3f} +/- {post['ci95']:.3f} | rec(<0.45): {rec:2d}/20"
        )

    print("\n=== TASK D: Non-Stationary Stream + Gain Shock (NMSE, lower better) ===")
    for k, d in payload["taskD_stream_shock_nmse"].items():
        pre, imm, post = d["pre_nmse"], d["imm_post_nmse"], d["post_nmse"]
        print(
            f"  {k:34s}: pre {pre['mean']:.4f} | imm {imm['mean']:.4f} +/- {imm['ci95']:.4f} | "
            f"steady {post['mean']:.4f} +/- {post['ci95']:.4f}"
        )

    print("\n=== TASK E: 3-Task Rotated Digits Continual Learning (0 replay, 0 task IDs) ===")
    for k, d in payload["taskE_rotated_digits_cl_pct"].items():
        t0r, avg, t2a = d["t0_ret"], d["avg_acc"], d["t2_acc"]
        print(
            f"  {k:36s}: T0 ret {t0r['mean']:5.2f}% +/- {t0r['ci95']:4.2f}% | "
            f"Avg {avg['mean']:5.2f}% +/- {avg['ci95']:4.2f}% | T2 {t2a['mean']:5.2f}%"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["tune", "test", "both"], default="both")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.mode in ("tune", "both"):
        run_v3_tuning()
    if args.mode in ("test", "both"):
        run_v3_test(workers=args.workers)


if __name__ == "__main__":
    main()
