"""Pre-registered v8 paper-ready 7-task master benchmark for `BioBoidsFinalLearner`.

Closes all three peer-reviewer gaps in ONE unified, pre-registered 20-seed study:
  1. ONE unified strictly local class (`BioBoidsFinalLearner`) across all 7 domains.
  2. Fair, tuned, unit-tested strong baselines:
     - Task E: Boundary-free `Backprop SI` (Zenke et al. 2017) + Task-Boundary-Oracle
       `Backprop EWC` (Kirkpatrick et al. 2017) + naive `Backprop Adam`.
     - Tasks C1/C2: `Online Backprop + EXACT SAME EfferenceNEResetController` vs
       `Online Backprop (no NE)` vs `BioBoidsFinal (DMCNv2 & Regular)`.
  3. FULL Official `60,000`-train / `10,000`-test `28x28` Fashion-MNIST (`Task F`, GPU),
     showing `step_mode="raw"` vs `step_mode="adam"` side-by-side in the same trainer.

Pre-registration: `results/boids_local_learning_v8_paper/PREREG.md`.

Usage:
    python -u rpn/benchmarks/boids_local_learning_v8_paper_benchmark.py --mode both --workers 6
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / ".integrity"))

from results_meta import build_meta, write_results  # type: ignore
from rpn.benchmarks.boids_local_learning_benchmark import (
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
from rpn.benchmarks.boids_local_learning_v2_benchmark import _run_damped_embodied_episode
from rpn.benchmarks.boids_local_learning_v3_benchmark import (
    _run_2d_embodied_episode,
    generate_rotated_digits_tasks,
)
from rpn.benchmarks.boids_local_learning_v5_benchmark import _load_fmnist_raw
from rpn.dmcn_v2.local_boids import (
    BioBoidsFinalLearner,
    Boids3Learner,
    BoidsLocalConfig,
    EfferenceNEResetController,
)

EXP_ID = "boids_local_learning_v8_paper"
RESULTS_DIR = REPO_ROOT / "results" / EXP_ID

DEFAULT_V8_HPARAMS: Dict[str, Any] = {
    "taskE_lr": 0.04,
    "taskE_stiffness": 12.0,
    "taskE_pull": 0.08,
    "taskE_si_c": 2.0,
    "taskE_ewc_lam": 200.0,
    "taskF_lr_raw": 0.04,
}


# =============================================================================
# Dedicated Continual-Learning Backprop Baselines (Unit-Tested in test_local_boids.py)
# =============================================================================
def run_backprop_si_cl(
    tasks: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    hidden_dim: int = 96,
    epochs_per_task: int = 15,
    lr: float = 3e-3,
    c_si: float = 2.0,
    xi_si: float = 1e-3,
    seed: int = 42,
) -> Dict[str, float]:
    """Boundary-free Online Synaptic Intelligence (Zenke, Poole & Ganguli, ICML 2017).

    Zero task-boundary oracle: consolidates path-integral importance every epoch.
    """
    seed_all(seed + 6101)
    d_in = tasks[0][0].shape[1]
    n_cls = int(tasks[0][1].max().item()) + 1
    net = nn.Sequential(nn.Linear(d_in, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, n_cls))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator(device="cpu").manual_seed(seed + 6102)

    params = list(net.parameters())
    omega = [torch.zeros_like(p) for p in params]
    anchor = [p.detach().clone() for p in params]
    small_w = [torch.zeros_like(p) for p in params]
    prev_epoch_p = [p.detach().clone() for p in params]

    for x_tr, y_tr, _, _ in tasks:
        n = x_tr.shape[0]
        for _ in range(epochs_per_task):
            perm = torch.randperm(n, generator=gen)
            for i in range(0, n, 64):
                idx = perm[i : i + 64]
                prev_p = [p.detach().clone() for p in params]
                opt.zero_grad()
                ce = loss_fn(net(x_tr[idx]), y_tr[idx])
                ce.backward()
                raw_grads = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]
                # Add SI quadratic surrogate penalty gradient
                if c_si > 0.0:
                    for p, om, anc in zip(params, omega, anchor):
                        if p.grad is not None:
                            p.grad.add_(c_si * om * (p.detach() - anc))
                opt.step()
                # Accumulate path integral -g_raw * delta_theta
                with torch.no_grad():
                    for sw, rg, p, pp in zip(small_w, raw_grads, params, prev_p):
                        sw.add_(-rg * (p.detach() - pp))
            # Boundary-free per-epoch SI consolidation (never uses task IDs or boundaries!)
            with torch.no_grad():
                for om, sw, anc, p, pep in zip(omega, small_w, anchor, params, prev_epoch_p):
                    delta = p.detach() - pep
                    om.add_(torch.clamp(sw, min=0.0) / (delta * delta + xi_si))
                    om.clamp_(max=50.0)
                    # Exponential anchor tracking weighted by inverse importance
                    anc.add_(0.15 / (1.0 + om) * (p.detach() - anc))
                    sw.zero_()
                    pep.copy_(p.detach())

    with torch.no_grad():
        accs = [float((net(xe).argmax(dim=1) == ye).float().mean().item() * 100.0) for _, _, xe, ye in tasks]
    out_d = {"t0_ret": accs[0], "avg_acc": float(np.mean(accs))}
    if len(accs) > 1:
        out_d["t1_acc"] = accs[1]
    if len(accs) > 2:
        out_d["t2_acc"] = accs[2]
    return out_d


def run_backprop_ewc_oracle_boundary_cl(
    tasks: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    hidden_dim: int = 96,
    epochs_per_task: int = 15,
    lr: float = 3e-3,
    lam_ewc: float = 200.0,
    seed: int = 42,
) -> Dict[str, float]:
    """Online EWC (Kirkpatrick et al., PNAS 2017) WITH declared task-boundary oracle."""
    seed_all(seed + 6201)
    d_in = tasks[0][0].shape[1]
    n_cls = int(tasks[0][1].max().item()) + 1
    net = nn.Sequential(nn.Linear(d_in, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, n_cls))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator(device="cpu").manual_seed(seed + 6202)

    params = list(net.parameters())
    fisher_list: List[List[torch.Tensor]] = []
    anchor_list: List[List[torch.Tensor]] = []

    for t_idx, (x_tr, y_tr, _, _) in enumerate(tasks):
        n = x_tr.shape[0]
        for _ in range(epochs_per_task):
            perm = torch.randperm(n, generator=gen)
            for i in range(0, n, 64):
                idx = perm[i : i + 64]
                opt.zero_grad()
                loss = loss_fn(net(x_tr[idx]), y_tr[idx])
                if fisher_list and lam_ewc > 0.0:
                    reg = torch.zeros((), dtype=loss.dtype)
                    for f_prev, a_prev in zip(fisher_list, anchor_list):
                        for p, f, a in zip(params, f_prev, a_prev):
                            reg = reg + (f * (p - a) ** 2).sum()
                    loss = loss + 0.5 * lam_ewc * reg
                loss.backward()
                opt.step()

        # Oracle task boundary: exact true diagonal Fisher Information Matrix over all training samples & classes
        # F_j = (1/N) sum_{n,c} p(c|x_n) * (d log p(c|x_n) / d theta_j)^2
        if t_idx < len(tasks) - 1:
            with torch.no_grad():
                w1, b1, w2, b2 = params[0], params[1], params[2], params[3]
                h_act = torch.tanh(x_tr @ w1.T + b1)
                logits_f = h_act @ w2.T + b2
                probs = torch.softmax(logits_f, dim=1)  # (N, K)
                n_s = float(x_tr.shape[0])
                x_sq = x_tr * x_tr
                h_sq = h_act * h_act
                dtanh_sq = (1.0 - h_sq) ** 2
                f_w1 = torch.zeros_like(w1)
                f_b1 = torch.zeros_like(b1)
                f_w2 = torch.zeros_like(w2)
                f_b2 = torch.zeros_like(b2)
                for c in range(n_cls):
                    pc = probs[:, c : c + 1]
                    d2 = -probs.clone()
                    d2[:, c] += 1.0
                    d2_sq = pc * (d2 * d2)
                    f_b2.add_(d2_sq.sum(dim=0) / n_s)
                    f_w2.add_((d2_sq.T @ h_sq) / n_s)
                    d1 = d2 @ w2
                    d1_sq = pc * (d1 * d1) * dtanh_sq
                    f_b1.add_(d1_sq.sum(dim=0) / n_s)
                    f_w1.add_((d1_sq.T @ x_sq) / n_s)
                fisher_list.append([f_w1, f_b1, f_w2, f_b2])
                anchor_list.append([p.detach().clone() for p in params])

    with torch.no_grad():
        accs = [float((net(xe).argmax(dim=1) == ye).float().mean().item() * 100.0) for _, _, xe, ye in tasks]
    out_d = {"t0_ret": accs[0], "avg_acc": float(np.mean(accs))}
    if len(accs) > 1:
        out_d["t1_acc"] = accs[1]
    if len(accs) > 2:
        out_d["t2_acc"] = accs[2]
    return out_d


# =============================================================================
# Unified BioBoidsFinal Classification Helper
# =============================================================================
def _run_final_classification(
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
    model = BioBoidsFinalLearner(dims, cfg, is_classifier=True, device=x_tr.device)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 981)
    n = x_tr.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(x_tr.device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = x_tr[idx], y_tr[idx]

            def score_fn(logits: torch.Tensor) -> torch.Tensor:
                return torch.log_softmax(logits, dim=1).gather(1, yb.unsqueeze(1)).squeeze(1)

            model.local_batch_step(xb, score_fn)
    preds = model(x_te, stateless_eval=True).argmax(dim=1)
    return float((preds == y_te).float().mean().item() * 100.0)


# =============================================================================
# TASK A (8D Distractor XOR) & TASK B (Depth-4 Digits)
# =============================================================================
def eval_v8_taskA_seed(seed: int) -> Dict[str, float]:
    seed_all(seed)
    cpu = torch.device("cpu")
    x_tr, y_tr, x_te, y_te = generate_task1_data(seed, cpu)
    maj = int(torch.bincount(y_tr).argmax().item())
    out: Dict[str, float] = {
        "ctrl_majority": float((y_te == maj).float().mean().item() * 100.0),
        "ctrl_blind": _train_local_readout_acc(torch.zeros_like(x_tr), y_tr, torch.zeros_like(x_te), y_te, 2, seed),
        "base_backprop_mlp": _run_backprop_mlp(x_tr, y_tr, x_te, y_te, [24], 2, seed, epochs=150),
    }
    for sub in ("regular", "dmcn_v2"):
        for mode, lr in [("adam", 0.02), ("raw", 0.16)]:
            cfg = BoidsLocalConfig(
                substrate=sub, n_spine_scales=0, lr=lr, babble_std=0.25, pred_aux_weight=0.0,
                step_mode=mode, ablate_consolidation=True, seed=seed,
            )
            out[f"bioboids_final_{sub}_{mode}"] = _run_final_classification(x_tr, y_tr, x_te, y_te, [24], 2, cfg, epochs=150)
    return out


def eval_v8_taskB_seed(seed: int) -> Dict[str, float]:
    seed_all(seed)
    cpu = torch.device("cpu")
    x_tr, y_tr, x_te, y_te = generate_task2_data(seed, cpu)
    h_dims = [64, 48, 32]
    maj = int(torch.bincount(y_tr).argmax().item())
    out: Dict[str, float] = {
        "ctrl_majority": float((y_te == maj).float().mean().item() * 100.0),
        "ctrl_blind": _train_local_readout_acc(torch.zeros_like(x_tr), y_tr, torch.zeros_like(x_te), y_te, 10, seed, epochs=60),
        "base_backprop_depth4_mlp": _run_backprop_mlp(x_tr, y_tr, x_te, y_te, h_dims, 10, seed, epochs=40, lr=3e-3),
    }
    for sub in ("regular", "dmcn_v2"):
        for mode, lr in [("raw", 0.03), ("adam", 0.005)]:
            cfg = BoidsLocalConfig(
                substrate=sub, n_spine_scales=0, lr=lr, babble_std=0.15, pred_aux_weight=0.0,
                step_mode=mode, ablate_consolidation=True, seed=seed,
            )
            out[f"bioboids_final_{sub}_{mode}"] = _run_final_classification(x_tr, y_tr, x_te, y_te, h_dims, 10, cfg, epochs=40)
    return out


# =============================================================================
# TASK C1 (1D) & TASK C2 (2D): With Fair Online Backprop + EXACT SAME NE Reset!
# =============================================================================
def eval_v8_taskC1_seed(seed: int) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    cpu = torch.device("cpu")
    cand_actions = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float32)
    res: Dict[str, Dict[str, float]] = {
        "ctrl_zero_action": _run_damped_embodied_episode(seed, lambda t, o: 0.0),
        "ctrl_fixed_p": _run_damped_embodied_episode(seed, lambda t, o: float(np.clip(1.8 * o[2], -1.0, 1.0))),
    }

    # Fair Online Backprop baselines: WITHOUT NE Reset vs WITH EXACT SAME NE Reset Reflex!
    for use_ne in (False, True):
        seed_all(seed + 6310)
        bp_net = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 2))
        bp_opt = torch.optim.Adam(bp_net.parameters(), lr=0.04)
        bp_rng = np.random.default_rng(seed + 6311)
        ne_bp = EfferenceNEResetController(ne_rebabble_steps=22, ablate_ne_reset=(not use_ne))
        bp_prev: List[Optional[torch.Tensor]] = [None]
        rb_box = [False]

        def bp_step_1d(t: int, o: np.ndarray, _net=bp_net, _opt=bp_opt, _rng=bp_rng, _ne=ne_bp, _prev=bp_prev, _rb=rb_box) -> float:
            pv_now = torch.tensor([[o[0], o[1]]], dtype=torch.float32)
            if _prev[0] is not None:
                with torch.no_grad():
                    p0 = _net(_prev[0].unsqueeze(0))
                    err_rms = float(torch.sqrt(((pv_now - p0) ** 2).mean() + 1e-12).item())
                    targ_rms = float(torch.sqrt((pv_now ** 2).mean() + 1e-12).item())
                    _, fired, in_rb = _ne.step(err_rms, targ_rms, allow_reset_reflex=(t >= 60))
                    _rb[0] = in_rb
                    if fired:
                        # Exact same stale-readout decay as BioBoidsFinal!
                        _net[2].weight.mul_(0.55)
                        _net[2].bias.mul_(0.55)
                pred = _net(_prev[0].unsqueeze(0))
                loss = ((pred - pv_now) ** 2).mean()
                _opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(_net.parameters(), 2.0)
                _opt.step()

            if t < 50 or _rb[0]:
                a_ch = float(_rng.uniform(-0.85, 0.85))
            else:
                with torch.no_grad():
                    g_t = float(o[3])
                    best_a, best_c = 0.0, 1e9
                    for a_c in cand_actions:
                        xin = torch.tensor([[o[0], o[1], float(a_c.item())]], dtype=torch.float32)
                        cost = abs(float(_net(xin)[0, 0].item()) - g_t)
                        if cost < best_c:
                            best_c, best_a = cost, float(a_c.item())
                a_ch = float(np.clip(best_a + _rng.normal(0.0, 0.05), -1.0, 1.0))
            _prev[0] = torch.tensor([o[0], o[1], a_ch], dtype=torch.float32)
            return a_ch

        key = "base_online_backprop_with_ne" if use_ne else "base_online_backprop_no_ne"
        res[key] = _run_damped_embodied_episode(seed, bp_step_1d)

    # BioBoidsFinal on Regular & DMCNv2 (+ no_ne_reset ablation)
    for name, sub, n_sp, abl_ne in [
        ("bioboids_final_regular", "regular", 0, False),
        ("bioboids_final_dmcn_v2", "dmcn_v2", 4, False),
        ("abl_final_dmcn_no_ne_reset", "dmcn_v2", 4, True),
    ]:
        cfg = BoidsLocalConfig(
            substrate=sub, n_spine_scales=n_sp, lr=0.06, pred_lr_gen=0.09, pred_settle_steps=3,
            pred_settle_lr=0.25, ne_reset_thresh=2.2, ne_reset_streak=2, ne_rebabble_steps=22,
            ne_gen_decay=0.55, ne_lr_cap=1.25, efference_norm_floor=0.30, ne_min_abs_surprise=0.35,
            ablate_ne_reset=abl_ne, ablate_sensory_conditioning=True, seed=seed,
        )
        m = BioBoidsFinalLearner([3, 16], cfg, pred_dim_0=2, is_classifier=False, device=cpu)
        rng_m = np.random.default_rng(seed + 6320)
        prev_in: List[Optional[torch.Tensor]] = [None]
        rb_box = [False]

        def step_1d(t: int, o: np.ndarray, _m=m, _rng=rng_m, _prev=prev_in, _rb=rb_box) -> float:
            pv_now = torch.tensor([[o[0], o[1]]], dtype=torch.float32)
            if _prev[0] is not None:
                _, _, in_rb = _m.online_predictive_step(_prev[0].unsqueeze(0), pv_now, dt=1.0, allow_reset_reflex=(t >= 60))
                _rb[0] = in_rb
            if t < 50 or _rb[0]:
                a_ch = float(_rng.uniform(-0.85, 0.85))
            else:
                g_t = float(o[3])
                best_a, best_c = 0.0, 1e9
                for a_c in cand_actions:
                    xin = torch.tensor([o[0], o[1], float(a_c.item())], dtype=torch.float32)
                    cost = abs(float(_m.predict_local_obs(xin, dt=1.0, stateless_eval=True)[0].item()) - g_t)
                    if cost < best_c:
                        best_c, best_a = cost, float(a_c.item())
                a_ch = float(np.clip(best_a + _rng.normal(0.0, 0.05), -1.0, 1.0))
            _prev[0] = torch.tensor([o[0], o[1], a_ch], dtype=torch.float32)
            return a_ch

        res[name] = _run_damped_embodied_episode(seed, step_1d)
    return res


def eval_v8_taskC2_seed(seed: int) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    cpu = torch.device("cpu")
    cand_2d = torch.tensor([[ax, ay] for ax in (-1.0, 0.0, 1.0) for ay in (-1.0, 0.0, 1.0)], dtype=torch.float32)
    res: Dict[str, Dict[str, float]] = {
        "ctrl_zero_action": _run_2d_embodied_episode(seed, lambda t, o: np.zeros(2)),
        "ctrl_fixed_p_2d": _run_2d_embodied_episode(
            seed, lambda t, o: np.clip(1.8 * np.array([o[4] - o[0], o[5] - o[1]]), -1.0, 1.0)
        ),
    }

    # Fair Online Backprop 2D baselines: WITHOUT NE Reset vs WITH EXACT SAME NE Reset Reflex!
    for use_ne in (False, True):
        seed_all(seed + 6410)
        bp_net = nn.Sequential(nn.Linear(6, 24), nn.Tanh(), nn.Linear(24, 4))
        bp_opt = torch.optim.Adam(bp_net.parameters(), lr=0.04)
        bp_rng = np.random.default_rng(seed + 6411)
        ne_bp = EfferenceNEResetController(ne_rebabble_steps=24, ablate_ne_reset=(not use_ne))
        bp_prev: List[Optional[torch.Tensor]] = [None]
        rb_box = [False]

        def bp_step_2d(t: int, o: np.ndarray, _net=bp_net, _opt=bp_opt, _rng=bp_rng, _ne=ne_bp, _prev=bp_prev, _rb=rb_box) -> np.ndarray:
            pv_now = torch.tensor([[o[0], o[1], o[2], o[3]]], dtype=torch.float32)
            if _prev[0] is not None:
                with torch.no_grad():
                    p0 = _net(_prev[0].unsqueeze(0))
                    err_rms = float(torch.sqrt(((pv_now - p0) ** 2).mean() + 1e-12).item())
                    targ_rms = float(torch.sqrt((pv_now ** 2).mean() + 1e-12).item())
                    _, fired, in_rb = _ne.step(err_rms, targ_rms, allow_reset_reflex=(t >= 70))
                    _rb[0] = in_rb
                    if fired:
                        _net[2].weight.mul_(0.55)
                        _net[2].bias.mul_(0.55)
                pred = _net(_prev[0].unsqueeze(0))
                loss = ((pred - pv_now) ** 2).mean()
                _opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(_net.parameters(), 2.0)
                _opt.step()

            if t < 60 or _rb[0]:
                a_ch = _rng.uniform(-0.85, 0.85, size=2)
            else:
                with torch.no_grad():
                    pv_rep = pv_now.expand(9, 4)
                    preds = _net(torch.cat([pv_rep, cand_2d], dim=1))[:, :2]
                    g_t = torch.tensor([[o[4], o[5]]], dtype=torch.float32)
                    best_idx = int(torch.argmin(torch.linalg.norm(preds - g_t, dim=1)).item())
                    a_ch = np.clip(cand_2d[best_idx].numpy() + _rng.normal(0.0, 0.05, size=2), -1.0, 1.0)
            _prev[0] = torch.tensor([o[0], o[1], o[2], o[3], float(a_ch[0]), float(a_ch[1])], dtype=torch.float32)
            return a_ch

        key = "base_online_backprop_2d_with_ne" if use_ne else "base_online_backprop_2d_no_ne"
        res[key] = _run_2d_embodied_episode(seed, bp_step_2d)

    for name, sub, n_sp, abl_ne in [
        ("bioboids_final_regular", "regular", 0, False),
        ("bioboids_final_dmcn_v2", "dmcn_v2", 4, False),
        ("abl_final_dmcn_no_ne_reset", "dmcn_v2", 4, True),
    ]:
        cfg = BoidsLocalConfig(
            substrate=sub, n_spine_scales=n_sp, lr=0.06, pred_lr_gen=0.09, pred_settle_steps=3,
            pred_settle_lr=0.25, ne_reset_thresh=2.2, ne_reset_streak=2, ne_rebabble_steps=24,
            ne_gen_decay=0.55, ne_lr_cap=1.25, efference_norm_floor=0.30, ne_min_abs_surprise=0.35,
            ablate_ne_reset=abl_ne, ablate_sensory_conditioning=True, seed=seed,
        )
        m = BioBoidsFinalLearner([6, 24], cfg, pred_dim_0=4, is_classifier=False, device=cpu)
        rng_m = np.random.default_rng(seed + 6420)
        prev_in: List[Optional[torch.Tensor]] = [None]
        rb_box = [False]

        def step_2d(t: int, o: np.ndarray, _m=m, _rng=rng_m, _prev=prev_in, _rb=rb_box) -> np.ndarray:
            pv_now = torch.tensor([[o[0], o[1], o[2], o[3]]], dtype=torch.float32)
            if _prev[0] is not None:
                _, _, in_rb = _m.online_predictive_step(_prev[0].unsqueeze(0), pv_now, dt=1.0, allow_reset_reflex=(t >= 70))
                _rb[0] = in_rb
            if t < 60 or _rb[0]:
                a_ch = _rng.uniform(-0.85, 0.85, size=2)
            else:
                g_t = torch.tensor([o[4], o[5]], dtype=torch.float32)
                best_idx, best_d = 4, 1e9
                for idx_c in range(9):
                    xin = torch.tensor(
                        [o[0], o[1], o[2], o[3], float(cand_2d[idx_c, 0].item()), float(cand_2d[idx_c, 1].item())],
                        dtype=torch.float32,
                    )
                    d_val = float(torch.linalg.norm(_m.predict_local_obs(xin, dt=1.0, stateless_eval=True)[:2] - g_t).item())
                    if d_val < best_d:
                        best_d, best_idx = d_val, idx_c
                a_ch = np.clip(cand_2d[best_idx].numpy() + _rng.normal(0.0, 0.05, size=2), -1.0, 1.0)
            _prev[0] = torch.tensor([o[0], o[1], o[2], o[3], float(a_ch[0]), float(a_ch[1])], dtype=torch.float32)
            return a_ch

        res[name] = _run_2d_embodied_episode(seed, step_2d)
    return res


# =============================================================================
# TASK D: Non-Stationary Stream + 5x Gain Shock
# =============================================================================
def eval_v8_taskD_seed(seed: int) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    cpu = torch.device("cpu")
    y = generate_task4_stream(seed)
    y_curr, y_next = y[:-1], y[1:]
    pre_sl, imm_sl, post_sl = slice(150, 300), slice(305, 360), slice(360, 600)

    def score_preds(p_arr: np.ndarray) -> Dict[str, float]:
        return {
            "pre_nmse": _nmse(p_arr[pre_sl], y_next[pre_sl]),
            "imm_post_nmse": _nmse(p_arr[imm_sl], y_next[imm_sl]),
            "post_nmse": _nmse(p_arr[post_sl], y_next[post_sl]),
        }

    res: Dict[str, Dict[str, float]] = {"ctrl_persistence": score_preds(y_curr)}
    k_taps = 8
    w_ar = np.zeros(k_taps + 1, dtype=np.float64)
    p_inv = np.eye(k_taps + 1, dtype=np.float64) * 10.0
    buf = np.zeros(k_taps, dtype=np.float64)
    ar_preds = np.zeros_like(y_next)
    for t in range(len(y_curr)):
        buf = np.roll(buf, 1)
        buf[0] = float(y_curr[t])
        phi = np.concatenate([buf, [1.0]])
        pred = float(w_ar @ phi)
        ar_preds[t] = float(np.clip(pred, -50.0, 50.0))
        err = float(y_next[t]) - pred
        k_gain = (p_inv @ phi) / (0.985 + float(phi @ p_inv @ phi))
        w_ar = w_ar + k_gain * err
        p_inv = (p_inv - np.outer(k_gain, phi @ p_inv)) / 0.985
    res["base_online_ar8_rls"] = score_preds(ar_preds)

    for name, sub, n_sp in [("bioboids_final_regular", "regular", 0), ("bioboids_final_dmcn_v2", "dmcn_v2", 4)]:
        cfg = BoidsLocalConfig(
            substrate=sub, n_spine_scales=n_sp, lr=0.10, pred_lr_gen=0.15,
            pred_settle_steps=3, pred_settle_lr=0.25, ne_lr_cap=1.25, seed=seed,
        )
        m = BioBoidsFinalLearner([1, 16], cfg, pred_dim_0=1, is_classifier=False, device=cpu)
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
            m.online_predictive_step(xt.unsqueeze(0), torch.tensor([[targ_norm]], dtype=torch.float32), dt=1.0, allow_reset_reflex=False)
        res[name] = score_preds(preds)
    return res


# =============================================================================
# TASK E: 96-Neuron 3-Task Rotated Digits CL vs. Adam, SI, & EWC (Oracle Boundary)
# =============================================================================
def eval_v8_taskE_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    tasks = generate_rotated_digits_tasks(seed)
    epochs_per_task = 15
    res: Dict[str, Dict[str, float]] = {}

    if include_controls:
        # 1. Naive Backprop Adam CL
        res["base_backprop_adam_cl_96"] = run_backprop_si_cl(tasks, hidden_dim=96, epochs_per_task=epochs_per_task, c_si=0.0, seed=seed)
        # 2. Boundary-Free Backprop Synaptic Intelligence (SI)
        res["base_backprop_si_cl_96"] = run_backprop_si_cl(tasks, hidden_dim=96, epochs_per_task=epochs_per_task, c_si=hp["taskE_si_c"], seed=seed)
        # 3. Task-Boundary-Oracle Backprop Online EWC
        res["base_backprop_ewc_oracle_boundary_96"] = run_backprop_ewc_oracle_boundary_cl(
            tasks, hidden_dim=96, epochs_per_task=epochs_per_task, lam_ewc=hp["taskE_ewc_lam"], seed=seed
        )

    variants = [
        ("bioboids_final_regular_96", "regular", False),
        ("bioboids_final_dmcn_v2_96", "dmcn_v2", False),
    ]
    if include_controls:
        variants.append(("abl_final_dmcn_no_consol_96", "dmcn_v2", True))

    for name, sub, abl_cons in variants:
        cfg = BoidsLocalConfig(
            substrate=sub, n_spine_scales=0, lr=hp["taskE_lr"], babble_std=0.16,
            pred_aux_weight=0.0, step_mode="raw", consol_rate=0.06,
            consol_stiffness=hp["taskE_stiffness"], consol_anchor_pull=hp["taskE_pull"],
            ablate_consolidation=abl_cons, seed=seed,
        )
        m = BioBoidsFinalLearner([64, 96, 10], cfg, is_classifier=True)
        gen = torch.Generator(device="cpu").manual_seed(seed + 5500)
        for x_tr, y_tr, _, _ in tasks:
            for _ in range(epochs_per_task):
                perm = torch.randperm(x_tr.shape[0], generator=gen)
                for i in range(0, x_tr.shape[0], 64):
                    idx = perm[i : i + 64]
                    xb, yb = x_tr[idx], y_tr[idx]

                    def score_fn(logits: torch.Tensor, _yb=yb) -> torch.Tensor:
                        return torch.log_softmax(logits, dim=1).gather(1, _yb.unsqueeze(1)).squeeze(1)

                    m.local_batch_step(xb, score_fn)
        accs = [float((m(xe, stateless_eval=True).argmax(dim=1) == ye).float().mean().item() * 100.0) for _, _, xe, ye in tasks]
        res[name] = {"t0_ret": accs[0], "t1_acc": accs[1], "t2_acc": accs[2], "avg_acc": float(np.mean(accs))}
    return res


# =============================================================================
# TASK F: FULL Official 60,000-Train / 10,000-Test Fashion-MNIST (GPU!)
# =============================================================================
_FULL_FMNIST_GPU: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def load_full_fmnist(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = str(device)
    if key not in _FULL_FMNIST_GPU:
        x_tr, y_tr, x_te, y_te = _load_fmnist_raw()
        mean_tr = x_tr.mean(axis=0, keepdims=True)
        x_tr_c = (x_tr - mean_tr).copy()
        x_te_c = (x_te - mean_tr).copy()
        _FULL_FMNIST_GPU[key] = (
            torch.from_numpy(x_tr_c).to(device),
            torch.from_numpy(y_tr).to(device),
            torch.from_numpy(x_te_c).to(device),
            torch.from_numpy(y_te).to(device),
        )
    return _FULL_FMNIST_GPU[key]


def eval_v8_taskF_full_seed(
    seed: int,
    hp: Dict[str, Any],
    device: torch.device,
    include_controls: bool = True,
) -> Dict[str, float]:
    seed_all(seed)
    x_tr, y_tr, x_te, y_te = load_full_fmnist(device)
    h_dims = [128]
    epochs = 25
    bsz = 256
    out: Dict[str, float] = {}

    if include_controls:
        maj = int(torch.bincount(y_tr).argmax().item())
        out["ctrl_majority"] = float((y_te == maj).float().mean().item() * 100.0)
        out["ctrl_blind"] = _train_local_readout_acc(
            torch.zeros_like(x_tr), y_tr, torch.zeros_like(x_te), y_te, 10, seed, epochs=15, batch_size=bsz
        )
        out["base_linear_delta"] = _train_local_readout_acc(
            x_tr, y_tr, x_te, y_te, 10, seed, epochs=25, batch_size=bsz, lr=0.05
        )
        cfg_u = BoidsLocalConfig(substrate="dmcn_v2", n_spine_scales=0, seed=seed)
        m_u = Boids3Learner([784, 128], cfg_u, device=device)
        out["ctrl_untrained_dmcn_readout"] = _train_local_readout_acc(
            m_u(x_tr), y_tr, m_u(x_te), y_te, 10, seed, epochs=25, batch_size=bsz, lr=0.05
        )
        out["base_backprop_mlp"] = _run_backprop_mlp(
            x_tr, y_tr, x_te, y_te, h_dims, 10, seed, epochs=epochs, batch_size=bsz, lr=1e-3
        )

    for sub in ("regular", "dmcn_v2"):
        cfg_raw = BoidsLocalConfig(
            substrate=sub, n_spine_scales=0, lr=hp["taskF_lr_raw"], babble_std=0.15,
            pred_aux_weight=0.0, step_mode="raw", ablate_consolidation=True, seed=seed,
        )
        out[f"bioboids_final_{sub}_raw"] = _run_final_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 10, cfg_raw, epochs=epochs, batch_size=bsz
        )

    if include_controls:
        # Side-by-side demonstration of the 1/sqrt(v) sparse-vision trap on full 60k Fashion-MNIST
        cfg_adam = BoidsLocalConfig(
            substrate="dmcn_v2", n_spine_scales=0, lr=0.005, babble_std=0.15,
            pred_aux_weight=0.0, step_mode="adam", ablate_consolidation=True, seed=seed,
        )
        out["bioboids_final_dmcn_v2_adam"] = _run_final_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 10, cfg_adam, epochs=epochs, batch_size=bsz
        )
    return out


def _worker_v8_cpu_seed(args: Tuple[int, Dict[str, Any]]):
    seed, hp = args
    torch.set_num_threads(1)
    return (
        seed,
        eval_v8_taskA_seed(seed),
        eval_v8_taskB_seed(seed),
        eval_v8_taskC1_seed(seed),
        eval_v8_taskC2_seed(seed),
        eval_v8_taskD_seed(seed),
        eval_v8_taskE_seed(seed, hp, include_controls=True),
    )


def run_v8_tuning(fmnist_device: torch.device) -> Dict[str, Any]:
    """Fair validation tuning for BOTH BioBoidsFinal AND SI/EWC baselines on seeds [100..102]."""
    t0 = time.perf_counter()
    log: Dict[str, Any] = {"tuning_seeds": TUNING_SEEDS, "trials": []}
    best_hp = dict(DEFAULT_V8_HPARAMS)

    # 1. Tune Backprop SI baseline fairly (4 configs)
    best_s = -1e9
    for c_si in [0.5, 2.0, 8.0, 25.0]:
        vals = [run_backprop_si_cl(generate_rotated_digits_tasks(s), c_si=c_si, seed=s)["avg_acc"] for s in TUNING_SEEDS]
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskE_si_baseline", "c_si": c_si, "val_avg_acc": sc})
        if sc > best_s:
            best_s, best_hp["taskE_si_c"] = sc, c_si
    print(f"[V8-TUNE] Backprop SI done ({time.perf_counter()-t0:.1f}s), best_avg={best_s:.2f}% (c_si={best_hp['taskE_si_c']})", flush=True)

    # 2. Tune Backprop EWC (boundary oracle) baseline fairly (4 configs)
    best_s = -1e9
    for lam in [20.0, 100.0, 400.0, 1500.0]:
        vals = [run_backprop_ewc_oracle_boundary_cl(generate_rotated_digits_tasks(s), lam_ewc=lam, seed=s)["avg_acc"] for s in TUNING_SEEDS]
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskE_ewc_baseline", "lam_ewc": lam, "val_avg_acc": sc})
        if sc > best_s:
            best_s, best_hp["taskE_ewc_lam"] = sc, lam
    print(f"[V8-TUNE] Backprop EWC done ({time.perf_counter()-t0:.1f}s), best_avg={best_s:.2f}% (lam={best_hp['taskE_ewc_lam']})", flush=True)

    # 3. Tune BioBoidsFinal Task E consolidation (4 configs)
    best_s = -1e9
    for lr, stiff, pull in [(0.03, 10.0, 0.06), (0.04, 15.0, 0.08), (0.04, 25.0, 0.12), (0.05, 18.0, 0.10)]:
        hp_try = dict(best_hp, taskE_lr=lr, taskE_stiffness=stiff, taskE_pull=pull)
        vals = [eval_v8_taskE_seed(s, hp_try, include_controls=False)["bioboids_final_dmcn_v2_96"]["avg_acc"] for s in TUNING_SEEDS]
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskE_bioboids", "lr": lr, "stiffness": stiff, "pull": pull, "val_avg_acc": sc})
        if sc > best_s:
            best_s = sc
            best_hp["taskE_lr"], best_hp["taskE_stiffness"], best_hp["taskE_pull"] = lr, stiff, pull
    print(f"[V8-TUNE] BioBoidsFinal TaskE done ({time.perf_counter()-t0:.1f}s), best_avg={best_s:.2f}%", flush=True)

    # 4. Tune BioBoidsFinal Full 60k Fashion-MNIST lr (3 configs on GPU)
    best_s = -1e9
    for lr in [0.025, 0.04, 0.06]:
        hp_try = dict(best_hp, taskF_lr_raw=lr)
        vals = [eval_v8_taskF_full_seed(s, hp_try, fmnist_device, include_controls=False)["bioboids_final_dmcn_v2_raw"] for s in TUNING_SEEDS]
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskF_full60k", "lr": lr, "val_dmcn_acc": sc})
        if sc > best_s:
            best_s, best_hp["taskF_lr_raw"] = sc, lr
    print(f"[V8-TUNE] Full 60k Fashion-MNIST done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}%", flush=True)

    log["selected_hparams"] = best_hp
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta_tune = build_meta(
        exp_id=EXP_ID, seeds=TEST_SEEDS, tuning_seeds=TUNING_SEEDS,
        config={"purpose": "validation_tuning", "selected_hparams": best_hp, "fmnist_device": str(fmnist_device)},
        repo_root=REPO_ROOT,
    )
    write_results(RESULTS_DIR / "tuning_log.json", log, meta_tune)
    print("[V8-TUNE] Selected hparams:", json.dumps(best_hp, indent=2), flush=True)
    return best_hp


def run_v8_test(workers: int, fmnist_device: torch.device) -> None:
    t0 = time.perf_counter()
    tune_file = RESULTS_DIR / "tuning_log.json"
    hp = json.loads(tune_file.read_text(encoding="utf-8"))["selected_hparams"] if tune_file.exists() else dict(DEFAULT_V8_HPARAMS)

    tA: Dict[str, List[float]] = {}
    tB: Dict[str, List[float]] = {}
    tC1: Dict[str, Dict[str, List[float]]] = {}
    tC2: Dict[str, Dict[str, List[float]]] = {}
    tD: Dict[str, Dict[str, List[float]]] = {}
    tE: Dict[str, Dict[str, List[float]]] = {}
    tF: Dict[str, List[float]] = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        ordered = list(ex.map(_worker_v8_cpu_seed, [(s, hp) for s in TEST_SEEDS]))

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
            tE.setdefault(k, {"t0_ret": [], "t1_acc": [], "t2_acc": [], "avg_acc": []})
            for m, v in d.items():
                tE[k][m].append(v)
    print(f"[V8-TEST] Completed CPU tasks A/B/C1/C2/D/E ({time.perf_counter()-t0:.1f}s)", flush=True)

    for idx, s in enumerate(TEST_SEEDS):
        rF = eval_v8_taskF_full_seed(s, hp, fmnist_device, include_controls=True)
        for k, v in rF.items():
            tF.setdefault(k, []).append(v)
        if (idx + 1) % 5 == 0 or idx == 0:
            print(f"[V8-TEST] TaskF Full 60k Fashion-MNIST {idx+1}/{len(TEST_SEEDS)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    payload: Dict[str, Any] = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "fmnist_device": str(fmnist_device),
        "selected_hparams": hp,
        "taskA_distractor_xor_acc_pct": {k: summarize(v) for k, v in sorted(tA.items())},
        "taskB_depth4_digits_acc_pct": {k: summarize(v) for k, v in sorted(tB.items())},
        "taskC1_1d_polarity_flip_mae": {k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tC1.items())},
        "taskC2_2d_inversion_err": {k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tC2.items())},
        "taskD_stream_shock_nmse": {k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tD.items())},
        "taskE_cl_96_vs_si_ewc_pct": {k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tE.items())},
        "taskF_full60k_fmnist_acc_pct": {k: summarize(v) for k, v in sorted(tF.items())},
    }
    meta = build_meta(
        exp_id=EXP_ID, seeds=TEST_SEEDS, tuning_seeds=TUNING_SEEDS,
        config={"hparams": hp, "workers": workers, "fmnist_device": str(fmnist_device)},
        repo_root=REPO_ROOT,
    )
    out_path = write_results(RESULTS_DIR / "results.json", payload, meta)
    print(f"\n[V8-TEST] Wrote compliant 20-seed paper results to {out_path} in {payload['elapsed_sec']}s\n", flush=True)

    print("=== TASK A: Distractor Noisy XOR (Raw vs Adam Dichotomy) ===")
    for k, s in payload["taskA_distractor_xor_acc_pct"].items():
        print(f"  {k:34s}: {s['mean']:6.2f}% +/- {s['ci95']:5.2f}% (SD {s['sd']:5.2f})")

    print("\n=== TASK B: Depth-4 Digits 10-Class ===")
    for k, s in payload["taskB_depth4_digits_acc_pct"].items():
        print(f"  {k:34s}: {s['mean']:6.2f}% +/- {s['ci95']:5.2f}% (SD {s['sd']:5.2f})")

    print("\n=== TASK C1: 1D Polarity Flip (incl. Online Backprop + NE Reset!) ===")
    for k, d in payload["taskC1_1d_polarity_flip_mae"].items():
        pre, imm, post = d["pre_mae"], d["imm_post_mae"], d["post_mae"]
        rec = sum(v < 0.35 for v in post["values"])
        print(f"  {k:34s}: pre {pre['mean']:.3f} | imm {imm['mean']:.3f} | steady {post['mean']:.3f} +/- {post['ci95']:.3f} | rec(<0.35): {rec:2d}/20")

    print("\n=== TASK C2: 2D Motor Inversion (incl. Online Backprop + NE Reset!) ===")
    for k, d in payload["taskC2_2d_inversion_err"].items():
        pre, imm, post = d["pre_err"], d["imm_post_err"], d["post_err"]
        rec = sum(v < 0.45 for v in post["values"])
        print(f"  {k:34s}: pre {pre['mean']:.3f} | imm {imm['mean']:.3f} | steady {post['mean']:.3f} +/- {post['ci95']:.3f} | rec(<0.45): {rec:2d}/20")

    print("\n=== TASK D: Non-Stationary Stream + Gain Shock (NMSE) ===")
    for k, d in payload["taskD_stream_shock_nmse"].items():
        pre, imm, post = d["pre_nmse"], d["imm_post_nmse"], d["post_nmse"]
        print(f"  {k:34s}: pre {pre['mean']:.4f} | imm {imm['mean']:.4f} +/- {imm['ci95']:.4f} | steady {post['mean']:.4f} +/- {post['ci95']:.4f}")

    print("\n=== TASK E: 96-Neuron 3-Task CL vs. Backprop Adam, SI, & EWC ===")
    for k, d in payload["taskE_cl_96_vs_si_ewc_pct"].items():
        t0r, t1a, t2a, avg = d["t0_ret"], d["t1_acc"], d["t2_acc"], d["avg_acc"]
        print(f"  {k:34s}: T0 {t0r['mean']:5.2f}% | T1 {t1a['mean']:5.2f}% | T2 {t2a['mean']:5.2f}% | Avg {avg['mean']:5.2f}% +/- {avg['ci95']:4.2f}%")

    print("\n=== TASK F: FULL Official 60,000-Train / 10,000-Test Fashion-MNIST ===")
    for k, s in payload["taskF_full60k_fmnist_acc_pct"].items():
        print(f"  {k:34s}: {s['mean']:6.2f}% +/- {s['ci95']:5.2f}% (SD {s['sd']:5.2f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["tune", "test", "both"], default="both")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cpu-fmnist", action="store_true")
    args = ap.parse_args()
    fmnist_dev = torch.device("cpu" if args.cpu_fmnist or not torch.cuda.is_available() else "cuda")
    print(f"[ENV] Full 60k Fashion-MNIST device: {fmnist_dev}", flush=True)
    if args.mode in ("tune", "both"):
        run_v8_tuning(fmnist_dev)
    if args.mode in ("test", "both"):
        run_v8_test(workers=args.workers, fmnist_device=fmnist_dev)


if __name__ == "__main__":
    main()
