"""Pre-registered v7 grand unified benchmark evaluating `BioBoids-v7`.

Evaluates the distilled 5-rule strictly local, backpropagation-free learning law
(`BioBoidsV7Learner`: Pure CaMKII Synaptic Momentum + Distributed Mushroom-Spine
Consolidation + Absolute-Floored Efference NE Reset + Local Predictive Coding +
Homeostasis) across ALL 7 benchmarks on BOTH Regular Point Neurons and `DMCNv2`
Dendritic Neurons (zero changes to neuron architecture!):

  - Task A:  8D Distractor Noisy XOR (6x noise distractors)
  - Task B:  Depth-4 10-Class Handwritten Digits ([64, 64, 48, 32, 10])
  - Task C1: 1D Damped Embodied Square-Wave Polarity Flip
  - Task C2: 2D Embodied Reaching + 180-deg Motor Inversion
  - Task D:  Non-Stationary Continuous Stream + 5x Gain & Frequency Shock
  - Task E:  Parameter-Matched 96-Neuron 3-Task Rotated Digits CL (0 replay, 0 task IDs)
  - Task F:  Real 784D (28x28) Fashion-MNIST 10-Class Scaling Test (404k synapses, GPU)

Pre-registration: `results/boids_local_learning_v7/PREREG.md`.

Usage:
    python -u rpn/benchmarks/boids_local_learning_v7_benchmark.py --mode both --workers 6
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
from rpn.benchmarks.boids_local_learning_v5_benchmark import generate_taskF_fmnist_data
from rpn.dmcn_v2.local_boids import (
    BioBoidsV7Learner,
    Boids3Learner,
    BoidsLocalConfig,
)

EXP_ID = "boids_local_learning_v7"
RESULTS_DIR = REPO_ROOT / "results" / EXP_ID

DEFAULT_V7_HPARAMS: Dict[str, Any] = {
    "taskA_lr": 0.16,
    "taskA_beta": 0.85,
    "taskB_lr": 0.04,
    "taskB_beta": 0.85,
    "taskC1_lr": 0.06,
    "taskC2_lr": 0.06,
    "taskD_lr": 0.10,
    "taskE_lr": 0.04,
    "taskE_beta": 0.85,
    "taskE_stiffness": 10.0,
    "taskE_pull": 0.08,
    "taskF_lr": 0.04,
    "taskF_beta": 0.85,
}


def _run_v7_classification(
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
    model = BioBoidsV7Learner(dims, cfg, is_classifier=True, device=x_tr.device)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 971)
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


def eval_v7_taskA_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, float]:
    seed_all(seed)
    cpu = torch.device("cpu")
    x_tr, y_tr, x_te, y_te = generate_task1_data(seed, cpu)
    out: Dict[str, float] = {}
    if include_controls:
        maj = int(torch.bincount(y_tr).argmax().item())
        out["ctrl_majority"] = float((y_te == maj).float().mean().item() * 100.0)
        out["ctrl_blind"] = _train_local_readout_acc(
            torch.zeros_like(x_tr), y_tr, torch.zeros_like(x_te), y_te, 2, seed
        )
        out["base_backprop_mlp"] = _run_backprop_mlp(x_tr, y_tr, x_te, y_te, [24], 2, seed, epochs=150)

    for sub in ("regular", "dmcn_v2"):
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=0,
            lr=hp["taskA_lr"],
            babble_std=0.25,
            pred_aux_weight=0.0,
            camkii_momentum=hp["taskA_beta"],
            ablate_consolidation=True,
            seed=seed,
        )
        out[f"bioboids_v7_{sub}"] = _run_v7_classification(x_tr, y_tr, x_te, y_te, [24], 2, cfg, epochs=150)

    if include_controls:
        cfg_nm = BoidsLocalConfig(
            substrate="dmcn_v2",
            n_spine_scales=0,
            lr=0.16,
            babble_std=0.25,
            pred_aux_weight=0.0,
            ablate_momentum=True,
            ablate_consolidation=True,
            seed=seed,
        )
        out["abl_v7_dmcn_no_momentum"] = _run_v7_classification(x_tr, y_tr, x_te, y_te, [24], 2, cfg_nm, epochs=150)
    return out


def eval_v7_taskB_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, float]:
    seed_all(seed)
    cpu = torch.device("cpu")
    x_tr, y_tr, x_te, y_te = generate_task2_data(seed, cpu)
    h_dims = [64, 48, 32]
    out: Dict[str, float] = {}
    if include_controls:
        maj = int(torch.bincount(y_tr).argmax().item())
        out["ctrl_majority"] = float((y_te == maj).float().mean().item() * 100.0)
        out["ctrl_blind"] = _train_local_readout_acc(
            torch.zeros_like(x_tr), y_tr, torch.zeros_like(x_te), y_te, 10, seed, epochs=60
        )
        out["base_backprop_depth4_mlp"] = _run_backprop_mlp(x_tr, y_tr, x_te, y_te, h_dims, 10, seed, epochs=40, lr=3e-3)

    for sub in ("regular", "dmcn_v2"):
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=0,
            lr=hp["taskB_lr"],
            babble_std=0.15,
            pred_aux_weight=0.0,
            camkii_momentum=hp["taskB_beta"],
            ablate_consolidation=True,
            seed=seed,
        )
        out[f"bioboids_v7_{sub}"] = _run_v7_classification(x_tr, y_tr, x_te, y_te, h_dims, 10, cfg, epochs=40)

    if include_controls:
        cfg_nm = BoidsLocalConfig(
            substrate="dmcn_v2",
            n_spine_scales=0,
            lr=0.03,
            babble_std=0.15,
            pred_aux_weight=0.0,
            ablate_momentum=True,
            ablate_consolidation=True,
            seed=seed,
        )
        out["abl_v7_dmcn_no_momentum"] = _run_v7_classification(x_tr, y_tr, x_te, y_te, h_dims, 10, cfg_nm, epochs=40)
    return out


def eval_v7_taskC1_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    cpu = torch.device("cpu")
    cand_actions = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float32)
    res: Dict[str, Dict[str, float]] = {}

    if include_controls:
        res["ctrl_zero_action"] = _run_damped_embodied_episode(seed, lambda t, o: 0.0)
        res["ctrl_fixed_p"] = _run_damped_embodied_episode(seed, lambda t, o: float(np.clip(1.8 * o[2], -1.0, 1.0)))

    variants = [
        ("bioboids_v7_regular", "regular", 0, False),
        ("bioboids_v7_dmcn_v2", "dmcn_v2", 4, False),
    ]
    if include_controls:
        variants.append(("abl_v7_dmcn_no_ne_reset", "dmcn_v2", 4, True))

    for name, sub, n_sp, abl_ne in variants:
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=n_sp,
            lr=hp["taskC1_lr"],
            pred_lr_gen=hp["taskC1_lr"] * 1.5,
            pred_settle_steps=3,
            pred_settle_lr=0.25,
            ne_reset_thresh=2.2,
            ne_reset_streak=2,
            ne_rebabble_steps=22,
            ne_gen_decay=0.55,
            ne_lr_cap=1.25,
            efference_norm_floor=0.30,
            ne_min_abs_surprise=0.35,
            ablate_ne_reset=abl_ne,
            ablate_sensory_conditioning=True,
            seed=seed,
        )
        m = BioBoidsV7Learner([3, 16], cfg, pred_dim_0=2, is_classifier=False, device=cpu)
        rng_m = np.random.default_rng(seed + 3790)
        prev_in: List[Optional[torch.Tensor]] = [None]
        rebabble_box = [False]

        def step_1d(t: int, o: np.ndarray, _m=m, _rng=rng_m, _prev=prev_in, _rb=rebabble_box) -> float:
            pv_now = torch.tensor([[o[0], o[1]]], dtype=torch.float32)
            if _prev[0] is not None:
                _, _, in_rb = _m.online_predictive_step(
                    _prev[0].unsqueeze(0), pv_now, dt=1.0, allow_reset_reflex=(t >= 60)
                )
                _rb[0] = in_rb
            if t < 50 or _rb[0]:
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

        res[name] = _run_damped_embodied_episode(seed, step_1d)
    return res


def eval_v7_taskC2_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    cpu = torch.device("cpu")
    cand_2d = torch.tensor(
        [[ax, ay] for ax in (-1.0, 0.0, 1.0) for ay in (-1.0, 0.0, 1.0)], dtype=torch.float32
    )
    res: Dict[str, Dict[str, float]] = {}

    if include_controls:
        res["ctrl_zero_action"] = _run_2d_embodied_episode(seed, lambda t, o: np.zeros(2))
        res["ctrl_fixed_p_2d"] = _run_2d_embodied_episode(
            seed, lambda t, o: np.clip(1.8 * np.array([o[4] - o[0], o[5] - o[1]]), -1.0, 1.0)
        )

    variants = [
        ("bioboids_v7_regular", "regular", 0, False),
        ("bioboids_v7_dmcn_v2", "dmcn_v2", 4, False),
    ]
    if include_controls:
        variants.append(("abl_v7_dmcn_no_ne_reset", "dmcn_v2", 4, True))

    for name, sub, n_sp, abl_ne in variants:
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=n_sp,
            lr=hp["taskC2_lr"],
            pred_lr_gen=hp["taskC2_lr"] * 1.5,
            pred_settle_steps=3,
            pred_settle_lr=0.25,
            ne_reset_thresh=2.2,
            ne_reset_streak=2,
            ne_rebabble_steps=24,
            ne_gen_decay=0.55,
            ne_lr_cap=1.25,
            efference_norm_floor=0.30,
            ne_min_abs_surprise=0.35,
            ablate_ne_reset=abl_ne,
            ablate_sensory_conditioning=True,
            seed=seed,
        )
        m = BioBoidsV7Learner([6, 24], cfg, pred_dim_0=4, is_classifier=False, device=cpu)
        rng_m = np.random.default_rng(seed + 3990)
        prev_in: List[Optional[torch.Tensor]] = [None]
        rebabble_box = [False]

        def step_2d(t: int, o: np.ndarray, _m=m, _rng=rng_m, _prev=prev_in, _rb=rebabble_box) -> np.ndarray:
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
                best_idx, best_d = 4, 1e9
                for idx_c in range(9):
                    xin = torch.tensor(
                        [o[0], o[1], o[2], o[3], float(cand_2d[idx_c, 0].item()), float(cand_2d[idx_c, 1].item())],
                        dtype=torch.float32,
                    )
                    p_hat = _m.predict_local_obs(xin, dt=1.0, stateless_eval=True)[:2]
                    d_val = float(torch.linalg.norm(p_hat - g_t).item())
                    if d_val < best_d:
                        best_d, best_idx = d_val, idx_c
                a_ch = np.clip(cand_2d[best_idx].numpy() + _rng.normal(0.0, 0.05, size=2), -1.0, 1.0)
            _prev[0] = torch.tensor([o[0], o[1], o[2], o[3], float(a_ch[0]), float(a_ch[1])], dtype=torch.float32)
            return a_ch

        res[name] = _run_2d_embodied_episode(seed, step_2d)
    return res


def eval_v7_taskD_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    cpu = torch.device("cpu")
    y = generate_task4_stream(seed)
    y_curr, y_next = y[:-1], y[1:]
    pre_sl, imm_sl, post_sl = slice(150, 300), slice(305, 360), slice(360, 600)
    res: Dict[str, Dict[str, float]] = {}

    def score_preds(p_arr: np.ndarray) -> Dict[str, float]:
        return {
            "pre_nmse": _nmse(p_arr[pre_sl], y_next[pre_sl]),
            "imm_post_nmse": _nmse(p_arr[imm_sl], y_next[imm_sl]),
            "post_nmse": _nmse(p_arr[post_sl], y_next[post_sl]),
        }

    if include_controls:
        res["ctrl_persistence"] = score_preds(y_curr)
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

    for name, sub, n_sp in [("bioboids_v7_regular", "regular", 0), ("bioboids_v7_dmcn_v2", "dmcn_v2", 4)]:
        cfg = BoidsLocalConfig(
            substrate=sub, n_spine_scales=n_sp, lr=hp["taskD_lr"], pred_lr_gen=hp["taskD_lr"] * 1.5,
            pred_settle_steps=3, pred_settle_lr=0.25, ne_lr_cap=1.25, seed=seed,
        )
        m = BioBoidsV7Learner([1, 16], cfg, pred_dim_0=1, is_classifier=False, device=cpu)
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
            m.online_predictive_step(
                xt.unsqueeze(0), torch.tensor([[targ_norm]], dtype=torch.float32), dt=1.0, allow_reset_reflex=False
            )
        res[name] = score_preds(preds)
    return res


def eval_v7_taskE_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    tasks = generate_rotated_digits_tasks(seed)
    epochs_per_task = 15
    res: Dict[str, Dict[str, float]] = {}

    if include_controls:
        seed_all(seed + 5301)
        bp = nn.Sequential(nn.Linear(64, 96), nn.Tanh(), nn.Linear(96, 10))
        opt = torch.optim.Adam(bp.parameters(), lr=3e-3)
        loss_fn = nn.CrossEntropyLoss()
        gen = torch.Generator(device="cpu").manual_seed(seed + 5302)
        for x_tr, y_tr, _, _ in tasks:
            for _ in range(epochs_per_task):
                perm = torch.randperm(x_tr.shape[0], generator=gen)
                for i in range(0, x_tr.shape[0], 64):
                    idx = perm[i : i + 64]
                    opt.zero_grad()
                    loss_fn(bp(x_tr[idx]), y_tr[idx]).backward()
                    opt.step()
        with torch.no_grad():
            accs = [float((bp(xe).argmax(dim=1) == ye).float().mean().item() * 100.0) for _, _, xe, ye in tasks]
        res["base_backprop_adam_cl_96"] = {
            "t0_ret": accs[0], "t1_acc": accs[1], "t2_acc": accs[2], "avg_acc": float(np.mean(accs)),
        }

    variants = [
        ("bioboids_v7_regular_96", "regular", False),
        ("bioboids_v7_dmcn_v2_96", "dmcn_v2", False),
    ]
    if include_controls:
        variants.append(("abl_v7_dmcn_no_consolidation_96", "dmcn_v2", True))

    for name, sub, abl_cons in variants:
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=0,
            lr=hp["taskE_lr"],
            babble_std=0.16,
            pred_aux_weight=0.0,
            camkii_momentum=hp["taskE_beta"],
            consol_rate=0.06,
            consol_stiffness=hp["taskE_stiffness"],
            consol_anchor_pull=hp["taskE_pull"],
            ablate_consolidation=abl_cons,
            seed=seed,
        )
        m = BioBoidsV7Learner([64, 96, 10], cfg, is_classifier=True)
        gen = torch.Generator(device="cpu").manual_seed(seed + 5400)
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


def eval_v7_taskF_seed(
    seed: int,
    hp: Dict[str, Any],
    device: torch.device,
    include_controls: bool = True,
) -> Dict[str, float]:
    seed_all(seed)
    x_tr, y_tr, x_te, y_te = generate_taskF_fmnist_data(seed, device)
    h_dims = [128]
    epochs = 25
    bsz = 128
    out: Dict[str, float] = {}

    if include_controls:
        maj = int(torch.bincount(y_tr).argmax().item())
        out["ctrl_majority"] = float((y_te == maj).float().mean().item() * 100.0)
        out["ctrl_blind"] = _train_local_readout_acc(
            torch.zeros_like(x_tr), y_tr, torch.zeros_like(x_te), y_te, 10, seed, epochs=25, batch_size=bsz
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
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=0,
            lr=hp["taskF_lr"],
            babble_std=0.15,
            pred_aux_weight=0.0,
            camkii_momentum=hp["taskF_beta"],
            ablate_consolidation=True,
            seed=seed,
        )
        out[f"bioboids_v7_{sub}"] = _run_v7_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 10, cfg, epochs=epochs, batch_size=bsz
        )

    if include_controls:
        cfg_nm = BoidsLocalConfig(
            substrate="dmcn_v2",
            n_spine_scales=0,
            lr=0.03,
            babble_std=0.15,
            pred_aux_weight=0.0,
            ablate_momentum=True,
            ablate_consolidation=True,
            seed=seed,
        )
        out["abl_v7_dmcn_no_momentum"] = _run_v7_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 10, cfg_nm, epochs=epochs, batch_size=bsz
        )
    return out


def _worker_v7_cpu_seed(args: Tuple[int, Dict[str, Any]]):
    seed, hp = args
    torch.set_num_threads(1)
    return (
        seed,
        eval_v7_taskA_seed(seed, hp, include_controls=True),
        eval_v7_taskB_seed(seed, hp, include_controls=True),
        eval_v7_taskC1_seed(seed, hp, include_controls=True),
        eval_v7_taskC2_seed(seed, hp, include_controls=True),
        eval_v7_taskD_seed(seed, hp, include_controls=True),
        eval_v7_taskE_seed(seed, hp, include_controls=True),
    )


def run_v7_tuning(fmnist_device: torch.device) -> Dict[str, Any]:
    t0 = time.perf_counter()
    log: Dict[str, Any] = {"tuning_seeds": TUNING_SEEDS, "trials": []}
    best_hp = dict(DEFAULT_V7_HPARAMS)

    # Task A (4 configs)
    best_s = -1e9
    for lr, b in [(0.12, 0.80), (0.16, 0.85), (0.22, 0.88), (0.28, 0.90)]:
        hp_try = dict(best_hp, taskA_lr=lr, taskA_beta=b)
        sc = float(np.mean([eval_v7_taskA_seed(s, hp_try, include_controls=False)["bioboids_v7_dmcn_v2"] for s in TUNING_SEEDS]))
        log["trials"].append({"task": "taskA", "lr": lr, "beta": b, "val_dmcn_acc": sc})
        if sc > best_s:
            best_s, best_hp["taskA_lr"], best_hp["taskA_beta"] = sc, lr, b
    print(f"[V7-TUNE] TaskA done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}%", flush=True)

    # Task B Depth-4 (4 configs)
    best_s = -1e9
    for lr, b in [(0.03, 0.80), (0.045, 0.85), (0.06, 0.88), (0.08, 0.90)]:
        hp_try = dict(best_hp, taskB_lr=lr, taskB_beta=b)
        sc = float(np.mean([eval_v7_taskB_seed(s, hp_try, include_controls=False)["bioboids_v7_dmcn_v2"] for s in TUNING_SEEDS]))
        log["trials"].append({"task": "taskB", "lr": lr, "beta": b, "val_dmcn_acc": sc})
        if sc > best_s:
            best_s, best_hp["taskB_lr"], best_hp["taskB_beta"] = sc, lr, b
    print(f"[V7-TUNE] TaskB done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}%", flush=True)

    # Task E Continual Learning (4 configs)
    best_s = -1e9
    for lr, stiff, pull in [(0.035, 8.0, 0.06), (0.045, 12.0, 0.08), (0.055, 16.0, 0.10), (0.045, 6.0, 0.05)]:
        hp_try = dict(best_hp, taskE_lr=lr, taskE_stiffness=stiff, taskE_pull=pull)
        sc = float(np.mean([eval_v7_taskE_seed(s, hp_try, include_controls=False)["bioboids_v7_dmcn_v2_96"]["avg_acc"] for s in TUNING_SEEDS]))
        log["trials"].append({"task": "taskE", "lr": lr, "stiffness": stiff, "pull": pull, "val_avg_acc": sc})
        if sc > best_s:
            best_s, best_hp["taskE_lr"], best_hp["taskE_stiffness"], best_hp["taskE_pull"] = sc, lr, stiff, pull
    print(f"[V7-TUNE] TaskE done ({time.perf_counter()-t0:.1f}s), best_avg={best_s:.2f}%", flush=True)

    # Task F 784D Fashion-MNIST (4 configs on GPU!)
    best_s = -1e9
    for lr, b in [(0.03, 0.80), (0.045, 0.85), (0.06, 0.88), (0.08, 0.90)]:
        hp_try = dict(best_hp, taskF_lr=lr, taskF_beta=b)
        sc = float(np.mean([eval_v7_taskF_seed(s, hp_try, fmnist_device, include_controls=False)["bioboids_v7_dmcn_v2"] for s in TUNING_SEEDS]))
        log["trials"].append({"task": "taskF_fmnist", "lr": lr, "beta": b, "val_dmcn_acc": sc})
        if sc > best_s:
            best_s, best_hp["taskF_lr"], best_hp["taskF_beta"] = sc, lr, b
    print(f"[V7-TUNE] TaskF 784D Fashion-MNIST done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}%", flush=True)

    log["selected_hparams"] = best_hp
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta_tune = build_meta(
        exp_id=EXP_ID,
        seeds=TEST_SEEDS,
        tuning_seeds=TUNING_SEEDS,
        config={"purpose": "validation_tuning", "selected_hparams": best_hp, "fmnist_device": str(fmnist_device)},
        repo_root=REPO_ROOT,
    )
    write_results(RESULTS_DIR / "tuning_log.json", log, meta_tune)
    print("[V7-TUNE] Selected hparams:", json.dumps(best_hp, indent=2), flush=True)
    return best_hp


def run_v7_test(workers: int, fmnist_device: torch.device) -> None:
    t0 = time.perf_counter()
    tune_file = RESULTS_DIR / "tuning_log.json"
    hp = json.loads(tune_file.read_text(encoding="utf-8"))["selected_hparams"] if tune_file.exists() else dict(DEFAULT_V7_HPARAMS)

    tA: Dict[str, List[float]] = {}
    tB: Dict[str, List[float]] = {}
    tC1: Dict[str, Dict[str, List[float]]] = {}
    tC2: Dict[str, Dict[str, List[float]]] = {}
    tD: Dict[str, Dict[str, List[float]]] = {}
    tE: Dict[str, Dict[str, List[float]]] = {}
    tF: Dict[str, List[float]] = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        ordered = list(ex.map(_worker_v7_cpu_seed, [(s, hp) for s in TEST_SEEDS]))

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
    print(f"[V7-TEST] Completed CPU tasks A/B/C1/C2/D/E ({time.perf_counter()-t0:.1f}s)", flush=True)

    for idx, s in enumerate(TEST_SEEDS):
        rF = eval_v7_taskF_seed(s, hp, fmnist_device, include_controls=True)
        for k, v in rF.items():
            tF.setdefault(k, []).append(v)
        if (idx + 1) % 5 == 0 or idx == 0:
            print(f"[V7-TEST] TaskF 784D Fashion-MNIST {idx+1}/{len(TEST_SEEDS)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    payload: Dict[str, Any] = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "fmnist_device": str(fmnist_device),
        "selected_hparams": hp,
        "taskA_distractor_xor_acc_pct": {k: summarize(v) for k, v in sorted(tA.items())},
        "taskB_depth4_digits_acc_pct": {k: summarize(v) for k, v in sorted(tB.items())},
        "taskC1_1d_polarity_flip_mae": {k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tC1.items())},
        "taskC2_2d_inversion_err": {k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tC2.items())},
        "taskD_stream_shock_nmse": {k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tD.items())},
        "taskE_cl_96_pct": {k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tE.items())},
        "taskF_fmnist_784d_acc_pct": {k: summarize(v) for k, v in sorted(tF.items())},
    }
    meta = build_meta(
        exp_id=EXP_ID,
        seeds=TEST_SEEDS,
        tuning_seeds=TUNING_SEEDS,
        config={"hparams": hp, "workers": workers, "fmnist_device": str(fmnist_device)},
        repo_root=REPO_ROOT,
    )
    out_path = write_results(RESULTS_DIR / "results.json", payload, meta)
    print(f"\n[V7-TEST] Wrote compliant 20-seed results to {out_path} in {payload['elapsed_sec']}s\n", flush=True)

    print("=== TASK A: Distractor Noisy XOR ===")
    for k, s in payload["taskA_distractor_xor_acc_pct"].items():
        print(f"  {k:34s}: {s['mean']:6.2f}% +/- {s['ci95']:5.2f}% (SD {s['sd']:5.2f})")

    print("\n=== TASK B: Depth-4 Digits 10-Class ===")
    for k, s in payload["taskB_depth4_digits_acc_pct"].items():
        print(f"  {k:34s}: {s['mean']:6.2f}% +/- {s['ci95']:5.2f}% (SD {s['sd']:5.2f})")

    print("\n=== TASK C1: 1D Damped Embodied Polarity Flip ===")
    for k, d in payload["taskC1_1d_polarity_flip_mae"].items():
        pre, imm, post = d["pre_mae"], d["imm_post_mae"], d["post_mae"]
        rec = sum(v < 0.35 for v in post["values"])
        print(f"  {k:32s}: pre {pre['mean']:.3f} | imm {imm['mean']:.3f} | steady {post['mean']:.3f} +/- {post['ci95']:.3f} | rec(<0.35): {rec:2d}/20")

    print("\n=== TASK C2: 2D Embodied Reaching + 180-deg Inversion ===")
    for k, d in payload["taskC2_2d_inversion_err"].items():
        pre, imm, post = d["pre_err"], d["imm_post_err"], d["post_err"]
        rec = sum(v < 0.45 for v in post["values"])
        print(f"  {k:32s}: pre {pre['mean']:.3f} | imm {imm['mean']:.3f} | steady {post['mean']:.3f} +/- {post['ci95']:.3f} | rec(<0.45): {rec:2d}/20")

    print("\n=== TASK D: Non-Stationary Stream + Gain Shock (NMSE) ===")
    for k, d in payload["taskD_stream_shock_nmse"].items():
        pre, imm, post = d["pre_nmse"], d["imm_post_nmse"], d["post_nmse"]
        print(f"  {k:32s}: pre {pre['mean']:.4f} | imm {imm['mean']:.4f} +/- {imm['ci95']:.4f} | steady {post['mean']:.4f} +/- {post['ci95']:.4f}")

    print("\n=== TASK E: Parameter-Matched 96-Neuron 3-Task Continual Learning (0 replay, 0 task IDs) ===")
    for k, d in payload["taskE_cl_96_pct"].items():
        t0r, t1a, t2a, avg = d["t0_ret"], d["t1_acc"], d["t2_acc"], d["avg_acc"]
        print(f"  {k:32s}: T0 {t0r['mean']:5.2f}% | T1 {t1a['mean']:5.2f}% | T2 {t2a['mean']:5.2f}% | Avg {avg['mean']:5.2f}% +/- {avg['ci95']:4.2f}%")

    print("\n=== TASK F: Real 784D Fashion-MNIST 10-Class Scaling Test ===")
    for k, s in payload["taskF_fmnist_784d_acc_pct"].items():
        print(f"  {k:34s}: {s['mean']:6.2f}% +/- {s['ci95']:5.2f}% (SD {s['sd']:5.2f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["tune", "test", "both"], default="both")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cpu-fmnist", action="store_true")
    args = ap.parse_args()
    fmnist_dev = torch.device("cpu" if args.cpu_fmnist or not torch.cuda.is_available() else "cuda")
    print(f"[ENV] Task F Fashion-MNIST device: {fmnist_dev}", flush=True)
    if args.mode in ("tune", "both"):
        run_v7_tuning(fmnist_dev)
    if args.mode in ("test", "both"):
        run_v7_test(workers=args.workers, fmnist_device=fmnist_dev)


if __name__ == "__main__":
    main()
