"""Pre-registered v5 learning-algorithm benchmark evaluating `BioBoids-v5`.

Tests three strictly local learning-algorithm advances (zero neuron-architecture edits):
  1. CaMKII Coherence-Gated Metaplasticity (`step = c_ij^p * m_hat / sqrt(v_hat)`)
  2. Absolute-Floored Efference-Copy NE Reset (`ratio > thresh AND surprise > min_abs`)
  3. Coherence-Weighted Local Mushroom-Spine Consolidation (`Omega_ij += rate * c_ij^2`)

Across 6 tasks (including NEW Task F: Real 784D 28x28 Fashion-MNIST scaling test,
100k-400k synapses, zero backprop, single scalar Dopamine per sample!), 20 held-out
seeds, both Regular Point Neurons and `DMCNv2` Dendritic Neurons, causal ablations,
null controls, and strong baselines.

Pre-registration: `results/boids_local_learning_v5/PREREG.md`.

Usage:
    python -u rpn/benchmarks/boids_local_learning_v5_benchmark.py --mode both --workers 6
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedShuffleSplit
from torchvision import datasets

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / ".integrity"))

from results_meta import build_meta, write_results  # type: ignore
from rpn.benchmarks.boids_local_learning_benchmark import (
    TEST_SEEDS,
    TUNING_SEEDS,
    _run_backprop_mlp,
    _train_local_readout_acc,
    generate_task1_data,
    generate_task2_data,
    seed_all,
    summarize,
)
from rpn.benchmarks.boids_local_learning_v2_benchmark import _run_damped_embodied_episode
from rpn.benchmarks.boids_local_learning_v3_benchmark import (
    _run_2d_embodied_episode,
    generate_rotated_digits_tasks,
)
from rpn.dmcn_v2.local_boids import (
    BioBoidsV5Learner,
    Boids3Learner,
    BoidsLocalConfig,
)

EXP_ID = "boids_local_learning_v5"
RESULTS_DIR = REPO_ROOT / "results" / EXP_ID

DEFAULT_V5_HPARAMS: Dict[str, Any] = {
    "taskA_lr": 0.03,
    "taskA_power": 0.5,
    "taskB_lr": 0.015,
    "taskB_power": 1.0,
    "taskC1_lr": 0.06,
    "taskC1_min_abs": 0.35,
    "taskC1_rebabble": 18,
    "taskC2_lr": 0.06,
    "taskC2_rebabble": 24,
    "taskE_lr": 0.025,
    "taskE_power": 0.5,
    "taskE_stiffness": 15.0,
    "taskE_pull": 0.08,
    "taskF_lr": 0.015,
    "taskF_power": 1.0,
    "taskF_sigma": 0.15,
}

_FMNIST_RAW: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None


def _load_fmnist_raw() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    global _FMNIST_RAW
    if _FMNIST_RAW is None:
        root = Path.home() / ".cache" / "torchvision_fmnist"
        tr = datasets.FashionMNIST(root=str(root), train=True, download=False)
        te = datasets.FashionMNIST(root=str(root), train=False, download=False)
        _FMNIST_RAW = (
            (tr.data.reshape(-1, 784).numpy().astype(np.float32) / 255.0),
            tr.targets.numpy().astype(np.int64),
            (te.data.reshape(-1, 784).numpy().astype(np.float32) / 255.0),
            te.targets.numpy().astype(np.int64),
        )
    return _FMNIST_RAW


def generate_taskF_fmnist_data(
    seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x_tr_all, y_tr_all, x_te_all, y_te_all = _load_fmnist_raw()
    sss_tr = StratifiedShuffleSplit(n_splits=1, train_size=10000, random_state=seed)
    tr_idx, _ = next(sss_tr.split(x_tr_all, y_tr_all))
    sss_te = StratifiedShuffleSplit(n_splits=1, train_size=2000, random_state=seed + 77)
    te_idx, _ = next(sss_te.split(x_te_all, y_te_all))

    x_tr = x_tr_all[tr_idx].copy()
    x_te = x_te_all[te_idx].copy()
    # Train-only pixel mean centering (zero test leakage!)
    mean_tr = x_tr.mean(axis=0, keepdims=True)
    x_tr -= mean_tr
    x_te -= mean_tr
    return (
        torch.from_numpy(x_tr).to(device),
        torch.from_numpy(y_tr_all[tr_idx]).to(device),
        torch.from_numpy(x_te).to(device),
        torch.from_numpy(y_te_all[te_idx]).to(device),
    )


def _run_v5_classification(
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
    model = BioBoidsV5Learner(dims, cfg, is_classifier=True, device=x_tr.device)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 951)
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
# Tasks A, B, C1, C2, E (CPU-worker parallelized)
# =============================================================================
def eval_v5_taskA_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, float]:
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
            camkii_power=hp["taskA_power"],
            ablate_consolidation=True,
            seed=seed,
        )
        out[f"bioboids_v5_{sub}"] = _run_v5_classification(x_tr, y_tr, x_te, y_te, [24], 2, cfg, epochs=150)

    if include_controls:
        cfg_abl = BoidsLocalConfig(
            substrate="dmcn_v2",
            n_spine_scales=0,
            lr=0.02,
            babble_std=0.25,
            pred_aux_weight=0.0,
            ablate_camkii_gate=True,
            ablate_consolidation=True,
            seed=seed,
        )
        out["abl_v5_dmcn_no_camkii_gate"] = _run_v5_classification(x_tr, y_tr, x_te, y_te, [24], 2, cfg_abl, epochs=150)
    return out


def eval_v5_taskB_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, float]:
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
            camkii_power=hp["taskB_power"],
            ablate_consolidation=True,
            seed=seed,
        )
        out[f"bioboids_v5_{sub}"] = _run_v5_classification(x_tr, y_tr, x_te, y_te, h_dims, 10, cfg, epochs=40)

    if include_controls:
        cfg_abl = BoidsLocalConfig(
            substrate="dmcn_v2",
            n_spine_scales=0,
            lr=0.005,
            babble_std=0.15,
            pred_aux_weight=0.0,
            ablate_camkii_gate=True,
            ablate_consolidation=True,
            seed=seed,
        )
        out["abl_v5_dmcn_no_camkii_gate"] = _run_v5_classification(x_tr, y_tr, x_te, y_te, h_dims, 10, cfg_abl, epochs=40)
    return out


def eval_v5_taskC1_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    cpu = torch.device("cpu")
    cand_actions = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float32)
    res: Dict[str, Dict[str, float]] = {}

    if include_controls:
        res["ctrl_zero_action"] = _run_damped_embodied_episode(seed, lambda t, o: 0.0)
        res["ctrl_fixed_p"] = _run_damped_embodied_episode(seed, lambda t, o: float(np.clip(1.8 * o[2], -1.0, 1.0)))

    variants = [
        ("bioboids_v5_regular", "regular", 0, False, False, False),
        ("bioboids_v5_dmcn_v2", "dmcn_v2", 4, False, False, False),
    ]
    if include_controls:
        variants.extend(
            [
                ("abl_v5_dmcn_no_abs_floor", "dmcn_v2", 4, False, True, False),
                ("abl_v5_dmcn_no_ne_reset", "dmcn_v2", 4, True, False, False),
                ("ctrl_blind_v5_dmcn_v2", "dmcn_v2", 4, False, False, True),
            ]
        )

    for name, sub, n_sp, abl_ne, abl_floor, blind_flag in variants:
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
            efference_norm_floor=0.30,
            ne_min_abs_surprise=hp["taskC1_min_abs"],
            ablate_ne_reset=abl_ne,
            ablate_ne_abs_floor=abl_floor,
            ablate_sensory_conditioning=True,
            seed=seed,
        )
        m = BioBoidsV5Learner([3, 16], cfg, pred_dim_0=2, is_classifier=False, device=cpu)
        rng_m = np.random.default_rng(seed + 3780)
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

        res[name] = _run_damped_embodied_episode(seed, step_1d, blind=blind_flag)
    return res


def eval_v5_taskC2_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, Dict[str, float]]:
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
        ("bioboids_v5_regular", "regular", 0, False),
        ("bioboids_v5_dmcn_v2", "dmcn_v2", 4, False),
    ]
    if include_controls:
        variants.append(("abl_v5_dmcn_no_ne_reset", "dmcn_v2", 4, True))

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
            ne_rebabble_steps=int(hp["taskC2_rebabble"]),
            ne_gen_decay=0.55,
            ne_lr_cap=1.25,
            efference_norm_floor=0.30,
            ne_min_abs_surprise=hp["taskC1_min_abs"],
            ablate_ne_reset=abl_ne,
            ablate_sensory_conditioning=True,
            seed=seed,
        )
        m = BioBoidsV5Learner([6, 24], cfg, pred_dim_0=4, is_classifier=False, device=cpu)
        rng_m = np.random.default_rng(seed + 3980)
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


def eval_v5_taskE_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    tasks = generate_rotated_digits_tasks(seed)
    epochs_per_task = 15
    res: Dict[str, Dict[str, float]] = {}

    if include_controls:
        seed_all(seed + 5001)
        bp = nn.Sequential(nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 10))
        opt = torch.optim.Adam(bp.parameters(), lr=3e-3)
        loss_fn = nn.CrossEntropyLoss()
        gen = torch.Generator(device="cpu").manual_seed(seed + 5002)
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
        res["base_backprop_adam_cl"] = {"t0_ret": accs[0], "avg_acc": float(np.mean(accs)), "t2_acc": accs[2]}

    variants = [
        ("bioboids_v5_regular", "regular", False),
        ("bioboids_v5_dmcn_v2", "dmcn_v2", False),
    ]
    if include_controls:
        variants.append(("abl_v5_dmcn_no_consolidation", "dmcn_v2", True))

    for name, sub, abl_cons in variants:
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=0,
            lr=hp["taskE_lr"],
            babble_std=0.16,
            pred_aux_weight=0.0,
            camkii_power=hp["taskE_power"],
            consol_rate=0.08,
            consol_stiffness=hp["taskE_stiffness"],
            consol_anchor_pull=hp["taskE_pull"],
            ablate_consolidation=abl_cons,
            seed=seed,
        )
        m = BioBoidsV5Learner([64, 64, 10], cfg, is_classifier=True)
        gen = torch.Generator(device="cpu").manual_seed(seed + 5100)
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
        res[name] = {"t0_ret": accs[0], "avg_acc": float(np.mean(accs)), "t2_acc": accs[2]}
    return res


# =============================================================================
# TASK F: Real 28x28 = 784D Fashion-MNIST 10-Class Scaling Stress Test (GPU!)
# =============================================================================
def eval_v5_taskF_seed(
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
        # Untrained random DMCNv2 hidden + local delta readout control
        cfg_u = BoidsLocalConfig(substrate="dmcn_v2", n_spine_scales=0, seed=seed)
        m_u = Boids3Learner([784, 128], cfg_u, device=device)
        out["ctrl_untrained_dmcn_readout"] = _train_local_readout_acc(
            m_u(x_tr), y_tr, m_u(x_te), y_te, 10, seed, epochs=25, batch_size=bsz, lr=0.05
        )
        # Strong baseline: Matched Backprop Adam MLP
        out["base_backprop_mlp"] = _run_backprop_mlp(
            x_tr, y_tr, x_te, y_te, h_dims, 10, seed, epochs=epochs, batch_size=bsz, lr=1e-3
        )

    for sub in ("regular", "dmcn_v2"):
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=0,
            lr=hp["taskF_lr"],
            babble_std=hp["taskF_sigma"],
            pred_aux_weight=0.0,
            camkii_power=hp["taskF_power"],
            ablate_consolidation=True,
            seed=seed,
        )
        out[f"bioboids_v5_{sub}"] = _run_v5_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 10, cfg, epochs=epochs, batch_size=bsz
        )

    if include_controls:
        # Causal ablations on 784D DMCNv2
        cfg_nogate = BoidsLocalConfig(
            substrate="dmcn_v2",
            n_spine_scales=0,
            lr=0.005,
            babble_std=hp["taskF_sigma"],
            pred_aux_weight=0.0,
            ablate_camkii_gate=True,
            ablate_consolidation=True,
            seed=seed,
        )
        out["abl_v5_dmcn_no_camkii_gate"] = _run_v5_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 10, cfg_nogate, epochs=epochs, batch_size=bsz
        )
        cfg_nometa = BoidsLocalConfig(
            substrate="dmcn_v2",
            n_spine_scales=0,
            lr=0.03,
            babble_std=hp["taskF_sigma"],
            pred_aux_weight=0.0,
            ablate_metaplasticity=True,
            ablate_consolidation=True,
            seed=seed,
        )
        out["abl_v5_dmcn_no_metaplasticity"] = _run_v5_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 10, cfg_nometa, epochs=epochs, batch_size=bsz
        )
    return out


def _worker_v5_cpu_seed(args: Tuple[int, Dict[str, Any]]):
    seed, hp = args
    torch.set_num_threads(1)
    return (
        seed,
        eval_v5_taskA_seed(seed, hp, include_controls=True),
        eval_v5_taskB_seed(seed, hp, include_controls=True),
        eval_v5_taskC1_seed(seed, hp, include_controls=True),
        eval_v5_taskC2_seed(seed, hp, include_controls=True),
        eval_v5_taskE_seed(seed, hp, include_controls=True),
    )


def run_v5_tuning(fmnist_device: torch.device) -> Dict[str, Any]:
    t0 = time.perf_counter()
    log: Dict[str, Any] = {"tuning_seeds": TUNING_SEEDS, "trials": []}
    best_hp = dict(DEFAULT_V5_HPARAMS)

    # Task A (3 configs)
    best_s = -1e9
    for lr, pw in [(0.025, 0.5), (0.04, 1.0), (0.06, 1.0)]:
        hp_try = dict(best_hp, taskA_lr=lr, taskA_power=pw)
        sc = float(np.mean([eval_v5_taskA_seed(s, hp_try, include_controls=False)["bioboids_v5_dmcn_v2"] for s in TUNING_SEEDS]))
        log["trials"].append({"task": "taskA", "lr": lr, "power": pw, "val_dmcn_acc": sc})
        if sc > best_s:
            best_s, best_hp["taskA_lr"], best_hp["taskA_power"] = sc, lr, pw
    print(f"[V5-TUNE] TaskA done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}%", flush=True)

    # Task B Depth-4 (4 configs)
    best_s = -1e9
    for lr, pw in [(0.012, 0.5), (0.020, 1.0), (0.035, 1.0), (0.050, 1.5)]:
        hp_try = dict(best_hp, taskB_lr=lr, taskB_power=pw)
        sc = float(np.mean([eval_v5_taskB_seed(s, hp_try, include_controls=False)["bioboids_v5_dmcn_v2"] for s in TUNING_SEEDS]))
        log["trials"].append({"task": "taskB", "lr": lr, "power": pw, "val_dmcn_acc": sc})
        if sc > best_s:
            best_s, best_hp["taskB_lr"], best_hp["taskB_power"] = sc, lr, pw
    print(f"[V5-TUNE] TaskB done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}%", flush=True)

    # Task C1 1D (4 configs)
    best_e = 1e9
    for ma, rb in [(0.30, 18), (0.35, 18), (0.40, 18), (0.35, 22)]:
        hp_try = dict(best_hp, taskC1_min_abs=ma, taskC1_rebabble=rb)
        vals = []
        for s in TUNING_SEEDS:
            r = eval_v5_taskC1_seed(s, hp_try, include_controls=False)["bioboids_v5_dmcn_v2"]
            vals.append(r["pre_mae"] + r["post_mae"])
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskC1", "min_abs": ma, "rebabble": rb, "val_pre_plus_post": sc})
        if sc < best_e:
            best_e, best_hp["taskC1_min_abs"], best_hp["taskC1_rebabble"] = sc, ma, rb
    print(f"[V5-TUNE] TaskC1 done ({time.perf_counter()-t0:.1f}s), best_pre+post={best_e:.3f}", flush=True)

    # Task E Continual Learning (3 configs)
    best_s = -1e9
    for lr, pw, stiff in [(0.025, 0.5, 10.0), (0.04, 1.0, 15.0), (0.04, 1.0, 25.0)]:
        hp_try = dict(best_hp, taskE_lr=lr, taskE_power=pw, taskE_stiffness=stiff)
        vals = []
        for s in TUNING_SEEDS:
            r = eval_v5_taskE_seed(s, hp_try, include_controls=False)["bioboids_v5_dmcn_v2"]
            vals.append(0.5 * (r["t0_ret"] + r["avg_acc"]))
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskE", "lr": lr, "power": pw, "stiffness": stiff, "val_score": sc})
        if sc > best_s:
            best_s = sc
            best_hp["taskE_lr"], best_hp["taskE_power"], best_hp["taskE_stiffness"] = lr, pw, stiff
    print(f"[V5-TUNE] TaskE done ({time.perf_counter()-t0:.1f}s), best_score={best_s:.2f}%", flush=True)

    # Task F 784D Fashion-MNIST (4 configs on GPU!)
    best_s = -1e9
    for lr, pw in [(0.010, 0.5), (0.020, 1.0), (0.035, 1.0), (0.050, 1.5)]:
        hp_try = dict(best_hp, taskF_lr=lr, taskF_power=pw)
        vals = [eval_v5_taskF_seed(s, hp_try, fmnist_device, include_controls=False)["bioboids_v5_dmcn_v2"] for s in TUNING_SEEDS]
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskF_fmnist", "lr": lr, "power": pw, "val_dmcn_acc": sc})
        if sc > best_s:
            best_s, best_hp["taskF_lr"], best_hp["taskF_power"] = sc, lr, pw
    print(f"[V5-TUNE] TaskF 784D Fashion-MNIST done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}%", flush=True)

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
    print("[V5-TUNE] Selected hparams:", json.dumps(best_hp, indent=2), flush=True)
    return best_hp


def run_v5_test(workers: int, fmnist_device: torch.device) -> None:
    t0 = time.perf_counter()
    tune_file = RESULTS_DIR / "tuning_log.json"
    hp = json.loads(tune_file.read_text(encoding="utf-8"))["selected_hparams"] if tune_file.exists() else dict(DEFAULT_V5_HPARAMS)

    tA: Dict[str, List[float]] = {}
    tB: Dict[str, List[float]] = {}
    tC1: Dict[str, Dict[str, List[float]]] = {}
    tC2: Dict[str, Dict[str, List[float]]] = {}
    tE: Dict[str, Dict[str, List[float]]] = {}
    tF: Dict[str, List[float]] = {}

    # 1. Run CPU tasks (A, B, C1, C2, E) in parallel across 6 workers
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        ordered = list(ex.map(_worker_v5_cpu_seed, [(s, hp) for s in TEST_SEEDS]))

    for _, rA, rB, rC1, rC2, rE in ordered:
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
        for k, d in rE.items():
            tE.setdefault(k, {"t0_ret": [], "avg_acc": [], "t2_acc": []})
            for m, v in d.items():
                tE[k][m].append(v)
    print(f"[V5-TEST] Completed CPU tasks A/B/C1/C2/E ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. Run 784D Fashion-MNIST scaling test (Task F) across all 20 seeds on GPU
    for idx, s in enumerate(TEST_SEEDS):
        rF = eval_v5_taskF_seed(s, hp, fmnist_device, include_controls=True)
        for k, v in rF.items():
            tF.setdefault(k, []).append(v)
        if (idx + 1) % 5 == 0 or idx == 0:
            print(f"[V5-TEST] TaskF 784D Fashion-MNIST {idx+1}/{len(TEST_SEEDS)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    payload: Dict[str, Any] = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "fmnist_device": str(fmnist_device),
        "selected_hparams": hp,
        "taskA_distractor_xor_acc_pct": {k: summarize(v) for k, v in sorted(tA.items())},
        "taskB_depth4_digits_acc_pct": {k: summarize(v) for k, v in sorted(tB.items())},
        "taskC1_1d_polarity_flip_mae": {k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tC1.items())},
        "taskC2_2d_inversion_err": {k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tC2.items())},
        "taskE_rotated_digits_cl_pct": {k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tE.items())},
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
    print(f"\n[V5-TEST] Wrote compliant 20-seed results to {out_path} in {payload['elapsed_sec']}s\n", flush=True)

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

    print("\n=== TASK E: 3-Task Rotated Digits Continual Learning ===")
    for k, d in payload["taskE_rotated_digits_cl_pct"].items():
        t0r, avg, t2a = d["t0_ret"], d["avg_acc"], d["t2_acc"]
        print(f"  {k:32s}: T0 ret {t0r['mean']:5.2f}% +/- {t0r['ci95']:4.2f}% | Avg {avg['mean']:5.2f}% +/- {avg['ci95']:4.2f}% | T2 {t2a['mean']:5.2f}%")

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
        run_v5_tuning(fmnist_dev)
    if args.mode in ("test", "both"):
        run_v5_test(workers=args.workers, fmnist_device=fmnist_dev)


if __name__ == "__main__":
    main()
