"""Pre-registered v8b follow-up: Task E scale-matched consolidation vs SI/EWC + LR-tuned Online Backprop on C1/C2.

Pre-registration: `results/boids_local_learning_v8b_cl_and_control/PREREG.md`.

Usage:
    python -u rpn/benchmarks/boids_local_learning_v8b_benchmark.py --mode both --workers 6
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / ".integrity"))

from results_meta import build_meta, write_results  # type: ignore
from rpn.benchmarks.boids_local_learning_benchmark import (
    TEST_SEEDS,
    TUNING_SEEDS,
    seed_all,
    summarize,
)
from rpn.benchmarks.boids_local_learning_v2_benchmark import _run_damped_embodied_episode
from rpn.benchmarks.boids_local_learning_v3_benchmark import (
    _run_2d_embodied_episode,
    generate_rotated_digits_tasks,
)
from rpn.benchmarks.boids_local_learning_v8_paper_benchmark import (
    run_backprop_ewc_oracle_boundary_cl,
    run_backprop_si_cl,
)
from rpn.dmcn_v2.local_boids import (
    BioBoidsFinalLearner,
    BoidsLocalConfig,
    EfferenceNEResetController,
)

EXP_ID = "boids_local_learning_v8b_cl_and_control"
RESULTS_DIR = REPO_ROOT / "results" / EXP_ID

DEFAULT_V8B_HPARAMS: Dict[str, Any] = {
    "taskE_si_c": 0.5,
    "taskE_ewc_lam": 100.0,
    "taskE_adam_lr": 0.008,
    "taskE_adam_stiff": 15.0,
    "taskE_adam_pull": 0.08,
    "taskE_raw_lr": 0.04,
    "taskE_raw_stiff": 2.0,
    "taskE_raw_pull": 0.002,
    "taskC1_bp_lr_no_ne": 0.01,
    "taskC1_bp_lr_with_ne": 0.01,
    "taskC2_bp_lr_no_ne": 0.01,
    "taskC2_bp_lr_with_ne": 0.01,
}


def _run_online_backprop_1d(seed: int, lr: float, use_ne: bool) -> Dict[str, float]:
    seed_all(seed + 6310)
    cand_actions = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float32)
    bp_net = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 2))
    bp_opt = torch.optim.Adam(bp_net.parameters(), lr=lr)
    bp_rng = np.random.default_rng(seed + 6311)
    ne_bp = EfferenceNEResetController(ne_rebabble_steps=22, ablate_ne_reset=(not use_ne))
    bp_prev: List[Optional[torch.Tensor]] = [None]
    rb_box = [False]

    def bp_step_1d(t: int, o: np.ndarray) -> float:
        pv_now = torch.tensor([[o[0], o[1]]], dtype=torch.float32)
        if bp_prev[0] is not None:
            with torch.no_grad():
                p0 = bp_net(bp_prev[0].unsqueeze(0))
                err_rms = float(torch.sqrt(((pv_now - p0) ** 2).mean() + 1e-12).item())
                targ_rms = float(torch.sqrt((pv_now ** 2).mean() + 1e-12).item())
                _, fired, in_rb = ne_bp.step(err_rms, targ_rms, allow_reset_reflex=(t >= 60))
                rb_box[0] = in_rb
                if fired:
                    bp_net[2].weight.mul_(0.55)
                    bp_net[2].bias.mul_(0.55)
            pred = bp_net(bp_prev[0].unsqueeze(0))
            loss = ((pred - pv_now) ** 2).mean()
            bp_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bp_net.parameters(), 2.0)
            bp_opt.step()

        if t < 50 or rb_box[0]:
            a_ch = float(bp_rng.uniform(-0.85, 0.85))
        else:
            with torch.no_grad():
                g_t = float(o[3])
                best_a, best_c = 0.0, 1e9
                for a_c in cand_actions:
                    xin = torch.tensor([[o[0], o[1], float(a_c.item())]], dtype=torch.float32)
                    cost = abs(float(bp_net(xin)[0, 0].item()) - g_t)
                    if cost < best_c:
                        best_c, best_a = cost, float(a_c.item())
            a_ch = float(np.clip(best_a + bp_rng.normal(0.0, 0.05), -1.0, 1.0))
        bp_prev[0] = torch.tensor([o[0], o[1], a_ch], dtype=torch.float32)
        return a_ch

    return _run_damped_embodied_episode(seed, bp_step_1d)


def _run_online_backprop_2d(seed: int, lr: float, use_ne: bool) -> Dict[str, float]:
    seed_all(seed + 6410)
    cand_2d = torch.tensor([[ax, ay] for ax in (-1.0, 0.0, 1.0) for ay in (-1.0, 0.0, 1.0)], dtype=torch.float32)
    bp_net = nn.Sequential(nn.Linear(6, 24), nn.Tanh(), nn.Linear(24, 4))
    bp_opt = torch.optim.Adam(bp_net.parameters(), lr=lr)
    bp_rng = np.random.default_rng(seed + 6411)
    ne_bp = EfferenceNEResetController(ne_rebabble_steps=24, ablate_ne_reset=(not use_ne))
    bp_prev: List[Optional[torch.Tensor]] = [None]
    rb_box = [False]

    def bp_step_2d(t: int, o: np.ndarray) -> np.ndarray:
        pv_now = torch.tensor([[o[0], o[1], o[2], o[3]]], dtype=torch.float32)
        if bp_prev[0] is not None:
            with torch.no_grad():
                p0 = bp_net(bp_prev[0].unsqueeze(0))
                err_rms = float(torch.sqrt(((pv_now - p0) ** 2).mean() + 1e-12).item())
                targ_rms = float(torch.sqrt((pv_now ** 2).mean() + 1e-12).item())
                _, fired, in_rb = ne_bp.step(err_rms, targ_rms, allow_reset_reflex=(t >= 70))
                rb_box[0] = in_rb
                if fired:
                    bp_net[2].weight.mul_(0.55)
                    bp_net[2].bias.mul_(0.55)
            pred = bp_net(bp_prev[0].unsqueeze(0))
            loss = ((pred - pv_now) ** 2).mean()
            bp_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bp_net.parameters(), 2.0)
            bp_opt.step()

        if t < 60 or rb_box[0]:
            a_ch = bp_rng.uniform(-0.85, 0.85, size=2)
        else:
            with torch.no_grad():
                pv_rep = pv_now.expand(9, 4)
                preds = bp_net(torch.cat([pv_rep, cand_2d], dim=1))[:, :2]
                g_t = torch.tensor([[o[4], o[5]]], dtype=torch.float32)
                best_idx = int(torch.argmin(torch.linalg.norm(preds - g_t, dim=1)).item())
                a_ch = np.clip(cand_2d[best_idx].numpy() + bp_rng.normal(0.0, 0.05, size=2), -1.0, 1.0)
        bp_prev[0] = torch.tensor([o[0], o[1], o[2], o[3], float(a_ch[0]), float(a_ch[1])], dtype=torch.float32)
        return a_ch

    return _run_2d_embodied_episode(seed, bp_step_2d)


def eval_v8b_taskC1_seed(seed: int, hp: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    cpu = torch.device("cpu")
    cand_actions = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float32)
    res: Dict[str, Dict[str, float]] = {
        "ctrl_zero_action": _run_damped_embodied_episode(seed, lambda t, o: 0.0),
        "ctrl_fixed_p": _run_damped_embodied_episode(seed, lambda t, o: float(np.clip(1.8 * o[2], -1.0, 1.0))),
        "base_online_backprop_no_ne": _run_online_backprop_1d(seed, hp["taskC1_bp_lr_no_ne"], use_ne=False),
        "base_online_backprop_with_ne": _run_online_backprop_1d(seed, hp["taskC1_bp_lr_with_ne"], use_ne=True),
    }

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


def eval_v8b_taskC2_seed(seed: int, hp: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    cpu = torch.device("cpu")
    cand_2d = torch.tensor([[ax, ay] for ax in (-1.0, 0.0, 1.0) for ay in (-1.0, 0.0, 1.0)], dtype=torch.float32)
    res: Dict[str, Dict[str, float]] = {
        "ctrl_zero_action": _run_2d_embodied_episode(seed, lambda t, o: np.zeros(2)),
        "ctrl_fixed_p_2d": _run_2d_embodied_episode(
            seed, lambda t, o: np.clip(1.8 * np.array([o[4] - o[0], o[5] - o[1]]), -1.0, 1.0)
        ),
        "base_online_backprop_2d_no_ne": _run_online_backprop_2d(seed, hp["taskC2_bp_lr_no_ne"], use_ne=False),
        "base_online_backprop_2d_with_ne": _run_online_backprop_2d(seed, hp["taskC2_bp_lr_with_ne"], use_ne=True),
    }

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


def _run_final_cl_variant(
    tasks: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    seed: int,
    substrate: str,
    step_mode: str,
    lr: float,
    stiff: float,
    pull: float,
    ablate_consol: bool,
    epochs_per_task: int = 15,
) -> Dict[str, float]:
    cfg = BoidsLocalConfig(
        substrate=substrate, n_spine_scales=0, lr=lr, babble_std=0.16,
        pred_aux_weight=0.0, step_mode=step_mode, consol_rate=0.06,
        consol_stiffness=stiff, consol_anchor_pull=pull,
        ablate_consolidation=ablate_consol, seed=seed,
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
    return {"t0_ret": accs[0], "t1_acc": accs[1], "t2_acc": accs[2], "avg_acc": float(np.mean(accs))}


def eval_v8b_taskE_seed(seed: int, hp: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    tasks = generate_rotated_digits_tasks(seed)
    res: Dict[str, Dict[str, float]] = {
        "base_backprop_adam_cl_96": run_backprop_si_cl(tasks, hidden_dim=96, epochs_per_task=15, c_si=0.0, seed=seed),
        "base_backprop_si_cl_96": run_backprop_si_cl(tasks, hidden_dim=96, epochs_per_task=15, c_si=hp["taskE_si_c"], seed=seed),
        "base_backprop_ewc_oracle_boundary_96": run_backprop_ewc_oracle_boundary_cl(
            tasks, hidden_dim=96, epochs_per_task=15, lam_ewc=hp["taskE_ewc_lam"], seed=seed
        ),
        "bioboids_final_dmcn_v2_adam_96": _run_final_cl_variant(
            tasks, seed, "dmcn_v2", "adam", hp["taskE_adam_lr"], hp["taskE_adam_stiff"], hp["taskE_adam_pull"], False
        ),
        "bioboids_final_regular_adam_96": _run_final_cl_variant(
            tasks, seed, "regular", "adam", hp["taskE_adam_lr"], hp["taskE_adam_stiff"], hp["taskE_adam_pull"], False
        ),
        "abl_final_dmcn_adam_no_consol_96": _run_final_cl_variant(
            tasks, seed, "dmcn_v2", "adam", hp["taskE_adam_lr"], 0.0, 0.0, True
        ),
        "bioboids_final_dmcn_v2_raw_scaled_96": _run_final_cl_variant(
            tasks, seed, "dmcn_v2", "raw", hp["taskE_raw_lr"], hp["taskE_raw_stiff"], hp["taskE_raw_pull"], False
        ),
        "abl_final_dmcn_raw_no_consol_96": _run_final_cl_variant(
            tasks, seed, "dmcn_v2", "raw", hp["taskE_raw_lr"], 0.0, 0.0, True
        ),
    }
    return res


def _worker_v8b_seed(args: Tuple[int, Dict[str, Any]]):
    seed, hp = args
    torch.set_num_threads(1)
    return seed, eval_v8b_taskC1_seed(seed, hp), eval_v8b_taskC2_seed(seed, hp), eval_v8b_taskE_seed(seed, hp)


def run_v8b_tuning() -> Dict[str, Any]:
    t0 = time.perf_counter()
    log: Dict[str, Any] = {"tuning_seeds": TUNING_SEEDS, "trials": []}
    best_hp = dict(DEFAULT_V8B_HPARAMS)

    # 1. Tune Backprop SI baseline fairly (4 configs)
    best_s = -1e9
    for c_si in [0.1, 0.5, 2.0, 8.0]:
        vals = [run_backprop_si_cl(generate_rotated_digits_tasks(s), c_si=c_si, seed=s)["avg_acc"] for s in TUNING_SEEDS]
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskE_si", "c_si": c_si, "val_avg_acc": sc})
        if sc > best_s:
            best_s, best_hp["taskE_si_c"] = sc, c_si
    print(f"[V8B-TUNE] Backprop SI done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}% (c_si={best_hp['taskE_si_c']})", flush=True)

    # 2. Tune Backprop EWC (boundary oracle) baseline fairly (4 configs)
    best_s = -1e9
    for lam in [20.0, 100.0, 400.0, 1500.0]:
        vals = [run_backprop_ewc_oracle_boundary_cl(generate_rotated_digits_tasks(s), lam_ewc=lam, seed=s)["avg_acc"] for s in TUNING_SEEDS]
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskE_ewc", "lam_ewc": lam, "val_avg_acc": sc})
        if sc > best_s:
            best_s, best_hp["taskE_ewc_lam"] = sc, lam
    print(f"[V8B-TUNE] Backprop EWC done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}% (lam={best_hp['taskE_ewc_lam']})", flush=True)

    # 3. Tune BioBoidsFinal (adam mode + SNR^2) on Task E (4 configs)
    best_s = -1e9
    for lr, stiff, pull in [(0.006, 15.0, 0.08), (0.008, 18.0, 0.10), (0.008, 28.0, 0.14), (0.010, 22.0, 0.12)]:
        vals = [_run_final_cl_variant(generate_rotated_digits_tasks(s), s, "dmcn_v2", "adam", lr, stiff, pull, False)["avg_acc"] for s in TUNING_SEEDS]
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskE_final_adam", "lr": lr, "stiff": stiff, "pull": pull, "val_avg_acc": sc})
        if sc > best_s:
            best_s = sc
            best_hp["taskE_adam_lr"], best_hp["taskE_adam_stiff"], best_hp["taskE_adam_pull"] = lr, stiff, pull
    print(f"[V8B-TUNE] BioBoidsFinal (adam) TaskE done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}%", flush=True)

    # 4. Tune BioBoidsFinal (raw mode + scaled spring) on Task E (4 configs)
    best_s = -1e9
    for lr, stiff, pull in [(0.04, 0.5, 0.001), (0.04, 1.5, 0.002), (0.05, 3.0, 0.004), (0.05, 0.8, 0.003)]:
        vals = [_run_final_cl_variant(generate_rotated_digits_tasks(s), s, "dmcn_v2", "raw", lr, stiff, pull, False)["avg_acc"] for s in TUNING_SEEDS]
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskE_final_raw_scaled", "lr": lr, "stiff": stiff, "pull": pull, "val_avg_acc": sc})
        if sc > best_s:
            best_s = sc
            best_hp["taskE_raw_lr"], best_hp["taskE_raw_stiff"], best_hp["taskE_raw_pull"] = lr, stiff, pull
    print(f"[V8B-TUNE] BioBoidsFinal (raw scaled) TaskE done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}%", flush=True)

    # 5. Fair LR sweep for Online Backprop on C1 & C2 (both no_ne and with_ne, 4 LRs each!)
    for task_lbl, fn, metric_k, key_no, key_ne in [
        ("taskC1_bp", _run_online_backprop_1d, "post_mae", "taskC1_bp_lr_no_ne", "taskC1_bp_lr_with_ne"),
        ("taskC2_bp", _run_online_backprop_2d, "post_err", "taskC2_bp_lr_no_ne", "taskC2_bp_lr_with_ne"),
    ]:
        for use_ne, hp_k in [(False, key_no), (True, key_ne)]:
            best_e = 1e9
            for lr in [0.005, 0.01, 0.02, 0.04]:
                vals = [fn(s, lr=lr, use_ne=use_ne)[metric_k] for s in TUNING_SEEDS]
                err = float(np.mean(vals))
                log["trials"].append({"task": f"{task_lbl}_{'ne' if use_ne else 'no_ne'}", "lr": lr, f"val_{metric_k}": err})
                if err < best_e:
                    best_e, best_hp[hp_k] = err, lr
            print(f"[V8B-TUNE] {task_lbl} ({'NE' if use_ne else 'noNE'}) best_{metric_k}={best_e:.3f} (lr={best_hp[hp_k]})", flush=True)

    log["selected_hparams"] = best_hp
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta_tune = build_meta(
        exp_id=EXP_ID, seeds=TEST_SEEDS, tuning_seeds=TUNING_SEEDS,
        config={"purpose": "validation_tuning", "selected_hparams": best_hp},
        repo_root=REPO_ROOT,
    )
    write_results(RESULTS_DIR / "tuning_log.json", log, meta_tune)
    print("[V8B-TUNE] Selected hparams:", json.dumps(best_hp, indent=2), flush=True)
    return best_hp


def run_v8b_test(workers: int) -> None:
    t0 = time.perf_counter()
    tune_file = RESULTS_DIR / "tuning_log.json"
    hp = json.loads(tune_file.read_text(encoding="utf-8"))["selected_hparams"] if tune_file.exists() else dict(DEFAULT_V8B_HPARAMS)

    tC1: Dict[str, Dict[str, List[float]]] = {}
    tC2: Dict[str, Dict[str, List[float]]] = {}
    tE: Dict[str, Dict[str, List[float]]] = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        ordered = list(ex.map(_worker_v8b_seed, [(s, hp) for s in TEST_SEEDS]))

    for _, rC1, rC2, rE in ordered:
        for k, d in rC1.items():
            tC1.setdefault(k, {"pre_mae": [], "imm_post_mae": [], "post_mae": []})
            for m, v in d.items():
                tC1[k][m].append(v)
        for k, d in rC2.items():
            tC2.setdefault(k, {"pre_err": [], "imm_post_err": [], "post_err": []})
            for m, v in d.items():
                tC2[k][m].append(v)
        for k, d in rE.items():
            tE.setdefault(k, {"t0_ret": [], "t1_acc": [], "t2_acc": [], "avg_acc": []})
            for m, v in d.items():
                tE[k][m].append(v)

    payload: Dict[str, Any] = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "selected_hparams": hp,
        "taskC1_1d_polarity_flip_mae": {k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tC1.items())},
        "taskC2_2d_inversion_err": {k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tC2.items())},
        "taskE_cl_96_scale_matched_pct": {k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tE.items())},
    }
    meta = build_meta(
        exp_id=EXP_ID, seeds=TEST_SEEDS, tuning_seeds=TUNING_SEEDS,
        config={"hparams": hp, "workers": workers},
        repo_root=REPO_ROOT,
    )
    out_path = write_results(RESULTS_DIR / "results.json", payload, meta)
    print(f"\n[V8B-TEST] Wrote compliant 20-seed results to {out_path} in {payload['elapsed_sec']}s\n", flush=True)

    print("=== TASK C1: 1D Polarity Flip (vs LR-Tuned Online Backprop + NE Reset) ===")
    for k, d in payload["taskC1_1d_polarity_flip_mae"].items():
        pre, imm, post = d["pre_mae"], d["imm_post_mae"], d["post_mae"]
        rec = sum(v < 0.35 for v in post["values"])
        print(f"  {k:36s}: pre {pre['mean']:.3f} | imm {imm['mean']:.3f} | steady {post['mean']:.3f} +/- {post['ci95']:.3f} | rec(<0.35): {rec:2d}/20")

    print("\n=== TASK C2: 2D Motor Inversion (vs LR-Tuned Online Backprop + NE Reset) ===")
    for k, d in payload["taskC2_2d_inversion_err"].items():
        pre, imm, post = d["pre_err"], d["imm_post_err"], d["post_err"]
        rec = sum(v < 0.45 for v in post["values"])
        print(f"  {k:36s}: pre {pre['mean']:.3f} | imm {imm['mean']:.3f} | steady {post['mean']:.3f} +/- {post['ci95']:.3f} | rec(<0.45): {rec:2d}/20")

    print("\n=== TASK E: 96-Neuron 3-Task CL (Scale-Matched BioBoidsFinal vs Adam, SI, & EWC) ===")
    for k, d in payload["taskE_cl_96_scale_matched_pct"].items():
        t0r, t1a, t2a, avg = d["t0_ret"], d["t1_acc"], d["t2_acc"], d["avg_acc"]
        print(f"  {k:38s}: T0 {t0r['mean']:5.2f}% | T1 {t1a['mean']:5.2f}% | T2 {t2a['mean']:5.2f}% | Avg {avg['mean']:5.2f}% +/- {avg['ci95']:4.2f}%")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["tune", "test", "both"], default="both")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.mode in ("tune", "both"):
        run_v8b_tuning()
    if args.mode in ("test", "both"):
        run_v8b_test(workers=args.workers)


if __name__ == "__main__":
    main()
