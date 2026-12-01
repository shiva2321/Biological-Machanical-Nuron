"""Pre-registered v4 learning-algorithm benchmark evaluating `BioBoids-v4`.

Directly compares `BioBoids-v4` (row-wise dendritic metaplasticity + efference-copy
normalized NE reset) against `BioBoids-v3` ablations (`row_wise_rms=False`,
`ablate_efference_norm=True`), null controls, and strong baselines across Tasks
A, B (Depth-4), C1 (1D square-wave flip), C2 (2D inversion), and E (3-Task CL).

Pre-registration: `results/boids_local_learning_v4/PREREG.md`.

Usage:
    python -u rpn/benchmarks/boids_local_learning_v4_benchmark.py --mode both --workers 6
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
from rpn.dmcn_v2.local_boids import BioBoidsV4Learner, BoidsLocalConfig

EXP_ID = "boids_local_learning_v4"
RESULTS_DIR = REPO_ROOT / "results" / EXP_ID

DEFAULT_V4_HPARAMS: Dict[str, Any] = {
    "taskA_lr": 0.02,
    "taskB_lr": 0.015,
    "taskC1_lr": 0.06,
    "taskC1_thresh": 2.4,
    "taskC1_rebabble": 18,
    "taskC2_lr": 0.06,
    "taskC2_rebabble": 24,
    "taskE_lr": 0.015,
    "taskE_stiffness": 20.0,
    "taskE_pull": 0.12,
}


def _run_v4_classification(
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
    model = BioBoidsV4Learner(dims, cfg, is_classifier=True, device=x_tr.device)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 941)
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


def eval_v4_taskA_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, float]:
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
            row_wise_rms=True,
            ablate_consolidation=True,
            seed=seed,
        )
        out[f"bioboids_v4_{sub}"] = _run_v4_classification(x_tr, y_tr, x_te, y_te, [24], 2, cfg, epochs=150)
    return out


def eval_v4_taskB_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, float]:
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
            row_wise_rms=True,
            ablate_consolidation=True,
            seed=seed,
        )
        out[f"bioboids_v4_{sub}"] = _run_v4_classification(x_tr, y_tr, x_te, y_te, h_dims, 10, cfg, epochs=40)

    if include_controls:
        # Compare directly against v3 per-synapse RMS on DMCNv2
        cfg_ps = BoidsLocalConfig(
            substrate="dmcn_v2",
            n_spine_scales=0,
            lr=0.005,
            babble_std=0.15,
            pred_aux_weight=0.0,
            row_wise_rms=False,
            ablate_consolidation=True,
            seed=seed,
        )
        out["abl_v4_dmcn_per_synapse_rms"] = _run_v4_classification(x_tr, y_tr, x_te, y_te, h_dims, 10, cfg_ps, epochs=40)
    return out


def eval_v4_taskC1_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    cpu = torch.device("cpu")
    cand_actions = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float32)
    res: Dict[str, Dict[str, float]] = {}

    if include_controls:
        res["ctrl_zero_action"] = _run_damped_embodied_episode(seed, lambda t, o: 0.0)
        res["ctrl_fixed_p"] = _run_damped_embodied_episode(seed, lambda t, o: float(np.clip(1.8 * o[2], -1.0, 1.0)))

    variants = [
        ("bioboids_v4_regular", "regular", 0, False, False, False),
        ("bioboids_v4_dmcn_v2", "dmcn_v2", 4, False, False, False),
    ]
    if include_controls:
        variants.extend(
            [
                ("abl_v4_dmcn_no_efference_norm", "dmcn_v2", 4, False, True, False),
                ("abl_v4_dmcn_no_ne_reset", "dmcn_v2", 4, True, False, False),
                ("ctrl_blind_v4_dmcn_v2", "dmcn_v2", 4, False, False, True),
            ]
        )

    for name, sub, n_sp, abl_ne, abl_eff, blind_flag in variants:
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=n_sp,
            lr=hp["taskC1_lr"],
            pred_lr_gen=hp["taskC1_lr"] * 1.5,
            pred_settle_steps=3,
            pred_settle_lr=0.25,
            ne_reset_thresh=hp["taskC1_thresh"],
            ne_reset_streak=2,
            ne_rebabble_steps=int(hp["taskC1_rebabble"]),
            ne_gen_decay=0.55,
            ne_lr_cap=1.25,
            efference_norm_floor=0.30,
            ablate_ne_reset=abl_ne,
            ablate_efference_norm=abl_eff,
            ablate_sensory_conditioning=True,
            seed=seed,
        )
        m = BioBoidsV4Learner([3, 16], cfg, pred_dim_0=2, is_classifier=False, device=cpu)
        rng_m = np.random.default_rng(seed + 3750)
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


def eval_v4_taskC2_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, Dict[str, float]]:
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
        ("bioboids_v4_regular", "regular", 0, False),
        ("bioboids_v4_dmcn_v2", "dmcn_v2", 4, False),
    ]
    if include_controls:
        variants.append(("abl_v4_dmcn_no_ne_reset", "dmcn_v2", 4, True))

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
            ablate_ne_reset=abl_ne,
            ablate_sensory_conditioning=True,
            seed=seed,
        )
        m = BioBoidsV4Learner([6, 24], cfg, pred_dim_0=4, is_classifier=False, device=cpu)
        rng_m = np.random.default_rng(seed + 3950)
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


def eval_v4_taskE_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, Dict[str, float]]:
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
        ("bioboids_v4_regular", "regular", False),
        ("bioboids_v4_dmcn_v2", "dmcn_v2", False),
    ]
    if include_controls:
        variants.append(("abl_v4_dmcn_no_consolidation", "dmcn_v2", True))

    for name, sub, abl_cons in variants:
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=0,
            lr=hp["taskE_lr"],
            babble_std=0.16,
            pred_aux_weight=0.0,
            row_wise_rms=True,
            consol_rate=0.06,
            consol_stiffness=hp["taskE_stiffness"],
            consol_anchor_pull=hp["taskE_pull"],
            ablate_consolidation=abl_cons,
            seed=seed,
        )
        m = BioBoidsV4Learner([64, 64, 10], cfg, is_classifier=True)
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


def _worker_v4_seed(args: Tuple[int, Dict[str, Any]]):
    seed, hp = args
    torch.set_num_threads(1)
    return (
        seed,
        eval_v4_taskA_seed(seed, hp, include_controls=True),
        eval_v4_taskB_seed(seed, hp, include_controls=True),
        eval_v4_taskC1_seed(seed, hp, include_controls=True),
        eval_v4_taskC2_seed(seed, hp, include_controls=True),
        eval_v4_taskE_seed(seed, hp, include_controls=True),
    )


def run_v4_tuning() -> Dict[str, Any]:
    t0 = time.perf_counter()
    log: Dict[str, Any] = {"tuning_seeds": TUNING_SEEDS, "trials": []}
    best_hp = dict(DEFAULT_V4_HPARAMS)

    # Tune Task B Depth-4 (4 configs)
    best_s = -1e9
    for lr in [0.008, 0.012, 0.016, 0.022]:
        hp_try = dict(best_hp, taskB_lr=lr)
        sc = float(np.mean([eval_v4_taskB_seed(s, hp_try, include_controls=False)["bioboids_v4_dmcn_v2"] for s in TUNING_SEEDS]))
        log["trials"].append({"task": "taskB", "lr": lr, "val_dmcn_acc": sc})
        if sc > best_s:
            best_s, best_hp["taskB_lr"] = sc, lr
    print(f"[V4-TUNE] TaskB done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}%", flush=True)

    # Tune Task C1 1D (4 configs)
    best_e = 1e9
    for thresh, rb in [(2.0, 16), (2.4, 18), (2.8, 18), (2.4, 22)]:
        hp_try = dict(best_hp, taskC1_thresh=thresh, taskC1_rebabble=rb)
        vals = []
        for s in TUNING_SEEDS:
            r = eval_v4_taskC1_seed(s, hp_try, include_controls=False)["bioboids_v4_dmcn_v2"]
            vals.append(r["pre_mae"] + r["post_mae"])
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskC1", "thresh": thresh, "rebabble": rb, "val_pre_plus_post": sc})
        if sc < best_e:
            best_e = sc
            best_hp["taskC1_thresh"], best_hp["taskC1_rebabble"] = thresh, rb
    print(f"[V4-TUNE] TaskC1 done ({time.perf_counter()-t0:.1f}s), best_pre+post={best_e:.3f}", flush=True)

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
    print("[V4-TUNE] Selected hparams:", json.dumps(best_hp, indent=2), flush=True)
    return best_hp


def run_v4_test(workers: int = 6) -> None:
    t0 = time.perf_counter()
    tune_file = RESULTS_DIR / "tuning_log.json"
    hp = json.loads(tune_file.read_text(encoding="utf-8"))["selected_hparams"] if tune_file.exists() else dict(DEFAULT_V4_HPARAMS)

    tA: Dict[str, List[float]] = {}
    tB: Dict[str, List[float]] = {}
    tC1: Dict[str, Dict[str, List[float]]] = {}
    tC2: Dict[str, Dict[str, List[float]]] = {}
    tE: Dict[str, Dict[str, List[float]]] = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        ordered = list(ex.map(_worker_v4_seed, [(s, hp) for s in TEST_SEEDS]))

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

    payload: Dict[str, Any] = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "selected_hparams": hp,
        "taskA_distractor_xor_acc_pct": {k: summarize(v) for k, v in sorted(tA.items())},
        "taskB_depth4_digits_acc_pct": {k: summarize(v) for k, v in sorted(tB.items())},
        "taskC1_1d_polarity_flip_mae": {k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tC1.items())},
        "taskC2_2d_inversion_err": {k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tC2.items())},
        "taskE_rotated_digits_cl_pct": {k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tE.items())},
    }
    meta = build_meta(
        exp_id=EXP_ID,
        seeds=TEST_SEEDS,
        tuning_seeds=TUNING_SEEDS,
        config={"hparams": hp, "workers": workers},
        repo_root=REPO_ROOT,
    )
    out_path = write_results(RESULTS_DIR / "results.json", payload, meta)
    print(f"\n[V4-TEST] Wrote compliant 20-seed results to {out_path} in {payload['elapsed_sec']}s\n", flush=True)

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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["tune", "test", "both"], default="both")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.mode in ("tune", "both"):
        run_v4_tuning()
    if args.mode in ("test", "both"):
        run_v4_test(workers=args.workers)


if __name__ == "__main__":
    main()
