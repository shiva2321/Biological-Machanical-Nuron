"""Pre-registered v6 learning-algorithm benchmark evaluating `BioBoids-v6`.

Tests two targeted learning-algorithm advances (zero neuron-architecture edits):
  1. Floor-Bounded CaMKII Momentum (`denom = sqrt(v_hat) + alpha * RMS(sqrt(v_hat))`)
     across 8D Distractor XOR, Depth-4 Digits, and 784D (28x28) Fashion-MNIST.
  2. Surprise-Gated Dynamic Neuron Recruitment ("Neurogenesis / Silent-Neuron Unsilencing")
     + Local Mushroom-Spine Consolidation at matched 96-neuron capacity on replay-free,
     task-ID-free 3-Task Rotated Digits Continual Learning, alongside mandatory
     Stationary and White-Noise zero-false-positive spawning controls.

Pre-registration: `results/boids_local_learning_v6/PREREG.md`.

Usage:
    python -u rpn/benchmarks/boids_local_learning_v6_benchmark.py --mode both --workers 6
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
from rpn.benchmarks.boids_local_learning_v3_benchmark import generate_rotated_digits_tasks
from rpn.benchmarks.boids_local_learning_v5_benchmark import generate_taskF_fmnist_data
from rpn.dmcn_v2.local_boids import (
    BioBoidsV6Learner,
    Boids3Learner,
    BoidsLocalConfig,
)

EXP_ID = "boids_local_learning_v6"
RESULTS_DIR = REPO_ROOT / "results" / EXP_ID

DEFAULT_V6_HPARAMS: Dict[str, Any] = {
    "taskA_lr": 0.03,
    "taskA_floor": 0.30,
    "taskB_lr": 0.025,
    "taskB_floor": 1.00,
    "taskE_lr": 0.035,
    "taskE_floor": 0.80,
    "taskE_stiffness": 2.0,
    "taskE_lock_omega": 30.0,
    "taskE_pull": 0.06,
    "taskF_lr": 0.025,
    "taskF_floor": 1.50,
}


def _run_v6_classification(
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
    model = BioBoidsV6Learner(dims, cfg, is_classifier=True, device=x_tr.device)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 961)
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
# TASK A: Distractor Noisy XOR
# =============================================================================
def eval_v6_taskA_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, float]:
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
            meta_floor_alpha=hp["taskA_floor"],
            ablate_consolidation=True,
            ablate_dynamic_spawning=True,
            seed=seed,
        )
        out[f"bioboids_v6_{sub}"] = _run_v6_classification(x_tr, y_tr, x_te, y_te, [24], 2, cfg, epochs=150)

    if include_controls:
        cfg_nf = BoidsLocalConfig(
            substrate="dmcn_v2",
            n_spine_scales=0,
            lr=0.02,
            babble_std=0.25,
            ablate_floor_momentum=True,
            ablate_consolidation=True,
            ablate_dynamic_spawning=True,
            seed=seed,
        )
        out["abl_v6_dmcn_no_floor"] = _run_v6_classification(x_tr, y_tr, x_te, y_te, [24], 2, cfg_nf, epochs=150)
    return out


# =============================================================================
# TASK B: Depth-4 10-Class Digits ([64, 64, 48, 32, 10])
# =============================================================================
def eval_v6_taskB_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, float]:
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
            meta_floor_alpha=hp["taskB_floor"],
            ablate_consolidation=True,
            ablate_dynamic_spawning=True,
            seed=seed,
        )
        out[f"bioboids_v6_{sub}"] = _run_v6_classification(x_tr, y_tr, x_te, y_te, h_dims, 10, cfg, epochs=40)

    if include_controls:
        cfg_nf = BoidsLocalConfig(
            substrate="dmcn_v2",
            n_spine_scales=0,
            lr=0.005,
            babble_std=0.15,
            ablate_floor_momentum=True,
            ablate_consolidation=True,
            ablate_dynamic_spawning=True,
            seed=seed,
        )
        out["abl_v6_dmcn_no_floor"] = _run_v6_classification(x_tr, y_tr, x_te, y_te, h_dims, 10, cfg_nf, epochs=40)
    return out


# =============================================================================
# TASK E-v6 + TASK G: Parameter-Matched 96-Neuron 3-Task CL + Spawning Controls
# =============================================================================
def _run_cl_v6(
    tasks: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    cfg: BoidsLocalConfig,
    epochs_per_task: int = 15,
    seed: int = 42,
) -> Dict[str, float]:
    m = BioBoidsV6Learner([64, 96, 10], cfg, is_classifier=True)
    gen = torch.Generator(device="cpu").manual_seed(seed + 5200)
    for x_tr, y_tr, _, _ in tasks:
        n = x_tr.shape[0]
        for _ in range(epochs_per_task):
            perm = torch.randperm(n, generator=gen)
            for i in range(0, n, 64):
                idx = perm[i : i + 64]
                xb, yb = x_tr[idx], y_tr[idx]

                def score_fn(logits: torch.Tensor, _yb=yb) -> torch.Tensor:
                    return torch.log_softmax(logits, dim=1).gather(1, _yb.unsqueeze(1)).squeeze(1)

                m.local_batch_step(xb, score_fn)
    accs = [float((m(xe, stateless_eval=True).argmax(dim=1) == ye).float().mean().item() * 100.0) for _, _, xe, ye in tasks]
    return {
        "t0_ret": accs[0],
        "t1_acc": accs[1],
        "t2_acc": accs[2],
        "avg_acc": float(np.mean(accs)),
        "spawn_events": float(m.spawn_events),
        "final_active_neurons": float(m.active_counts[0]),
    }


def eval_v6_taskEG_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    seed_all(seed)
    tasks = generate_rotated_digits_tasks(seed)
    epochs_per_task = 15
    res_e: Dict[str, Dict[str, float]] = {}
    res_g: Dict[str, float] = {}

    if include_controls:
        # Parameter-matched 96-neuron Backprop Adam CL baseline (0 replay, 0 task IDs)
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
        res_e["base_backprop_adam_cl_96"] = {
            "t0_ret": accs[0], "t1_acc": accs[1], "t2_acc": accs[2],
            "avg_acc": float(np.mean(accs)), "spawn_events": 0.0, "final_active_neurons": 96.0,
        }

    # BioBoids-v6 with Dynamic Spawning + Mushroom-Spine Consolidation (32 -> 64 -> 96, 0 task IDs)
    for sub in ("regular", "dmcn_v2"):
        cfg_sp = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=0,
            lr=hp["taskE_lr"],
            babble_std=0.16,
            meta_floor_alpha=hp["taskE_floor"],
            consol_rate=0.04,
            consol_stiffness=hp["taskE_stiffness"],
            consol_anchor_pull=hp["taskE_pull"],
            spawn_init_frac=0.34,
            spawn_step_frac=0.33,
            spawn_surprise_margin=0.45,
            spawn_mastery_thresh=0.65,
            spawn_cooldown_steps=80,
            spawn_lock_omega=hp["taskE_lock_omega"],
            ablate_consolidation=False,
            ablate_dynamic_spawning=False,
            seed=seed,
        )
        res_e[f"bioboids_v6_{sub}_spawn"] = _run_cl_v6(tasks, cfg_sp, epochs_per_task=epochs_per_task, seed=seed)

    if include_controls:
        # Parameter-matched ablations on DMCNv2 (all 96 neurons active from step 0)
        cfg_nosp = BoidsLocalConfig(
            substrate="dmcn_v2", n_spine_scales=0, lr=hp["taskE_lr"], babble_std=0.16,
            meta_floor_alpha=hp["taskE_floor"], consol_rate=0.06, consol_stiffness=10.0,
            consol_anchor_pull=0.08, ablate_consolidation=False, ablate_dynamic_spawning=True, seed=seed,
        )
        res_e["abl_v6_dmcn_no_spawning_96"] = _run_cl_v6(tasks, cfg_nosp, epochs_per_task=epochs_per_task, seed=seed)

        cfg_nocons = BoidsLocalConfig(
            substrate="dmcn_v2", n_spine_scales=0, lr=hp["taskE_lr"], babble_std=0.16,
            meta_floor_alpha=hp["taskE_floor"], ablate_consolidation=True, ablate_dynamic_spawning=True, seed=seed,
        )
        res_e["abl_v6_dmcn_no_consolidation_96"] = _run_cl_v6(tasks, cfg_nocons, epochs_per_task=epochs_per_task, seed=seed)

        # TASK G: Anti-Timer Dynamic Spawning Null Controls (exact same config as bioboids_v6_dmcn_v2_spawn!)
        cfg_ctrl = BoidsLocalConfig(
            substrate="dmcn_v2", n_spine_scales=0, lr=hp["taskE_lr"], babble_std=0.16,
            meta_floor_alpha=hp["taskE_floor"], consol_rate=0.04, consol_stiffness=hp["taskE_stiffness"],
            consol_anchor_pull=hp["taskE_pull"], spawn_init_frac=0.34, spawn_step_frac=0.33,
            spawn_surprise_margin=0.45, spawn_mastery_thresh=0.65, spawn_cooldown_steps=80,
            spawn_lock_omega=hp["taskE_lock_omega"], seed=seed,
        )
        # Control G1: Stationary Task 0 for 45 epochs (3 x 15) -> MUST have 0 false spawns!
        stat_tasks = [tasks[0], tasks[0], tasks[0]]
        stat_out = _run_cl_v6(stat_tasks, cfg_ctrl, epochs_per_task=epochs_per_task, seed=seed)
        res_g["ctrl_spawn_stationary_fp"] = stat_out["spawn_events"]

        # Control G2: Pure Gaussian White Noise + random labels for 45 epochs -> MUST have 0 false spawns!
        rng_wn = torch.Generator(device="cpu").manual_seed(seed + 7777)
        x_wn = torch.randn(tasks[0][0].shape, dtype=tasks[0][0].dtype, generator=rng_wn)
        y_wn = torch.randint(0, 10, tasks[0][1].shape, generator=rng_wn)
        wn_tasks = [(x_wn, y_wn, tasks[0][2], tasks[0][3])] * 3
        wn_out = _run_cl_v6(wn_tasks, cfg_ctrl, epochs_per_task=epochs_per_task, seed=seed)
        res_g["ctrl_spawn_whitenoise_fp"] = wn_out["spawn_events"]

        # Genuine shifted stream adaptive spawns
        res_g["shift_spawn_dmcn_v2"] = res_e["bioboids_v6_dmcn_v2_spawn"]["spawn_events"]
        res_g["shift_spawn_regular"] = res_e["bioboids_v6_regular_spawn"]["spawn_events"]

    return res_e, res_g


# =============================================================================
# TASK F: Real 784D (28x28) Fashion-MNIST 10-Class Scaling Stress Test (GPU!)
# =============================================================================
def eval_v6_taskF_seed(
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
            meta_floor_alpha=hp["taskF_floor"],
            ablate_consolidation=True,
            ablate_dynamic_spawning=True,
            seed=seed,
        )
        out[f"bioboids_v6_{sub}"] = _run_v6_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 10, cfg, epochs=epochs, batch_size=bsz
        )

    if include_controls:
        # Ablate variance floor (-> v3 Adam on 784D)
        cfg_nf = BoidsLocalConfig(
            substrate="dmcn_v2", n_spine_scales=0, lr=0.005, babble_std=0.15,
            ablate_floor_momentum=True, ablate_consolidation=True, ablate_dynamic_spawning=True, seed=seed,
        )
        out["abl_v6_dmcn_no_floor"] = _run_v6_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 10, cfg_nf, epochs=epochs, batch_size=bsz
        )
        # Ablate metaplasticity (-> pure raw single-scalar babbling)
        cfg_nm = BoidsLocalConfig(
            substrate="dmcn_v2", n_spine_scales=0, lr=0.03, babble_std=0.15,
            ablate_metaplasticity=True, ablate_consolidation=True, ablate_dynamic_spawning=True, seed=seed,
        )
        out["abl_v6_dmcn_no_metaplasticity"] = _run_v6_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 10, cfg_nm, epochs=epochs, batch_size=bsz
        )
    return out


def _worker_v6_cpu_seed(args: Tuple[int, Dict[str, Any]]):
    seed, hp = args
    torch.set_num_threads(1)
    rA = eval_v6_taskA_seed(seed, hp, include_controls=True)
    rB = eval_v6_taskB_seed(seed, hp, include_controls=True)
    rE, rG = eval_v6_taskEG_seed(seed, hp, include_controls=True)
    return seed, rA, rB, rE, rG


def run_v6_tuning(fmnist_device: torch.device) -> Dict[str, Any]:
    t0 = time.perf_counter()
    log: Dict[str, Any] = {"tuning_seeds": TUNING_SEEDS, "trials": []}
    best_hp = dict(DEFAULT_V6_HPARAMS)

    # Task A (3 configs)
    best_s = -1e9
    for lr, fl in [(0.025, 0.25), (0.04, 0.50), (0.06, 0.80)]:
        hp_try = dict(best_hp, taskA_lr=lr, taskA_floor=fl)
        sc = float(np.mean([eval_v6_taskA_seed(s, hp_try, include_controls=False)["bioboids_v6_dmcn_v2"] for s in TUNING_SEEDS]))
        log["trials"].append({"task": "taskA", "lr": lr, "floor": fl, "val_dmcn_acc": sc})
        if sc > best_s:
            best_s, best_hp["taskA_lr"], best_hp["taskA_floor"] = sc, lr, fl
    print(f"[V6-TUNE] TaskA done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}%", flush=True)

    # Task B Depth-4 (4 configs)
    best_s = -1e9
    for lr, fl in [(0.02, 0.8), (0.035, 1.5), (0.05, 2.0), (0.07, 3.0)]:
        hp_try = dict(best_hp, taskB_lr=lr, taskB_floor=fl)
        sc = float(np.mean([eval_v6_taskB_seed(s, hp_try, include_controls=False)["bioboids_v6_dmcn_v2"] for s in TUNING_SEEDS]))
        log["trials"].append({"task": "taskB", "lr": lr, "floor": fl, "val_dmcn_acc": sc})
        if sc > best_s:
            best_s, best_hp["taskB_lr"], best_hp["taskB_floor"] = sc, lr, fl
    print(f"[V6-TUNE] TaskB done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}%", flush=True)

    # Task E Dynamic Spawning CL (4 configs)
    best_s = -1e9
    for lr, fl, lock_w in [(0.03, 1.0, 20.0), (0.045, 1.5, 30.0), (0.06, 2.0, 40.0), (0.045, 1.5, 50.0)]:
        hp_try = dict(best_hp, taskE_lr=lr, taskE_floor=fl, taskE_lock_omega=lock_w)
        vals = []
        for s in TUNING_SEEDS:
            rE, _ = eval_v6_taskEG_seed(s, hp_try, include_controls=False)
            vals.append(rE["bioboids_v6_dmcn_v2_spawn"]["avg_acc"])
        sc = float(np.mean(vals))
        log["trials"].append({"task": "taskE_spawn", "lr": lr, "floor": fl, "lock_omega": lock_w, "val_avg_acc": sc})
        if sc > best_s:
            best_s = sc
            best_hp["taskE_lr"], best_hp["taskE_floor"], best_hp["taskE_lock_omega"] = lr, fl, lock_w
    print(f"[V6-TUNE] TaskE Spawn done ({time.perf_counter()-t0:.1f}s), best_avg={best_s:.2f}%", flush=True)

    # Task F 784D Fashion-MNIST (4 configs on GPU!)
    best_s = -1e9
    for lr, fl in [(0.02, 1.0), (0.04, 2.0), (0.06, 3.0), (0.08, 4.0)]:
        hp_try = dict(best_hp, taskF_lr=lr, taskF_floor=fl)
        sc = float(np.mean([eval_v6_taskF_seed(s, hp_try, fmnist_device, include_controls=False)["bioboids_v6_dmcn_v2"] for s in TUNING_SEEDS]))
        log["trials"].append({"task": "taskF_fmnist", "lr": lr, "floor": fl, "val_dmcn_acc": sc})
        if sc > best_s:
            best_s, best_hp["taskF_lr"], best_hp["taskF_floor"] = sc, lr, fl
    print(f"[V6-TUNE] TaskF 784D Fashion-MNIST done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}%", flush=True)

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
    print("[V6-TUNE] Selected hparams:", json.dumps(best_hp, indent=2), flush=True)
    return best_hp


def run_v6_test(workers: int, fmnist_device: torch.device) -> None:
    t0 = time.perf_counter()
    tune_file = RESULTS_DIR / "tuning_log.json"
    hp = json.loads(tune_file.read_text(encoding="utf-8"))["selected_hparams"] if tune_file.exists() else dict(DEFAULT_V6_HPARAMS)

    tA: Dict[str, List[float]] = {}
    tB: Dict[str, List[float]] = {}
    tE: Dict[str, Dict[str, List[float]]] = {}
    tG: Dict[str, List[float]] = {}
    tF: Dict[str, List[float]] = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        ordered = list(ex.map(_worker_v6_cpu_seed, [(s, hp) for s in TEST_SEEDS]))

    for _, rA, rB, rE, rG in ordered:
        for k, v in rA.items():
            tA.setdefault(k, []).append(v)
        for k, v in rB.items():
            tB.setdefault(k, []).append(v)
        for k, d in rE.items():
            tE.setdefault(k, {"t0_ret": [], "t1_acc": [], "t2_acc": [], "avg_acc": [], "spawn_events": [], "final_active_neurons": []})
            for m, v in d.items():
                tE[k][m].append(v)
        for k, v in rG.items():
            tG.setdefault(k, []).append(v)
    print(f"[V6-TEST] Completed CPU tasks A/B/E/G ({time.perf_counter()-t0:.1f}s)", flush=True)

    for idx, s in enumerate(TEST_SEEDS):
        rF = eval_v6_taskF_seed(s, hp, fmnist_device, include_controls=True)
        for k, v in rF.items():
            tF.setdefault(k, []).append(v)
        if (idx + 1) % 5 == 0 or idx == 0:
            print(f"[V6-TEST] TaskF 784D Fashion-MNIST {idx+1}/{len(TEST_SEEDS)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    payload: Dict[str, Any] = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "fmnist_device": str(fmnist_device),
        "selected_hparams": hp,
        "taskA_distractor_xor_acc_pct": {k: summarize(v) for k, v in sorted(tA.items())},
        "taskB_depth4_digits_acc_pct": {k: summarize(v) for k, v in sorted(tB.items())},
        "taskE_v6_cl_96_pct": {k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(tE.items())},
        "taskG_spawning_controls": {k: summarize(v) for k, v in sorted(tG.items())},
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
    print(f"\n[V6-TEST] Wrote compliant 20-seed results to {out_path} in {payload['elapsed_sec']}s\n", flush=True)

    print("=== TASK A: Distractor Noisy XOR ===")
    for k, s in payload["taskA_distractor_xor_acc_pct"].items():
        print(f"  {k:34s}: {s['mean']:6.2f}% +/- {s['ci95']:5.2f}% (SD {s['sd']:5.2f})")

    print("\n=== TASK B: Depth-4 Digits 10-Class ===")
    for k, s in payload["taskB_depth4_digits_acc_pct"].items():
        print(f"  {k:34s}: {s['mean']:6.2f}% +/- {s['ci95']:5.2f}% (SD {s['sd']:5.2f})")

    print("\n=== TASK E-v6: Parameter-Matched 96-Neuron 3-Task Continual Learning (0 replay, 0 task IDs) ===")
    for k, d in payload["taskE_v6_cl_96_pct"].items():
        t0r, t1a, t2a, avg, sp = d["t0_ret"], d["t1_acc"], d["t2_acc"], d["avg_acc"], d["spawn_events"]
        print(
            f"  {k:32s}: T0 {t0r['mean']:5.2f}% | T1 {t1a['mean']:5.2f}% | T2 {t2a['mean']:5.2f}% | "
            f"Avg {avg['mean']:5.2f}% +/- {avg['ci95']:4.2f}% | spawns {sp['mean']:.2f}"
        )

    print("\n=== TASK G: Anti-Timer Dynamic Spawning Controls (Spawns per 45-epoch run) ===")
    for k, s in payload["taskG_spawning_controls"].items():
        nonzero = sum(v > 0 for v in s["values"])
        print(f"  {k:32s}: mean {s['mean']:.2f} +/- {s['ci95']:.2f} [min {s['min']:.0f}, max {s['max']:.0f}] | >0 in {nonzero}/20 seeds")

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
        run_v6_tuning(fmnist_dev)
    if args.mode in ("test", "both"):
        run_v6_test(workers=args.workers, fmnist_device=fmnist_dev)


if __name__ == "__main__":
    main()
