"""Pre-registered 4-task v2 benchmark evaluating unified `HybridBioBoids-5`.

Tests `HybridBioBoids-5` (local predictive coding + Dopamine scalar valence +
Noradrenaline prediction-surprise gating) across BOTH:
  - Regular point neurons (`substrate="regular"`)
  - `DMCNv2` stateful dendritic neurons (`substrate="dmcn_v2"`)

Alongside `v1` references (`NeuroBoids-4`, `PredBoids-4`), causal ablations
(`ablate_ne_surprise`, `ablate_predictive_term`, `ablate_da_modulation`,
`ablate_spine_bank`, `ablate_sensory_conditioning`), mandatory null controls,
and strong baselines (`Backprop Adam MLP`, `Online Backprop Active Inference`,
`Online AR(8) RLS`).

Pre-registration: `results/boids_local_learning_v2/PREREG.md`.

Usage:
    python -u rpn/benchmarks/boids_local_learning_v2_benchmark.py --mode both --workers 6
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
    _run_neuro_boids_classification,
    _train_local_readout_acc,
    generate_task1_data,
    generate_task2_data,
    generate_task4_stream,
    seed_all,
    summarize,
)
from rpn.dmcn_v2.local_boids import (
    BoidsLocalConfig,
    HybridBioBoids5Learner,
)

EXP_ID = "boids_local_learning_v2"
RESULTS_DIR = REPO_ROOT / "results" / EXP_ID

DEFAULT_V2_HPARAMS: Dict[str, Any] = {
    "task1_lr": 0.12,
    "task1_sigma": 0.25,
    "task1_pred_aux": 0.05,
    "task2_lr": 0.03,
    "task2_sigma": 0.15,
    "task2_pred_aux": 0.10,
    "task3_lr": 0.06,
    "task3_ne_gain": 2.5,
    "task4_lr": 0.10,
    "task4_ne_gain": 2.5,
}


def _run_hybrid5_classification(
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
    model = HybridBioBoids5Learner(dims, cfg, is_classifier=True, device=x_tr.device)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 921)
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

            model.hybrid_scalar_batch_step(xb, score_fn)

    preds = model(x_te, stateless_eval=True).argmax(dim=1)
    return float((preds == y_te).float().mean().item() * 100.0)


# =============================================================================
# TASK 1: Distractor Noisy XOR (identical data/budget to v1)
# =============================================================================
def eval_v2_task1_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, float]:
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
        # v1 reference NeuroBoids-4 on DMCNv2 in same script
        cfg_v1 = BoidsLocalConfig(
            substrate="dmcn_v2", n_spine_scales=0, lr=0.12, babble_std=0.25, seed=seed
        )
        out["v1_neuroboids4_dmcn_v2"] = _run_neuro_boids_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 2, cfg_v1, epochs=epochs
        )

    for sub in ("regular", "dmcn_v2"):
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=0,
            lr=hp["task1_lr"],
            babble_std=hp["task1_sigma"],
            pred_aux_weight=hp["task1_pred_aux"],
            pred_lr_gen=0.04,
            seed=seed,
        )
        out[f"hybrid5_{sub}"] = _run_hybrid5_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 2, cfg, epochs=epochs
        )

    if include_controls:
        # Causal ablations on DMCNv2 HybridBioBoids-5
        for abl_name, kwargs in [
            ("abl_hybrid5_dmcn_no_ne", {"ablate_ne_surprise": True}),
            ("abl_hybrid5_dmcn_no_pred", {"ablate_predictive_term": True}),
            ("abl_hybrid5_dmcn_no_da", {"ablate_da_modulation": True}),
            ("abl_hybrid5_dmcn_no_active_dendrite", {"ablate_dcaap": True, "ablate_multiplicative": True}),
        ]:
            cfg_a = BoidsLocalConfig(
                substrate="dmcn_v2",
                n_spine_scales=0,
                lr=hp["task1_lr"],
                babble_std=hp["task1_sigma"],
                pred_aux_weight=hp["task1_pred_aux"],
                pred_lr_gen=0.04,
                seed=seed,
                **kwargs,
            )
            out[abl_name] = _run_hybrid5_classification(x_tr, y_tr, x_te, y_te, h_dims, 2, cfg_a, epochs=epochs)
    return out


# =============================================================================
# TASK 2: Real 8x8 Handwritten Digits 10-Class (identical data/budget to v1)
# =============================================================================
def eval_v2_task2_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, float]:
    seed_all(seed)
    cpu = torch.device("cpu")
    x_tr, y_tr, x_te, y_te = generate_task2_data(seed, cpu)
    epochs = 40
    h_dims = [64, 32]
    out: Dict[str, float] = {}

    if include_controls:
        maj = int(torch.bincount(y_tr).argmax().item())
        out["ctrl_majority"] = float((y_te == maj).float().mean().item() * 100.0)
        out["ctrl_blind"] = _train_local_readout_acc(
            torch.zeros_like(x_tr), y_tr, torch.zeros_like(x_te), y_te, 10, seed, epochs=60
        )
        out["base_backprop_mlp"] = _run_backprop_mlp(
            x_tr, y_tr, x_te, y_te, h_dims, 10, seed, epochs=epochs, lr=3e-3
        )
        cfg_v1 = BoidsLocalConfig(
            substrate="dmcn_v2", n_spine_scales=0, lr=0.03, babble_std=0.15, seed=seed
        )
        out["v1_neuroboids4_dmcn_v2"] = _run_neuro_boids_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 10, cfg_v1, epochs=epochs
        )

    for sub in ("regular", "dmcn_v2"):
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=0,
            lr=hp["task2_lr"],
            babble_std=hp["task2_sigma"],
            pred_aux_weight=hp["task2_pred_aux"],
            pred_lr_gen=0.03,
            seed=seed,
        )
        out[f"hybrid5_{sub}"] = _run_hybrid5_classification(
            x_tr, y_tr, x_te, y_te, h_dims, 10, cfg, epochs=epochs
        )

    if include_controls:
        for abl_name, kwargs in [
            ("abl_hybrid5_dmcn_no_ne", {"ablate_ne_surprise": True}),
            ("abl_hybrid5_dmcn_no_pred", {"ablate_predictive_term": True}),
            ("abl_hybrid5_dmcn_no_da", {"ablate_da_modulation": True}),
        ]:
            cfg_a = BoidsLocalConfig(
                substrate="dmcn_v2",
                n_spine_scales=0,
                lr=hp["task2_lr"],
                babble_std=hp["task2_sigma"],
                pred_aux_weight=hp["task2_pred_aux"],
                pred_lr_gen=0.03,
                seed=seed,
                **kwargs,
            )
            out[abl_name] = _run_hybrid5_classification(x_tr, y_tr, x_te, y_te, h_dims, 10, cfg_a, epochs=epochs)
    return out


# =============================================================================
# TASK 3v2: Damped Embodied Baby-Loop Sensorimotor Tracking + Polarity Flip
# =============================================================================
def _run_damped_embodied_episode(
    seed: int,
    step_fn: Callable[[int, np.ndarray], float],
    blind: bool = False,
) -> Dict[str, float]:
    """Frozen 500-step damped viscoelastic limb episode with unannounced polarity flip at t=250."""
    rng = np.random.default_rng(seed + 3500)
    phi = float(rng.uniform(0.0, 2.0 * math.pi))
    p = 0.0
    v = 0.0
    errs: List[float] = []

    for t in range(500):
        s_wave = math.sin(0.04 * t + phi)
        sgn = 1.0 if s_wave >= 0.0 else -1.0
        g = 0.85 * sgn + 0.35 * math.sin(0.11 * t)
        obs = np.zeros(4, dtype=np.float32) if blind else np.array([p, v, g - p, g], dtype=np.float32)
        a = float(np.clip(step_fn(t, obs), -1.0, 1.0))

        sign_t = 1.0 if t < 250 else -1.0
        v = 0.45 * v - 0.15 * p + 0.95 * sign_t * a
        p = float(np.clip(p + 0.40 * v, -2.2, 2.2))

        s_next = math.sin(0.04 * (t + 1) + phi)
        sgn_n = 1.0 if s_next >= 0.0 else -1.0
        g_next = 0.85 * sgn_n + 0.35 * math.sin(0.11 * (t + 1))
        errs.append(abs(g_next - p))

    arr = np.asarray(errs, dtype=np.float64)
    return {
        "pre_mae": float(arr[100:250].mean()),
        "imm_post_mae": float(arr[250:330].mean()),
        "post_mae": float(arr[330:500].mean()),
    }


def eval_v2_task3_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, Dict[str, float]]:
    seed_all(seed)
    cpu = torch.device("cpu")
    cand_actions = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float32)
    res: Dict[str, Dict[str, float]] = {}

    if include_controls:
        res["ctrl_zero_action"] = _run_damped_embodied_episode(seed, lambda t, o: 0.0)
        rng_r = np.random.default_rng(seed + 3501)
        res["ctrl_random"] = _run_damped_embodied_episode(seed, lambda t, o: float(rng_r.uniform(-1.0, 1.0)))
        res["ctrl_fixed_p"] = _run_damped_embodied_episode(seed, lambda t, o: float(np.clip(1.8 * o[2], -1.0, 1.0)))

        # Strong Baseline: Online Backprop Adam Forward-Model Active Inference (identical 50-step babbling!)
        seed_all(seed + 3510)
        bp_net = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 2))
        bp_opt = torch.optim.Adam(bp_net.parameters(), lr=0.04)
        bp_rng = np.random.default_rng(seed + 3511)
        bp_prev: List[Optional[torch.Tensor]] = [None]

        def bp_step(t: int, o: np.ndarray) -> float:
            pv_now = torch.tensor([o[0], o[1]], dtype=torch.float32).unsqueeze(0)
            if bp_prev[0] is not None:
                pred = bp_net(bp_prev[0].unsqueeze(0))
                loss = ((pred - pv_now) ** 2).mean()
                bp_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(bp_net.parameters(), 2.0)
                bp_opt.step()
            if t < 50:
                a_ch = float(bp_rng.uniform(-0.8, 0.8))
            else:
                with torch.no_grad():
                    g_t = float(o[3])
                    best_a, best_c = 0.0, 1e9
                    for a_c in cand_actions:
                        xin = torch.tensor([[o[0], o[1], float(a_c.item())]], dtype=torch.float32)
                        p_hat = float(bp_net(xin)[0, 0].item())
                        cost = abs(p_hat - g_t)
                        if cost < best_c:
                            best_c, best_a = cost, float(a_c.item())
                a_ch = float(np.clip(best_a + bp_rng.normal(0.0, 0.08), -1.0, 1.0))
            bp_prev[0] = torch.tensor([o[0], o[1], a_ch], dtype=torch.float32)
            return a_ch

        res["base_online_backprop_activeinf"] = _run_damped_embodied_episode(seed, bp_step)

    # HybridBioBoids-5 Active Inference variants (Regular vs DMCNv2 + causal ablations + blind)
    configs_t3: List[Tuple[str, str, int, bool, bool, bool]] = [
        ("hybrid5_regular", "regular", 0, False, False, False),
        ("hybrid5_dmcn_v2", "dmcn_v2", 4, False, False, False),
    ]
    if include_controls:
        configs_t3.extend(
            [
                ("abl_hybrid5_dmcn_no_ne_surprise", "dmcn_v2", 4, True, False, False),
                ("abl_hybrid5_regular_no_ne_surprise", "regular", 0, True, False, False),
                ("abl_hybrid5_dmcn_no_spines", "dmcn_v2", 4, False, True, False),
                ("ctrl_blind_hybrid5_dmcn_v2", "dmcn_v2", 4, False, False, True),
            ]
        )

    for name, sub, n_sp, abl_ne, abl_sp, blind_flag in configs_t3:
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=n_sp,
            lr=hp["task3_lr"],
            pred_lr_gen=hp["task3_lr"] * 1.5,
            pred_settle_steps=3,
            pred_settle_lr=0.25,
            ne_gain=hp["task3_ne_gain"],
            ne_max=4.0,
            ne_ema=0.08,
            ablate_ne_surprise=abl_ne,
            ablate_spine_bank=abl_sp,
            ablate_sensory_conditioning=True,  # preserve absolute proprioceptive sign/scale
            seed=seed,
        )
        m = HybridBioBoids5Learner([3, 16], cfg, pred_dim_0=2, is_classifier=False, device=cpu)
        rng_m = np.random.default_rng(seed + 3600)
        prev_in: List[Optional[torch.Tensor]] = [None]
        ne_box = [1.0]

        def hybrid_step(
            t: int,
            o: np.ndarray,
            _m=m,
            _rng=rng_m,
            _prev=prev_in,
            _ne=ne_box,
        ) -> float:
            pv_now = torch.tensor([[o[0], o[1]]], dtype=torch.float32)
            if _prev[0] is not None:
                _, _, ne_val = _m.online_predictive_step(_prev[0].unsqueeze(0), pv_now, dt=1.0)
                _ne[0] = ne_val

            if t < 50:
                # Developmental infant motor babbling phase (learn body sensorimotor contingency)
                a_ch = float(_rng.uniform(-0.8, 0.8))
            else:
                g_t = float(o[3])
                best_a, best_c = 0.0, 1e9
                for a_c in cand_actions:
                    xin = torch.tensor([o[0], o[1], float(a_c.item())], dtype=torch.float32)
                    p_hat = float(_m.predict_local_obs(xin, dt=1.0, stateless_eval=True)[0].item())
                    cost = abs(p_hat - g_t)
                    if cost < best_c:
                        best_c, best_a = cost, float(a_c.item())
                # NE surprise transiently boosts exploratory motor babbling during polarity flip!
                bab_sig = 0.06 * math.sqrt(max(1.0, _ne[0]))
                a_ch = float(np.clip(best_a + _rng.normal(0.0, bab_sig), -1.0, 1.0))

            _prev[0] = torch.tensor([o[0], o[1], a_ch], dtype=torch.float32)
            return a_ch

        res[name] = _run_damped_embodied_episode(seed, hybrid_step, blind=blind_flag)

    return res


# =============================================================================
# TASK 4: Non-Stationary Stream + 5x Gain & Frequency Shock (identical to v1)
# =============================================================================
def eval_v2_task4_seed(seed: int, hp: Dict[str, Any], include_controls: bool = True) -> Dict[str, Dict[str, float]]:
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
        res["ctrl_predict_zero"] = score_preds(np.zeros_like(y_next))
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
        ("hybrid5_regular", "regular", 0, False, False, False, False),
        ("hybrid5_dmcn_v2", "dmcn_v2", 4, False, False, False, False),
    ]
    if include_controls:
        variants.extend(
            [
                ("abl_hybrid5_dmcn_no_ne_surprise", "dmcn_v2", 4, True, False, False, False),
                ("abl_hybrid5_dmcn_no_spines", "dmcn_v2", 4, False, True, False, False),
                ("abl_hybrid5_dmcn_no_rms", "dmcn_v2", 4, False, False, True, False),
                ("ctrl_shuffled_time_dmcn_v2", "dmcn_v2", 4, False, False, False, True),
            ]
        )

    for name, sub, n_sp, abl_ne, abl_sp, abl_rms, shuf_time in variants:
        cfg = BoidsLocalConfig(
            substrate=sub,
            n_spine_scales=n_sp,
            lr=hp["task4_lr"],
            pred_lr_gen=hp["task4_lr"] * 1.5,
            pred_settle_steps=3,
            pred_settle_lr=0.25,
            ne_gain=hp["task4_ne_gain"],
            ne_max=4.0,
            ne_ema=0.08,
            ablate_ne_surprise=abl_ne,
            ablate_spine_bank=abl_sp,
            ablate_sensory_conditioning=abl_rms,
            seed=seed,
        )
        m = HybridBioBoids5Learner([1, 16], cfg, pred_dim_0=1, is_classifier=False, device=cpu)
        preds = np.zeros_like(y_next)
        y_src = y_curr.copy()
        if shuf_time:
            rng_s = np.random.default_rng(seed + 4555)
            rng_s.shuffle(y_src)
        e_rms = 1.0
        for t in range(len(y_curr)):
            xt = torch.tensor([float(y_src[t])], dtype=torch.float32)
            raw_pred = float(m.predict_local_obs(xt, dt=1.0, stateless_eval=True)[0].item())
            if sub == "dmcn_v2" and (not abl_rms):
                e_rms = max(0.95 * e_rms, float(y_src[t]) ** 2)
                s_env = math.sqrt(e_rms + 1e-6)
                preds[t] = float(np.clip(raw_pred * s_env, -50.0, 50.0))
                targ_norm = float(y_next[t]) / s_env
            else:
                preds[t] = float(np.clip(raw_pred, -50.0, 50.0))
                targ_norm = float(y_next[t])
            m.online_predictive_step(xt.unsqueeze(0), torch.tensor([[targ_norm]], dtype=torch.float32), dt=1.0)
        res[name] = score_preds(preds)

    return res


def _worker_v2_seed(args: Tuple[int, Dict[str, Any]]):
    seed, hp = args
    torch.set_num_threads(1)
    r1 = eval_v2_task1_seed(seed, hp, include_controls=True)
    r2 = eval_v2_task2_seed(seed, hp, include_controls=True)
    r3 = eval_v2_task3_seed(seed, hp, include_controls=True)
    r4 = eval_v2_task4_seed(seed, hp, include_controls=True)
    return seed, r1, r2, r3, r4


# =============================================================================
# Validation Tuning (strictly <= 4 configs per task on TUNING_SEEDS = [100..102])
# =============================================================================
def run_v2_tuning() -> Dict[str, Any]:
    t0 = time.perf_counter()
    log: Dict[str, Any] = {"tuning_seeds": TUNING_SEEDS, "trials": []}
    best_hp = dict(DEFAULT_V2_HPARAMS)

    # Task 1 (4 configs)
    t1_grid = [(0.12, 0.25, 0.02), (0.12, 0.25, 0.08), (0.16, 0.28, 0.02), (0.10, 0.22, 0.05)]
    best_s = -1e9
    for lr, sig, aux in t1_grid:
        hp_try = dict(best_hp, task1_lr=lr, task1_sigma=sig, task1_pred_aux=aux)
        vals = [eval_v2_task1_seed(s, hp_try, include_controls=False)["hybrid5_dmcn_v2"] for s in TUNING_SEEDS]
        sc = float(np.mean(vals))
        log["trials"].append({"task": "task1", "lr": lr, "sigma": sig, "pred_aux": aux, "val_dmcn_acc": sc})
        if sc > best_s:
            best_s = sc
            best_hp["task1_lr"], best_hp["task1_sigma"], best_hp["task1_pred_aux"] = lr, sig, aux
    print(f"[V2-TUNE] Task1 done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}%", flush=True)

    # Task 2 (4 configs)
    t2_grid = [(0.03, 0.15, 0.05), (0.03, 0.15, 0.15), (0.04, 0.18, 0.08), (0.025, 0.14, 0.05)]
    best_s = -1e9
    for lr, sig, aux in t2_grid:
        hp_try = dict(best_hp, task2_lr=lr, task2_sigma=sig, task2_pred_aux=aux)
        vals = [eval_v2_task2_seed(s, hp_try, include_controls=False)["hybrid5_dmcn_v2"] for s in TUNING_SEEDS]
        sc = float(np.mean(vals))
        log["trials"].append({"task": "task2", "lr": lr, "sigma": sig, "pred_aux": aux, "val_dmcn_acc": sc})
        if sc > best_s:
            best_s = sc
            best_hp["task2_lr"], best_hp["task2_sigma"], best_hp["task2_pred_aux"] = lr, sig, aux
    print(f"[V2-TUNE] Task2 done ({time.perf_counter()-t0:.1f}s), best={best_s:.2f}%", flush=True)

    # Task 3v2 (4 configs)
    t3_grid = [(0.04, 2.0), (0.06, 2.5), (0.08, 3.0), (0.10, 2.5)]
    best_e = 1e9
    for lr, neg in t3_grid:
        hp_try = dict(best_hp, task3_lr=lr, task3_ne_gain=neg)
        vals = []
        for s in TUNING_SEEDS:
            r = eval_v2_task3_seed(s, hp_try, include_controls=False)["hybrid5_dmcn_v2"]
            vals.append(0.5 * (r["imm_post_mae"] + r["post_mae"]))
        sc = float(np.mean(vals))
        log["trials"].append({"task": "task3v2", "lr": lr, "ne_gain": neg, "val_post_mae": sc})
        if sc < best_e:
            best_e = sc
            best_hp["task3_lr"], best_hp["task3_ne_gain"] = lr, neg
    print(f"[V2-TUNE] Task3v2 done ({time.perf_counter()-t0:.1f}s), best_post_mae={best_e:.3f}", flush=True)

    # Task 4 (4 configs)
    t4_grid = [(0.08, 2.0), (0.10, 2.5), (0.12, 3.0), (0.15, 2.5)]
    best_e = 1e9
    for lr, neg in t4_grid:
        hp_try = dict(best_hp, task4_lr=lr, task4_ne_gain=neg)
        vals = []
        for s in TUNING_SEEDS:
            r = eval_v2_task4_seed(s, hp_try, include_controls=False)["hybrid5_dmcn_v2"]
            vals.append(0.5 * (r["imm_post_nmse"] + r["post_nmse"]))
        sc = float(np.mean(vals))
        log["trials"].append({"task": "task4", "lr": lr, "ne_gain": neg, "val_post_nmse": sc})
        if sc < best_e:
            best_e = sc
            best_hp["task4_lr"], best_hp["task4_ne_gain"] = lr, neg
    print(f"[V2-TUNE] Task4 done ({time.perf_counter()-t0:.1f}s), best_post_nmse={best_e:.4f}", flush=True)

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
    print("[V2-TUNE] Selected hparams:", json.dumps(best_hp, indent=2), flush=True)
    return best_hp


def run_v2_test(workers: int = 6) -> None:
    t0 = time.perf_counter()
    tune_file = RESULTS_DIR / "tuning_log.json"
    hp = json.loads(tune_file.read_text(encoding="utf-8"))["selected_hparams"] if tune_file.exists() else dict(DEFAULT_V2_HPARAMS)

    t1_ps: Dict[str, List[float]] = {}
    t2_ps: Dict[str, List[float]] = {}
    t3_ps: Dict[str, Dict[str, List[float]]] = {}
    t4_ps: Dict[str, Dict[str, List[float]]] = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        ordered = list(ex.map(_worker_v2_seed, [(s, hp) for s in TEST_SEEDS]))

    for _, r1, r2, r3, r4 in ordered:
        for k, v in r1.items():
            t1_ps.setdefault(k, []).append(v)
        for k, v in r2.items():
            t2_ps.setdefault(k, []).append(v)
        for k, d in r3.items():
            t3_ps.setdefault(k, {"pre_mae": [], "imm_post_mae": [], "post_mae": []})
            for m, v in d.items():
                t3_ps[k][m].append(v)
        for k, d in r4.items():
            t4_ps.setdefault(k, {"pre_nmse": [], "imm_post_nmse": [], "post_nmse": []})
            for m, v in d.items():
                t4_ps[k][m].append(v)

    payload: Dict[str, Any] = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "selected_hparams": hp,
        "task1_distractor_xor_acc_pct": {k: summarize(v) for k, v in sorted(t1_ps.items())},
        "task2_digits_10class_acc_pct": {k: summarize(v) for k, v in sorted(t2_ps.items())},
        "task3v2_damped_embodied_mae": {
            k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(t3_ps.items())
        },
        "task4_nonstationary_stream_nmse": {
            k: {m: summarize(vals) for m, vals in d.items()} for k, d in sorted(t4_ps.items())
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
    print(f"\n[V2-TEST] Wrote compliant 20-seed results to {out_path} in {payload['elapsed_sec']}s\n", flush=True)

    print("=== TASK 1: Distractor Noisy XOR (Test Acc %, higher better) ===")
    for k, s in payload["task1_distractor_xor_acc_pct"].items():
        print(f"  {k:44s}: {s['mean']:6.2f}% +/- {s['ci95']:5.2f}%  (SD {s['sd']:5.2f}) [min {s['min']:5.1f}, max {s['max']:5.1f}]")

    print("\n=== TASK 2: Real 8x8 Handwritten Digits 10-Class (Test Acc %, higher better) ===")
    for k, s in payload["task2_digits_10class_acc_pct"].items():
        print(f"  {k:44s}: {s['mean']:6.2f}% +/- {s['ci95']:5.2f}%  (SD {s['sd']:5.2f}) [min {s['min']:5.1f}, max {s['max']:5.1f}]")

    print("\n=== TASK 3v2: Damped Embodied Baby-Loop + Polarity Flip (MAE, lower better) ===")
    for k, d in payload["task3v2_damped_embodied_mae"].items():
        pre, imm, post = d["pre_mae"], d["imm_post_mae"], d["post_mae"]
        print(
            f"  {k:40s}: pre {pre['mean']:.3f} +/- {pre['ci95']:.3f} | "
            f"imm-flip {imm['mean']:.3f} +/- {imm['ci95']:.3f} | steady-flip {post['mean']:.3f} +/- {post['ci95']:.3f}"
        )

    print("\n=== TASK 4: Non-Stationary Stream + Gain Shock (NMSE, lower better) ===")
    for k, d in payload["task4_nonstationary_stream_nmse"].items():
        pre, imm, post = d["pre_nmse"], d["imm_post_nmse"], d["post_nmse"]
        print(
            f"  {k:40s}: pre {pre['mean']:.4f} +/- {pre['ci95']:.4f} | "
            f"imm-shock {imm['mean']:.4f} +/- {imm['ci95']:.4f} | steady-shock {post['mean']:.4f} +/- {post['ci95']:.4f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["tune", "test", "both"], default="both")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.mode in ("tune", "both"):
        run_v2_tuning()
    if args.mode in ("test", "both"):
        run_v2_test(workers=args.workers)


if __name__ == "__main__":
    main()
