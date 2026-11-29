"""Pre-registered 20-Seed Milestone M2 v3 Benchmark (`dmcn_v2_m2_pong_rl_v3`).

Tests whether clean linear Actor/Critic readouts (no redundant second-stage
sensory RMS/transient on hidden `h`), near-zero Critic/Actor initialization,
and optional terminal-only TD modulation close the `-7.6 pp` gap and `12.72%`
cross-seed SD gap to Flat Backprop A2C (`72.30%`, `SD = 6.97%`) on standard and
permuted raw `16x16` Pixel Pong RL with ZERO hardcoded 2D masks and ZERO `.backward()`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, REPO_ROOT / "rpn", REPO_ROOT / ".integrity"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import results_meta  # noqa: E402
from dmcn_v2 import DMCNv2Ablation, UnifiedDMCNv2ActorCritic, UnifiedDMCNv2Config  # noqa: E402
from benchmarks.dmcn_v2_m2_pong_rl_benchmark import (  # noqa: E402
    PongEnv,
    TorchA2CBaseline,
    _eval_ac,
    _eval_random,
    _train_ac,
    summarize,
)

EXP_ID = "dmcn_v2_m2_pong_rl_v3"


def _make_ac_v3(
    seed: int,
    params: Dict[str, Any],
    ablation: Optional[DMCNv2Ablation] = None,
) -> UnifiedDMCNv2ActorCritic:
    cfg = UnifiedDMCNv2Config(
        n_branches=int(params["n_branches"]),
        n_spine_scales=0,
        gamma_mul=float(params["gamma_mul"]),
        dcaap_mix=float(params["dcaap_mix"]),
        lateral_strength=float(params["lateral_strength"]),
        connectivity_density=1.0,
        owm_blocks=4,
        owm_ridge=1.0,
        mesu_floor=0.02,
        eta=float(params["eta"]),
        eta_fb=float(params["eta"]),
        eta_wm=0.08,
        eta_oja=0.0,
        lambda_kp=float(params["lambda_kp"]),
        beta_mom=0.90,
        beta_rms=float(params["beta_rms"]),
        gamma_elig=0.95,
        lambda_elig=float(params["lambda_elig"]),
        weight_init_scale=float(params["weight_init_scale"]),
        seed=seed,
        ablation=ablation or DMCNv2Ablation(),
    )
    ac = UnifiedDMCNv2ActorCritic(
        d_obs=256,
        hidden_dims=[int(params["d_hid"])],
        n_actions=3,
        cfg=cfg,
        beta_entropy=float(params["beta_entropy"]),
        critic_apical_weight=float(params["critic_apical_weight"]),
        critic_eta_mult=float(params["critic_eta_mult"]),
        clean_readout_heads=bool(params["clean_readout_heads"]),
        terminal_only_td=bool(params["terminal_only_td"]),
        device="cpu",
        dtype=torch.float32,
    )
    ac.warmup_weight_mirrors(n_steps=40)
    return ac


def run_single_seed_v3(
    seed: int,
    params: Dict[str, Any],
    n_train: int = 2000,
    n_eval: int = 100,
    full_controls: bool = True,
) -> Dict[str, Any]:
    torch.set_num_threads(1)
    perm = np.random.RandomState(seed + 5555).permutation(256)

    ag_std = _make_ac_v3(seed, params)
    _train_ac(ag_std, np.random.RandomState(seed + 2000), n_train)
    hit_std, dir_std = _eval_ac(ag_std, np.random.RandomState(seed + 7000), n_eval)
    hit_ood, _ = _eval_ac(ag_std, np.random.RandomState(seed + 8000), n_eval, ood=True)
    hit_blind, _ = _eval_ac(ag_std, np.random.RandomState(seed + 7000), n_eval, blind=True)

    ag_perm = _make_ac_v3(seed, params)
    _train_ac(ag_perm, np.random.RandomState(seed + 2000), n_train, perm=perm)
    hit_perm, _ = _eval_ac(ag_perm, np.random.RandomState(seed + 7000), n_eval, perm=perm)

    row: Dict[str, Any] = {
        "seed": seed,
        "dmcn_v2_std_hit_rate": hit_std,
        "dmcn_v2_std_dir_align": dir_std,
        "dmcn_v2_ood_hit_rate": hit_ood,
        "dmcn_v2_perm_hit_rate": hit_perm,
        "dmcn_v2_actor_align_cos": ag_std.actor.alignment_cosine(),
        "null_blind_hit_rate": hit_blind,
    }

    if full_controls:
        ag_froz = _make_ac_v3(seed, params)
        _train_ac(ag_froz, np.random.RandomState(seed + 2000), n_train, freeze_l1=True)
        hit_froz, _ = _eval_ac(ag_froz, np.random.RandomState(seed + 7000), n_eval)

        ag_nowm = _make_ac_v3(seed, params, DMCNv2Ablation(ablate_weight_mirror=True))
        _train_ac(ag_nowm, np.random.RandomState(seed + 2000), n_train)
        hit_nowm, _ = _eval_ac(ag_nowm, np.random.RandomState(seed + 7000), n_eval)

        ag_noel = _make_ac_v3(seed, params, DMCNv2Ablation(ablate_eligibility=True))
        _train_ac(ag_noel, np.random.RandomState(seed + 2000), n_train)
        hit_noel, _ = _eval_ac(ag_noel, np.random.RandomState(seed + 7000), n_eval)

        ag_shuf_ap = _make_ac_v3(seed, params, DMCNv2Ablation(shuffle_apical=True))
        _train_ac(ag_shuf_ap, np.random.RandomState(seed + 2000), n_train)
        hit_shuf_ap, _ = _eval_ac(ag_shuf_ap, np.random.RandomState(seed + 7000), n_eval)

        ag_shuf_r = _make_ac_v3(seed, params)
        _train_ac(ag_shuf_r, np.random.RandomState(seed + 2000), n_train, shuffle_reward=True)
        hit_shuf_r, _ = _eval_ac(ag_shuf_r, np.random.RandomState(seed + 7000), n_eval)

        ag_untr = _make_ac_v3(seed, params)
        hit_untr, _ = _eval_ac(ag_untr, np.random.RandomState(seed + 7000), n_eval)

        bp_std = TorchA2CBaseline(d_hid=128, seed=seed + 77, lr=1.5e-3)
        env_bp = PongEnv()
        rng_bp = np.random.RandomState(seed + 2000)
        for _ in range(n_train):
            env_bp.reset_serve(rng_bp, ood=False)
            bp_std.train_serve(env_bp)
        hit_bp_std = bp_std.eval_serves(np.random.RandomState(seed + 7000), n_eval, ood=False)
        hit_bp_ood = bp_std.eval_serves(np.random.RandomState(seed + 8000), n_eval, ood=True)

        bp_perm = TorchA2CBaseline(d_hid=128, seed=seed + 77, lr=1.5e-3)
        rng_bp2 = np.random.RandomState(seed + 2000)
        for _ in range(n_train):
            env_bp.reset_serve(rng_bp2, ood=False)
            bp_perm.train_serve(env_bp, perm=perm)
        hit_bp_perm = bp_perm.eval_serves(np.random.RandomState(seed + 7000), n_eval, ood=False, perm=perm)

        row.update(
            {
                "dmcn_v2_frozen_l1_hit_rate": hit_froz,
                "ablate_weight_mirror_hit_rate": hit_nowm,
                "ablate_eligibility_hit_rate": hit_noel,
                "null_shuffle_apical_hit_rate": hit_shuf_ap,
                "null_shuffled_reward_hit_rate": hit_shuf_r,
                "null_untrained_hit_rate": hit_untr,
                "null_random_hit_rate": _eval_random(np.random.RandomState(seed + 7000), n_eval),
                "baseline_bp_a2c_std_hit_rate": hit_bp_std,
                "baseline_bp_a2c_ood_hit_rate": hit_bp_ood,
                "baseline_bp_a2c_perm_hit_rate": hit_bp_perm,
            }
        )
    return row


def _worker_v3(args_tuple: Tuple[int, Dict[str, Any], int, int, bool]) -> Dict[str, Any]:
    seed, params, n_train, n_eval, full_controls = args_tuple
    return run_single_seed_v3(seed, params, n_train=n_train, n_eval=n_eval, full_controls=full_controls)


# 6 pre-registered validation candidates isolating readout cleanliness, Critic speed, & terminal TD
VAL_CANDIDATES: List[Dict[str, Any]] = [
    {
        "name": "v3_c1_clean_heads_td",
        "d_hid": 128,
        "n_branches": 2,
        "gamma_mul": 0.3,
        "dcaap_mix": 0.15,
        "lateral_strength": 0.05,
        "eta": 0.002,
        "critic_eta_mult": 1.0,
        "critic_apical_weight": 0.5,
        "lambda_kp": 0.001,
        "beta_rms": 0.99,
        "lambda_elig": 0.995,
        "weight_init_scale": 0.8,
        "beta_entropy": 0.01,
        "clean_readout_heads": True,
        "terminal_only_td": False,
    },
    {
        "name": "v3_c2_clean_fast_critic",
        "d_hid": 128,
        "n_branches": 2,
        "gamma_mul": 0.3,
        "dcaap_mix": 0.15,
        "lateral_strength": 0.05,
        "eta": 0.002,
        "critic_eta_mult": 1.75,
        "critic_apical_weight": 0.5,
        "lambda_kp": 0.001,
        "beta_rms": 0.99,
        "lambda_elig": 0.995,
        "weight_init_scale": 0.8,
        "beta_entropy": 0.01,
        "clean_readout_heads": True,
        "terminal_only_td": False,
    },
    {
        "name": "v3_c3_clean_terminal_td",
        "d_hid": 128,
        "n_branches": 2,
        "gamma_mul": 0.3,
        "dcaap_mix": 0.15,
        "lateral_strength": 0.05,
        "eta": 0.002,
        "critic_eta_mult": 1.5,
        "critic_apical_weight": 0.5,
        "lambda_kp": 0.001,
        "beta_rms": 0.99,
        "lambda_elig": 0.995,
        "weight_init_scale": 0.8,
        "beta_entropy": 0.01,
        "clean_readout_heads": True,
        "terminal_only_td": True,
    },
    {
        "name": "v3_c4_clean_eta0015_fast_v",
        "d_hid": 128,
        "n_branches": 2,
        "gamma_mul": 0.3,
        "dcaap_mix": 0.15,
        "lateral_strength": 0.05,
        "eta": 0.0015,
        "critic_eta_mult": 2.0,
        "critic_apical_weight": 0.5,
        "lambda_kp": 0.001,
        "beta_rms": 0.99,
        "lambda_elig": 0.995,
        "weight_init_scale": 0.8,
        "beta_entropy": 0.015,
        "clean_readout_heads": True,
        "terminal_only_td": False,
    },
    {
        "name": "v3_c5_clean_eta0025_ent015",
        "d_hid": 128,
        "n_branches": 2,
        "gamma_mul": 0.3,
        "dcaap_mix": 0.15,
        "lateral_strength": 0.05,
        "eta": 0.0025,
        "critic_eta_mult": 1.5,
        "critic_apical_weight": 0.5,
        "lambda_kp": 0.001,
        "beta_rms": 0.99,
        "lambda_elig": 0.995,
        "weight_init_scale": 0.7,
        "beta_entropy": 0.015,
        "clean_readout_heads": True,
        "terminal_only_td": False,
    },
    {
        "name": "v3_c6_clean_terminal_eta003",
        "d_hid": 128,
        "n_branches": 2,
        "gamma_mul": 0.3,
        "dcaap_mix": 0.15,
        "lateral_strength": 0.05,
        "eta": 0.003,
        "critic_eta_mult": 1.5,
        "critic_apical_weight": 0.5,
        "lambda_kp": 0.001,
        "beta_rms": 0.99,
        "lambda_elig": 0.995,
        "weight_init_scale": 0.8,
        "beta_entropy": 0.015,
        "clean_readout_heads": True,
        "terminal_only_td": True,
    },
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["val", "test"], default="val")
    ap.add_argument("--candidate", type=str, default="")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    out_dir = REPO_ROOT / "results" / EXP_ID
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "val":
        t0 = time.perf_counter()
        val_seeds = [995, 996, 997, 998, 999]
        all_tasks = [(s, cand, 2000, 100, False) for cand in VAL_CANDIDATES for s in val_seeds]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            all_rows = list(ex.map(_worker_v3, all_tasks))

        entries: List[Dict[str, Any]] = []
        n_vs = len(val_seeds)
        for idx, cand in enumerate(VAL_CANDIDATES):
            rows = all_rows[idx * n_vs : (idx + 1) * n_vs]
            std_vals = [float(r["dmcn_v2_std_hit_rate"]) for r in rows]
            perm_vals = [float(r["dmcn_v2_perm_hit_rate"]) for r in rows]
            mean_std = float(np.mean(std_vals))
            sd_std = float(np.std(std_vals, ddof=1))
            mean_perm = float(np.mean(perm_vals))
            # Joint selection objective: mean performance across std+perm penalized lightly for high SD
            score = 0.5 * (mean_std + mean_perm) - 0.25 * sd_std
            entries.append(
                {
                    "run_index": idx + 1,
                    "candidate": cand["name"],
                    "params": cand,
                    "mean_std_hit_rate": mean_std,
                    "sd_std_hit_rate": sd_std,
                    "mean_perm_hit_rate": mean_perm,
                    "val_score": score,
                    "per_val_seed": rows,
                }
            )
        best = max(entries, key=lambda e: e["val_score"])
        log_path = out_dir / "tuning_log.json"
        meta_val = results_meta.build_meta(
            exp_id=f"{EXP_ID}_val",
            seeds=list(range(980, 1000)),
            config={"purpose": "validation_seeds_995_999", "n_candidates": len(entries)},
            repo_root=REPO_ROOT,
        )
        results_meta.write_results(
            log_path,
            {
                "selected_candidate": best["candidate"],
                "total_elapsed_sec": time.perf_counter() - t0,
                "tuning_entries": entries,
            },
            meta_val,
        )
        print(
            json.dumps(
                {
                    "selected": best["candidate"],
                    "elapsed_sec": time.perf_counter() - t0,
                    "summary": [
                        {
                            "candidate": e["candidate"],
                            "mean_std": round(e["mean_std_hit_rate"], 2),
                            "sd_std": round(e["sd_std_hit_rate"], 2),
                            "mean_perm": round(e["mean_perm_hit_rate"], 2),
                            "score": round(e["val_score"], 2),
                        }
                        for e in entries
                    ],
                },
                indent=2,
            )
        )
        return

    cand_map = {c["name"]: c for c in VAL_CANDIDATES}
    if args.candidate:
        chosen = cand_map[args.candidate]
    else:
        log_path = out_dir / "tuning_log.json"
        if not log_path.exists():
            raise RuntimeError("Run --mode val before --mode test so tuning_log.json exists.")
        sel_name = json.loads(log_path.read_text(encoding="utf-8"))["selected_candidate"]
        chosen = cand_map[sel_name]

    test_seeds = list(range(2000, 2020))
    t0 = time.perf_counter()
    tasks = [(s, chosen, 2000, 100, True) for s in test_seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        per_seed = list(ex.map(_worker_v3, tasks))
    elapsed = time.perf_counter() - t0

    metric_keys = [k for k in per_seed[0].keys() if k != "seed"]
    summary = {k: summarize([float(r[k]) for r in per_seed]) for k in metric_keys}

    falsifiers = {
        "F1_std_hit_ge_68": bool(summary["dmcn_v2_std_hit_rate"]["mean"] >= 68.0),
        "F2_perm_hit_ge_66": bool(summary["dmcn_v2_perm_hit_rate"]["mean"] >= 66.0),
        "F3_beats_frozen_l1_by_20pp": bool(
            summary["dmcn_v2_std_hit_rate"]["mean"] >= summary["dmcn_v2_frozen_l1_hit_rate"]["mean"] + 20.0
        ),
        "F4_std_sd_le_9_5": bool(summary["dmcn_v2_std_hit_rate"]["sd"] <= 9.5),
        "F5_nulls_le_38": bool(
            max(
                summary["null_untrained_hit_rate"]["mean"],
                summary["null_blind_hit_rate"]["mean"],
                summary["null_shuffled_reward_hit_rate"]["mean"],
                summary["null_random_hit_rate"]["mean"],
                summary["null_shuffle_apical_hit_rate"]["mean"],
            )
            <= 38.0
        ),
    }

    payload = {
        "headline_metric": "dmcn_v2_std_hit_rate",
        "direction": "higher_is_better",
        "n_seeds": len(test_seeds),
        "selected_candidate": chosen["name"],
        "selected_params": chosen,
        "sample_cfg": asdict(_make_ac_v3(2000, chosen).cfg),
        "elapsed_test_sec": float(elapsed),
        "summary": summary,
        "falsifiers": falsifiers,
        "all_passed": bool(all(falsifiers.values())),
        "per_seed": per_seed,
    }
    meta = results_meta.build_meta(
        exp_id=EXP_ID,
        seeds=test_seeds,
        tuning_seeds=[995, 996, 997, 998, 999],
        config={"candidate": chosen["name"], "params": chosen, "env": "16x16_Pixel_Pong_Std_and_Permuted"},
        repo_root=REPO_ROOT,
    )
    results_meta.write_results(out_dir / "results.json", payload, meta)
    print(
        json.dumps(
            {
                "selected_candidate": chosen["name"],
                "elapsed_test_sec": elapsed,
                "falsifiers": falsifiers,
                "all_passed": payload["all_passed"],
                "summary": summary,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
