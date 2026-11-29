"""Pre-registered 20-Seed Milestone M2 Benchmark (`dmcn_v2_m2_pong_rl`).

Evaluates coordinate-free `UnifiedDMCNv2ActorCritic` (zero hardcoded 2D spatial
masks, zero `.backward()`, zero coordinates, sparse `+1/-1` terminal reward only)
on BOTH standard and pixel-permuted raw `16x16` Pixel Pong RL, alongside full
ablations (`frozen_l1`, `ablate_weight_mirror`, `ablate_rewiring`, `ablate_elig`,
`shuffle_apical`), null controls (`untrained`, `blind`, `shuffled_reward`, `random`),
and PyTorch Backprop A2C baseline on identical serves and seeds.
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
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, REPO_ROOT / "rpn", REPO_ROOT / ".integrity"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import results_meta  # noqa: E402
from dmcn_v2 import DMCNv2Ablation, UnifiedDMCNv2ActorCritic, UnifiedDMCNv2Config  # noqa: E402

EXP_ID = "dmcn_v2_m2_pong_rl_v2"


def summarize(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    ci95 = float(1.96 * sd / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return {
        "mean": mean,
        "sd": sd,
        "ci95": ci95,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


class PongEnv:
    """Deterministic 2D Pong physics (sparse +1 hit / -1 miss reward, zero shaping)."""

    def __init__(self, paddle_speed: float = 0.08, paddle_x: float = 0.96) -> None:
        self.paddle_speed = paddle_speed
        self.paddle_x = paddle_x
        self.ball_x = 0.08
        self.ball_y = 0.5
        self.vx = 0.065
        self.vy = 0.0
        self.paddle_y = 0.5
        self.paddle_half_h = 0.12

    def reset_serve(self, rng: np.random.RandomState, ood: bool = False) -> None:
        self.paddle_half_h = 0.09 if ood else 0.12
        self.ball_x = 0.08
        self.ball_y = float(rng.uniform(0.15, 0.85))
        self.paddle_y = float(rng.uniform(0.20, 0.80))
        self.vx = float(rng.uniform(0.075, 0.095) if ood else rng.uniform(0.055, 0.075))
        self.vy = float(rng.uniform(-0.075, 0.075) if ood else rng.uniform(-0.06, 0.06))

    def obs_pixels(self, size: int = 16, perm: Optional[np.ndarray] = None) -> np.ndarray:
        grid = np.zeros((size, size), dtype=np.float32)
        bx = int(np.clip(round(self.ball_x * (size - 1)), 0, size - 1))
        by = int(np.clip(round(self.ball_y * (size - 1)), 0, size - 1))
        grid[max(0, by - 1) : min(size, by + 1), max(0, bx - 1) : min(size, bx + 1)] = 1.0
        py_lo = int(np.clip(round((self.paddle_y - self.paddle_half_h) * (size - 1)), 0, size - 1))
        py_hi = int(np.clip(round((self.paddle_y + self.paddle_half_h) * (size - 1)), 0, size - 1))
        grid[py_lo : py_hi + 1, size - 1] = 1.0
        flat = grid.ravel()
        return flat[perm] if perm is not None else flat

    def step(self, action: int) -> Tuple[float, bool]:
        move = float(action - 1) * self.paddle_speed
        self.paddle_y = float(np.clip(self.paddle_y + move, self.paddle_half_h, 1.0 - self.paddle_half_h))
        self.ball_x += self.vx
        self.ball_y += self.vy
        if self.ball_y < 0.0:
            self.ball_y = -self.ball_y
            self.vy = -self.vy
        elif self.ball_y > 1.0:
            self.ball_y = 2.0 - self.ball_y
            self.vy = -self.vy
        if self.ball_x >= self.paddle_x:
            hit = abs(self.ball_y - self.paddle_y) <= self.paddle_half_h
            return (1.0 if hit else -1.0), True
        return 0.0, False


class TorchA2CBaseline:
    """Matched PyTorch Backprop Actor-Critic baseline (512 -> 128 -> {3, 1}, Adam)."""

    def __init__(self, d_hid: int = 128, seed: int = 42, lr: float = 1.5e-3, gamma: float = 0.95) -> None:
        torch.manual_seed(seed)
        self.gamma = gamma
        self.trunk = nn.Sequential(nn.Linear(512, d_hid), nn.Tanh())
        self.actor = nn.Linear(d_hid, 3)
        self.critic = nn.Linear(d_hid, 1)
        self.opt = torch.optim.Adam(
            list(self.trunk.parameters()) + list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=lr,
        )

    def train_serve(self, env: PongEnv, perm: Optional[np.ndarray] = None) -> float:
        prev: Optional[np.ndarray] = None
        log_probs: List[torch.Tensor] = []
        values: List[torch.Tensor] = []
        entropies: List[torch.Tensor] = []
        done = False
        reward = 0.0
        steps = 0
        while not done and steps < 40:
            cur = env.obs_pixels(perm=perm)
            diff = np.zeros_like(cur) if prev is None else (cur - prev) * 1.5
            prev = cur
            x = torch.from_numpy(np.concatenate([cur, diff])).unsqueeze(0)
            h = self.trunk(x)
            logits = self.actor(h).squeeze(0)
            val = self.critic(h).squeeze()
            dist = torch.distributions.Categorical(logits=logits)
            act = dist.sample()
            log_probs.append(dist.log_prob(act))
            values.append(val)
            entropies.append(dist.entropy())
            reward, done = env.step(int(act.item()))
            steps += 1

        if log_probs:
            rets = []
            r_run = float(reward)
            for _ in range(len(log_probs)):
                rets.append(r_run)
                r_run *= self.gamma
            rets.reverse()
            rets_t = torch.tensor(rets, dtype=torch.float32)
            vals_t = torch.stack(values)
            lps_t = torch.stack(log_probs)
            ents_t = torch.stack(entropies)
            adv = rets_t - vals_t.detach()
            loss = -(lps_t * adv).mean() + 0.5 * ((rets_t - vals_t) ** 2).mean() - 0.01 * ents_t.mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
        return reward

    @torch.no_grad()
    def eval_serves(
        self,
        rng: np.random.RandomState,
        n_serves: int,
        ood: bool = False,
        perm: Optional[np.ndarray] = None,
    ) -> float:
        env = PongEnv()
        hits = 0
        for _ in range(n_serves):
            env.reset_serve(rng, ood=ood)
            prev: Optional[np.ndarray] = None
            done = False
            reward = 0.0
            steps = 0
            while not done and steps < 40:
                cur = env.obs_pixels(perm=perm)
                diff = np.zeros_like(cur) if prev is None else (cur - prev) * 1.5
                prev = cur
                x = torch.from_numpy(np.concatenate([cur, diff])).unsqueeze(0)
                act = int(torch.argmax(self.actor(self.trunk(x)), dim=1).item())
                reward, done = env.step(act)
                steps += 1
            if reward > 0.0:
                hits += 1
        return 100.0 * hits / float(n_serves)


def _eval_random(rng: np.random.RandomState, n_serves: int) -> float:
    env = PongEnv()
    hits = 0
    for _ in range(n_serves):
        env.reset_serve(rng, ood=False)
        done = False
        reward = 0.0
        steps = 0
        while not done and steps < 40:
            reward, done = env.step(int(rng.randint(0, 3)))
            steps += 1
        if reward > 0.0:
            hits += 1
    return 100.0 * hits / float(n_serves)


def _make_ac(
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
        connectivity_density=float(params["connectivity_density"]),
        sparse_threshold=64,
        rewire_interval=int(params["rewire_interval"]),
        rewire_fraction=float(params["rewire_fraction"]),
        owm_blocks=4,
        owm_ridge=1.0,
        mesu_floor=0.02,
        eta=float(params["eta"]),
        eta_fb=float(params["eta"]),
        eta_wm=0.08,
        eta_oja=0.0,
        lambda_kp=float(params["lambda_kp"]),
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
        critic_apical_weight=0.5,
        device="cpu",
        dtype=torch.float32,
    )
    ac.warmup_weight_mirrors(n_steps=40)
    return ac


def _train_ac(
    ac: UnifiedDMCNv2ActorCritic,
    rng: np.random.RandomState,
    n_serves: int,
    *,
    perm: Optional[np.ndarray] = None,
    freeze_l1: bool = False,
    shuffle_reward: bool = False,
) -> None:
    env = PongEnv()
    w_l1_saved = ac.encoder[0].W.clone() if freeze_l1 else None
    for _ in range(n_serves):
        env.reset_serve(rng, ood=False)
        ac.reset_episode()
        obs = torch.from_numpy(env.obs_pixels(perm=perm))
        done = False
        steps = 0
        while not done and steps < 40:
            act, v_curr = ac.select_action(obs, greedy=False)
            r_raw, done = env.step(act)
            if done:
                r_learn = float(rng.choice([-1.0, 1.0])) if shuffle_reward else r_raw
                ac.apply_td_update(v_curr, r_learn, 0.0, True)
            else:
                obs_n = torch.from_numpy(env.obs_pixels(perm=perm))
                v_next = ac.value_only(obs_n)
                ac.apply_td_update(v_curr, 0.0, v_next, False)
                obs = obs_n
            steps += 1
        if w_l1_saved is not None:
            ac.encoder[0].W.copy_(w_l1_saved)


def _eval_ac(
    ac: UnifiedDMCNv2ActorCritic,
    rng: np.random.RandomState,
    n_serves: int,
    *,
    ood: bool = False,
    blind: bool = False,
    perm: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    env = PongEnv()
    hits = 0
    dir_ok, dir_tot = 0, 0
    zero_obs = torch.zeros(256, dtype=torch.float32)
    for _ in range(n_serves):
        env.reset_serve(rng, ood=ood)
        ac.reset_episode()
        done = False
        reward = 0.0
        steps = 0
        while not done and steps < 40:
            obs = zero_obs if blind else torch.from_numpy(env.obs_pixels(perm=perm))
            act, _ = ac.select_action(obs, greedy=True)
            if abs(env.ball_y - env.paddle_y) > 0.05:
                dir_tot += 1
                if (env.ball_y > env.paddle_y and act == 2) or (env.ball_y < env.paddle_y and act == 0):
                    dir_ok += 1
            reward, done = env.step(act)
            steps += 1
        if reward > 0.0:
            hits += 1
    return 100.0 * hits / float(n_serves), 100.0 * dir_ok / float(max(1, dir_tot))


def run_single_seed(
    seed: int,
    params: Dict[str, Any],
    n_train: int = 2000,
    n_eval: int = 100,
    full_controls: bool = True,
) -> Dict[str, Any]:
    torch.set_num_threads(1)
    perm_rng = np.random.RandomState(seed + 5555)
    perm = perm_rng.permutation(256)

    # 1. Standard pixels
    ag_std = _make_ac(seed, params)
    _train_ac(ag_std, np.random.RandomState(seed + 2000), n_train)
    hit_std, dir_std = _eval_ac(ag_std, np.random.RandomState(seed + 7000), n_eval)
    hit_ood, _ = _eval_ac(ag_std, np.random.RandomState(seed + 8000), n_eval, ood=True)
    hit_blind, _ = _eval_ac(ag_std, np.random.RandomState(seed + 7000), n_eval, blind=True)

    # 2. Permuted pixels (coordinate-invariance proof)
    ag_perm = _make_ac(seed, params)
    _train_ac(ag_perm, np.random.RandomState(seed + 2000), n_train, perm=perm)
    hit_perm, _ = _eval_ac(ag_perm, np.random.RandomState(seed + 7000), n_eval, perm=perm)

    row: Dict[str, Any] = {
        "seed": seed,
        "dmcn_v2_std_hit_rate": hit_std,
        "dmcn_v2_std_dir_align": dir_std,
        "dmcn_v2_ood_hit_rate": hit_ood,
        "dmcn_v2_perm_hit_rate": hit_perm,
        "dmcn_v2_actor_align_cos": ag_std.actor.alignment_cosine(),
        "dmcn_v2_active_l1_synapses": float(ag_std.encoder[0].topology.active_synapse_count()),
        "null_blind_hit_rate": hit_blind,
    }

    if full_controls:
        ag_froz = _make_ac(seed, params)
        _train_ac(ag_froz, np.random.RandomState(seed + 2000), n_train, freeze_l1=True)
        hit_froz, _ = _eval_ac(ag_froz, np.random.RandomState(seed + 7000), n_eval)

        ag_nowm = _make_ac(seed, params, DMCNv2Ablation(ablate_weight_mirror=True))
        _train_ac(ag_nowm, np.random.RandomState(seed + 2000), n_train)
        hit_nowm, _ = _eval_ac(ag_nowm, np.random.RandomState(seed + 7000), n_eval)

        ag_norw = _make_ac(seed, params, DMCNv2Ablation(ablate_rewiring=True))
        _train_ac(ag_norw, np.random.RandomState(seed + 2000), n_train)
        hit_norw, _ = _eval_ac(ag_norw, np.random.RandomState(seed + 7000), n_eval)

        ag_noel = _make_ac(seed, params, DMCNv2Ablation(ablate_eligibility=True))
        _train_ac(ag_noel, np.random.RandomState(seed + 2000), n_train)
        hit_noel, _ = _eval_ac(ag_noel, np.random.RandomState(seed + 7000), n_eval)

        ag_shuf_ap = _make_ac(seed, params, DMCNv2Ablation(shuffle_apical=True))
        _train_ac(ag_shuf_ap, np.random.RandomState(seed + 2000), n_train)
        hit_shuf_ap, _ = _eval_ac(ag_shuf_ap, np.random.RandomState(seed + 7000), n_eval)

        ag_shuf_r = _make_ac(seed, params)
        _train_ac(ag_shuf_r, np.random.RandomState(seed + 2000), n_train, shuffle_reward=True)
        hit_shuf_r, _ = _eval_ac(ag_shuf_r, np.random.RandomState(seed + 7000), n_eval)

        ag_untr = _make_ac(seed, params)
        hit_untr, _ = _eval_ac(ag_untr, np.random.RandomState(seed + 7000), n_eval)

        # Matched Backprop A2C baseline (standard & permuted)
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
                "ablate_rewiring_hit_rate": hit_norw,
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


def _worker(args_tuple: Tuple[int, Dict[str, Any], int, int, bool]) -> Dict[str, Any]:
    seed, params, n_train, n_eval, full_controls = args_tuple
    return run_single_seed(seed, params, n_train=n_train, n_eval=n_eval, full_controls=full_controls)


VAL_CANDIDATES: List[Dict[str, Any]] = [
    {
        "name": "m2v2_c1_sparse20_eta002",
        "d_hid": 128,
        "n_branches": 2,
        "gamma_mul": 0.5,
        "dcaap_mix": 0.25,
        "lateral_strength": 0.10,
        "connectivity_density": 0.20,
        "rewire_interval": 250,
        "rewire_fraction": 0.05,
        "eta": 0.002,
        "lambda_kp": 0.001,
        "beta_rms": 0.99,
        "lambda_elig": 0.995,
        "weight_init_scale": 0.8,
        "beta_entropy": 0.01,
    },
    {
        "name": "m2v2_c2_sparse25_eta0015",
        "d_hid": 128,
        "n_branches": 2,
        "gamma_mul": 0.5,
        "dcaap_mix": 0.25,
        "lateral_strength": 0.10,
        "connectivity_density": 0.25,
        "rewire_interval": 300,
        "rewire_fraction": 0.05,
        "eta": 0.0015,
        "lambda_kp": 0.001,
        "beta_rms": 0.99,
        "lambda_elig": 0.995,
        "weight_init_scale": 0.8,
        "beta_entropy": 0.01,
    },
    {
        "name": "m2v2_c3_sparse15_eta003",
        "d_hid": 128,
        "n_branches": 2,
        "gamma_mul": 0.3,
        "dcaap_mix": 0.15,
        "lateral_strength": 0.05,
        "connectivity_density": 0.15,
        "rewire_interval": 250,
        "rewire_fraction": 0.05,
        "eta": 0.003,
        "lambda_kp": 0.001,
        "beta_rms": 0.99,
        "lambda_elig": 0.995,
        "weight_init_scale": 0.8,
        "beta_entropy": 0.01,
    },
    {
        "name": "m2v2_c4_dense_eta002",
        "d_hid": 128,
        "n_branches": 2,
        "gamma_mul": 0.3,
        "dcaap_mix": 0.15,
        "lateral_strength": 0.05,
        "connectivity_density": 1.0,
        "rewire_interval": 500,
        "rewire_fraction": 0.05,
        "eta": 0.002,
        "lambda_kp": 0.001,
        "beta_rms": 0.99,
        "lambda_elig": 0.995,
        "weight_init_scale": 0.8,
        "beta_entropy": 0.01,
    },
    {
        "name": "m2v2_c5_sparse10_eta0035",
        "d_hid": 128,
        "n_branches": 2,
        "gamma_mul": 0.3,
        "dcaap_mix": 0.15,
        "lateral_strength": 0.05,
        "connectivity_density": 0.10,
        "rewire_interval": 250,
        "rewire_fraction": 0.08,
        "eta": 0.0035,
        "lambda_kp": 0.001,
        "beta_rms": 0.99,
        "lambda_elig": 0.995,
        "weight_init_scale": 0.8,
        "beta_entropy": 0.01,
    },
    {
        "name": "m2v2_c6_sparse20_eta0015_b128",
        "d_hid": 128,
        "n_branches": 2,
        "gamma_mul": 0.0,
        "dcaap_mix": 0.0,
        "lateral_strength": 0.0,
        "connectivity_density": 0.20,
        "rewire_interval": 300,
        "rewire_fraction": 0.05,
        "eta": 0.002,
        "lambda_kp": 0.001,
        "beta_rms": 0.99,
        "lambda_elig": 0.995,
        "weight_init_scale": 0.8,
        "beta_entropy": 0.01,
    },
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["val", "test"], default="val")
    ap.add_argument("--candidate", type=str, default="")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    out_dir = REPO_ROOT / "results" / EXP_ID
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "val":
        t0 = time.perf_counter()
        val_seeds = [997, 998, 999]
        all_tasks = [(s, cand, 2000, 100, False) for cand in VAL_CANDIDATES for s in val_seeds]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            all_rows = list(ex.map(_worker, all_tasks))

        entries: List[Dict[str, Any]] = []
        n_vs = len(val_seeds)
        for idx, cand in enumerate(VAL_CANDIDATES):
            rows = all_rows[idx * n_vs : (idx + 1) * n_vs]
            mean_std = float(np.mean([r["dmcn_v2_std_hit_rate"] for r in rows]))
            mean_perm = float(np.mean([r["dmcn_v2_perm_hit_rate"] for r in rows]))
            entries.append(
                {
                    "run_index": idx + 1,
                    "candidate": cand["name"],
                    "params": cand,
                    "mean_std_hit_rate": mean_std,
                    "mean_perm_hit_rate": mean_perm,
                    "per_val_seed": rows,
                }
            )
        best = max(entries, key=lambda e: 0.5 * (e["mean_std_hit_rate"] + e["mean_perm_hit_rate"]))
        log_path = out_dir / "tuning_log.json"
        meta_val = results_meta.build_meta(
            exp_id=f"{EXP_ID}_val",
            seeds=list(range(980, 1000)),
            config={"purpose": "validation_seeds_997_999", "n_candidates": len(entries)},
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
        print(json.dumps({"selected": best["candidate"], "entries": entries}, indent=2))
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
        per_seed = list(ex.map(_worker, tasks))
    elapsed = time.perf_counter() - t0

    metric_keys = [k for k in per_seed[0].keys() if k != "seed"]
    summary = {k: summarize([float(r[k]) for r in per_seed]) for k in metric_keys}

    falsifiers = {
        "F1_std_hit_ge_65": bool(summary["dmcn_v2_std_hit_rate"]["mean"] >= 65.0),
        "F2_perm_hit_ge_63": bool(summary["dmcn_v2_perm_hit_rate"]["mean"] >= 63.0),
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
        "sample_cfg": asdict(_make_ac(2000, chosen).cfg),
        "elapsed_test_sec": float(elapsed),
        "summary": summary,
        "falsifiers": falsifiers,
        "all_passed": bool(all(falsifiers.values())),
        "per_seed": per_seed,
    }
    meta = results_meta.build_meta(
        exp_id=EXP_ID,
        seeds=test_seeds,
        tuning_seeds=[997, 998, 999],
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
