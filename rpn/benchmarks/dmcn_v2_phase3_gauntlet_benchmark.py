"""Pre-registered 20-Seed Phase 3 Single-Config Multi-Domain Gauntlet (`dmcn_v2_phase3_gauntlet`).

Freezes ONE SINGLE `UnifiedDMCNv2Config` instance (literally identical constructor
hyperparameters across all 6 domains — changing ONLY network widths `dims` and `seed`,
zero task switches, zero per-domain subclasses, zero 2D spatial masks, zero `.backward()`,
zero weight transport) and tests it across:
  - D1: Streaming Delayed-Cue (7 strips + 4 noise delay frames) + 50x Gain-Shock Split-MNIST
  - D2: 10-Task RGB Split-CIFAR-100 (frozen MobileNetV2 1280-D, 1 pass, 0 replay, 0 task IDs)
  - D3: Conflicting Continuous Regimes (D3a Chaotic Lorenz, D3b 100x Gain-Shock, D3c 4-Step Delay)
  - D4: Zero-Shot Rule x Distributed-Operand Compositional Generalization (permuted 8D inputs)
  - D5: Coordinate-Free Raw 16x16 Pixel Pong RL (standard & pixel-permuted screens)
  - D6: Depth-3 (L=3) 24D Noisy XOR Feature Discovery (2 signal dims in 22 noise dims)

Includes matched baselines and mandatory null controls in the same script on 20 held-out seeds.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, REPO_ROOT / "rpn", REPO_ROOT / ".integrity"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import results_meta  # noqa: E402
from dmcn_v2 import (  # noqa: E402
    DMCNv2Ablation,
    UnifiedDMCNv2ActorCritic,
    UnifiedDMCNv2Config,
    UnifiedDMCNv2Network,
)
from benchmarks.dmcn_v2_m2_pong_rl_benchmark import (  # noqa: E402
    PongEnv,
    TorchA2CBaseline,
    _eval_ac,
    _eval_random,
    _train_ac,
    summarize,
)

EXP_ID = "dmcn_v2_phase3_gauntlet"
_MNIST_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_C100_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def make_single_config(
    seed: int,
    params: Dict[str, Any],
    ablation: Optional[DMCNv2Ablation] = None,
) -> UnifiedDMCNv2Config:
    """Single frozen `UnifiedDMCNv2Config` shared identically across ALL 6 domains."""
    return UnifiedDMCNv2Config(
        n_branches=int(params["n_branches"]),
        n_spine_scales=int(params["n_spine_scales"]),
        tau_min=float(params["tau_min"]),
        tau_max=float(params["tau_max"]),
        alpha_rms=0.02,
        eps_rms=1e-6,
        tau_transient=2.0,
        gamma_mul=float(params["gamma_mul"]),
        dcaap_mix=float(params["dcaap_mix"]),
        lateral_strength=float(params["lateral_strength"]),
        connectivity_density=1.0,
        owm_blocks=int(params["owm_blocks"]),
        owm_ridge=float(params["owm_ridge"]),
        mesu_floor=float(params["mesu_floor"]),
        use_gram_cholesky_readout=True,
        eta=float(params["eta"]),
        eta_fb=float(params["eta"]),
        eta_wm=0.08,
        eta_oja=float(params["eta_oja"]),
        eta_scale_gate=float(params["eta_scale_gate"]),
        lambda_kp=float(params["lambda_kp"]),
        beta_mom=0.90,
        beta_rms=0.99,
        prospective_beta=0.5,
        gamma_elig=0.95,
        lambda_elig=0.995,
        weight_init_scale=float(params["weight_init_scale"]),
        seed=seed,
        ablation=ablation or DMCNv2Ablation(),
    )


def _seed_all(seed: int, device: torch.device) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _get_mnist_2d(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = str(device)
    if key not in _MNIST_CACHE:
        root = Path.home() / ".cache" / "torchvision_mnist"
        tr = datasets.MNIST(root=str(root), train=True, download=True)
        te = datasets.MNIST(root=str(root), train=False, download=True)
        _MNIST_CACHE[key] = (
            (tr.data.float() / 255.0).to(device),
            tr.targets.long().to(device),
            (te.data.float() / 255.0).to(device),
            te.targets.long().to(device),
        )
    return _MNIST_CACHE[key]


@torch.no_grad()
def _get_c100_features(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = str(device)
    if key not in _C100_CACHE:
        cache_file = Path.home() / ".cache" / "cifar100_mobilenetv2_1280.pt"
        if not cache_file.exists():
            raise FileNotFoundError(
                f"Expected cached MobileNetV2 CIFAR-100 features at {cache_file}. "
                "Run archive/dmcn_v1/benchmarks/dmcn_reviewer_controls_benchmark.py once to cache."
            )
        blob = torch.load(cache_file, map_location="cpu", weights_only=True)
        x_tr = F.normalize(blob["x_tr"].float(), dim=1) * float(np.sqrt(1280.0))
        x_te = F.normalize(blob["x_te"].float(), dim=1) * float(np.sqrt(1280.0))
        _C100_CACHE[key] = (
            x_tr.to(device),
            blob["y_tr"].long().to(device),
            x_te.to(device),
            blob["y_te"].long().to(device),
        )
    return _C100_CACHE[key]


@torch.no_grad()
def _make_mnist_stream(
    imgs_28: torch.Tensor,
    gains: torch.Tensor,
    gen: torch.Generator,
    n_delay: int = 4,
) -> torch.Tensor:
    bsz = imgs_28.shape[0]
    strips = imgs_28.reshape(bsz, 7, 112)
    g = gains.reshape(bsz, 1, 1)
    sig_noise = torch.randn(strips.shape, device=imgs_28.device, generator=gen, dtype=torch.float32) * 0.02
    sig_frames = g * (strips + sig_noise)
    delay_frames = g * (
        torch.randn((bsz, n_delay, 112), device=imgs_28.device, generator=gen, dtype=torch.float32) * 0.05
    )
    return torch.cat([sig_frames, delay_frames], dim=1)


@torch.no_grad()
def _causal_rms_seq(seq: torch.Tensor) -> torch.Tensor:
    bsz, t_steps, _ = seq.shape
    out = torch.empty_like(seq)
    e_rms = torch.zeros((bsz, 1), device=seq.device, dtype=seq.dtype)
    for t in range(t_steps):
        xt = seq[:, t, :]
        q = (xt * xt).mean(dim=1, keepdim=True)
        e_rms = q if t == 0 else torch.maximum(0.98 * e_rms, q)
        out[:, t, :] = torch.clamp(xt / torch.sqrt(e_rms + 1e-6), -8.0, 8.0)
    return out


# ---------------- D1: Streaming Delayed-Cue + 50x Shock Split-MNIST (GPU) ----------------


@torch.no_grad()
def run_domain_d1_temporal_mnist(seed: int, device: torch.device, params: Dict[str, Any]) -> Dict[str, float]:
    _seed_all(seed + 100, device)
    x_tr, y_tr, x_te, y_te = _get_mnist_2d(device)
    gen = torch.Generator(device=device).manual_seed(seed + 101)
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]

    # Pre-generate test streams with random 50x gain shocks in [0.2, 10.0]
    te_gains = torch.exp(
        torch.empty(x_te.shape[0], device=device).uniform_(float(np.log(0.2)), float(np.log(10.0)), generator=gen)
    )
    te_seq = _make_mnist_stream(x_te, te_gains, gen, n_delay=4)

    def _run_net(shuffle_labels: bool = False, untrained: bool = False) -> Tuple[float, float]:
        cfg = make_single_config(seed + 102, params)
        net = UnifiedDMCNv2Network([112, 1024, 10], cfg, device=device, dtype=torch.float32)
        if not untrained:
            net.warmup_weight_mirrors(n_steps=20)
            g_loc = torch.Generator(device=device).manual_seed(seed + 103)
            y_src = y_tr[torch.randperm(y_tr.shape[0], generator=g_loc, device=device)] if shuffle_labels else y_tr
            for c0, c1 in pairs:
                m = (y_tr == c0) | (y_tr == c1)
                xp, yp = x_tr[m], y_src[m]
                perm = torch.randperm(xp.shape[0], generator=g_loc, device=device)
                for s in range(0, xp.shape[0], 256):
                    idx = perm[s : s + 256]
                    xb_img = xp[idx]
                    yb = F.one_hot(yp[idx], 10).float()
                    gains = torch.exp(
                        torch.empty(xb_img.shape[0], device=device).uniform_(
                            float(np.log(0.2)), float(np.log(10.0)), generator=g_loc
                        )
                    )
                    seq_b = _make_mnist_stream(xb_img, gains, g_loc, n_delay=4)
                    # Single-pass streaming through unified Layer 1 -> Gram-Cholesky readout Layer 2
                    h = net.layers[0](seq_b, dt=1.0, stateless_eval=True)
                    net.layers[1](h, stateless_eval=False)
                    net.layers[1].accumulate_gram(yb)
            net.solve_readout_gram()

        preds = []
        preds_b = []
        zeros_seq = torch.zeros((256, 11, 112), device=device, dtype=torch.float32)
        for s in range(0, te_seq.shape[0], 256):
            sb = te_seq[s : s + 256]
            preds.append(net(sb, dt=1.0, stateless_eval=True).argmax(dim=1))
            if not untrained and not shuffle_labels:
                preds_b.append(net(zeros_seq[: sb.shape[0]], dt=1.0, stateless_eval=True).argmax(dim=1))
        acc = 100.0 * float((torch.cat(preds) == y_te).float().mean().item())
        blind = 100.0 * float((torch.cat(preds_b) == y_te).float().mean().item()) if preds_b else 0.0
        return acc, blind

    acc_dmcn, blind_dmcn = _run_net(shuffle_labels=False, untrained=False)
    acc_untr, _ = _run_net(untrained=True)
    acc_shuf, _ = _run_net(shuffle_labels=True)

    # Fair baseline: Pooled ACIL + CausalRMS (same 1024-unit random tanh basis + ridge, mean frame pool)
    g_b = torch.Generator(device=device).manual_seed(seed + 104)
    w_pool = torch.randn((112, 1024), generator=g_b, device=device) * (2.0 / float(np.sqrt(112.0)))
    b_pool = torch.randn((1, 1024), generator=g_b, device=device) * 0.35
    gram_p = torch.eye(1025, device=device) * float(params["owm_ridge"])
    cross_p = torch.zeros((1025, 10), device=device)
    gram_s = torch.eye(1025, device=device) * float(params["owm_ridge"])
    cross_s = torch.zeros((1025, 10), device=device)

    for c0, c1 in pairs:
        m = (y_tr == c0) | (y_tr == c1)
        xp, yp = x_tr[m], y_tr[m]
        perm = torch.randperm(xp.shape[0], generator=g_b, device=device)
        for s in range(0, xp.shape[0], 256):
            idx = perm[s : s + 256]
            xb_img = xp[idx]
            yb = F.one_hot(yp[idx], 10).float()
            gains = torch.exp(
                torch.empty(xb_img.shape[0], device=device).uniform_(
                    float(np.log(0.2)), float(np.log(10.0)), generator=g_b
                )
            )
            seq_b = _make_mnist_stream(xb_img, gains, g_b, n_delay=4)
            seq_n = _causal_rms_seq(seq_b)
            fp = torch.cat([torch.tanh(seq_n.mean(dim=1) @ w_pool + b_pool), torch.ones((xb_img.shape[0], 1), device=device)], dim=1)
            fs = torch.cat([torch.tanh(seq_n[:, -1, :] @ w_pool + b_pool), torch.ones((xb_img.shape[0], 1), device=device)], dim=1)
            gram_p.add_(fp.T @ fp)
            cross_p.add_(fp.T @ yb)
            gram_s.add_(fs.T @ fs)
            cross_s.add_(fs.T @ yb)
    wp_sol = torch.linalg.solve(gram_p, cross_p)
    ws_sol = torch.linalg.solve(gram_s, cross_s)
    te_n = _causal_rms_seq(te_seq)
    fp_te = torch.cat([torch.tanh(te_n.mean(dim=1) @ w_pool + b_pool), torch.ones((te_seq.shape[0], 1), device=device)], dim=1)
    fs_te = torch.cat([torch.tanh(te_n[:, -1, :] @ w_pool + b_pool), torch.ones((te_seq.shape[0], 1), device=device)], dim=1)
    acc_pooled = 100.0 * float(((fp_te @ wp_sol).argmax(dim=1) == y_te).float().mean().item())
    acc_static = 100.0 * float(((fs_te @ ws_sol).argmax(dim=1) == y_te).float().mean().item())

    return {
        "d1_dmcn_v2_acc": acc_dmcn,
        "d1_baseline_pooled_acil_rms_acc": acc_pooled,
        "d1_baseline_static_acil_rms_acc": acc_static,
        "d1_null_untrained_acc": acc_untr,
        "d1_null_blind_acc": blind_dmcn,
        "d1_null_shuffled_acc": acc_shuf,
    }


# ---------------- D2: 10-Task RGB Split-CIFAR-100 (GPU) ----------------


def run_domain_d2_cifar100(seed: int, device: torch.device, params: Dict[str, Any]) -> Dict[str, float]:
    _seed_all(seed + 200, device)
    x_tr, y_tr, x_te, y_te = _get_c100_features(device)
    tasks = [(10 * t, 10 * (t + 1)) for t in range(10)]

    @torch.no_grad()
    def _run_c100(shuffle_labels: bool = False, untrained: bool = False) -> Tuple[float, float]:
        cfg = make_single_config(seed + 201, params)
        net = UnifiedDMCNv2Network([1280, 2048, 100], cfg, device=device, dtype=torch.float32)
        if not untrained:
            g_loc = torch.Generator(device=device).manual_seed(seed + 202)
            y_src = y_tr[torch.randperm(y_tr.shape[0], generator=g_loc, device=device)] if shuffle_labels else y_tr
            for lo, hi in tasks:
                m = (y_tr >= lo) & (y_tr < hi)
                xp, yp = x_tr[m], y_src[m]
                perm = torch.randperm(xp.shape[0], generator=g_loc, device=device)
                for s in range(0, xp.shape[0], 256):
                    idx = perm[s : s + 256]
                    yb = F.one_hot(yp[idx], 100).float()
                    h = net.layers[0](xp[idx], stateless_eval=True)
                    net.layers[1](h, stateless_eval=False)
                    net.layers[1].accumulate_gram(yb)
            net.solve_readout_gram()
        logits = net(x_te, stateless_eval=True)
        acc = 100.0 * float((logits.argmax(dim=1) == y_te).float().mean().item())
        blind = 0.0
        if not untrained and not shuffle_labels:
            bl = net(torch.zeros_like(x_te), stateless_eval=True)
            blind = 100.0 * float((bl.argmax(dim=1) == y_te).float().mean().item())
        return acc, blind

    acc_dmcn, blind_dmcn = _run_c100(False, False)
    acc_untr, _ = _run_c100(False, True)
    acc_shuf, _ = _run_c100(True, False)

    # Baselines: Linear-RLS / ACIL + BP MLP Adam (0 replay)
    with torch.no_grad():
        xa_tr = torch.cat([x_tr, torch.ones((x_tr.shape[0], 1), device=device)], dim=1)
        xa_te = torch.cat([x_te, torch.ones((x_te.shape[0], 1), device=device)], dim=1)
        gram_l = torch.eye(1281, device=device) * float(params["owm_ridge"])
        cross_l = torch.zeros((1281, 100), device=device)
        for lo, hi in tasks:
            m = (y_tr >= lo) & (y_tr < hi)
            xp, yp = xa_tr[m], F.one_hot(y_tr[m], 100).float()
            gram_l.add_(xp.T @ xp)
            cross_l.add_(xp.T @ yp)
        w_l = torch.linalg.solve(gram_l, cross_l)
        acc_rls = 100.0 * float(((xa_te @ w_l).argmax(dim=1) == y_te).float().mean().item())

    _seed_all(seed + 205, device)
    mlp = nn.Sequential(nn.Linear(1280, 2048), nn.Tanh(), nn.Linear(2048, 100)).to(device)
    opt = torch.optim.Adam(mlp.parameters(), lr=1e-3)
    g_bp = torch.Generator(device=device).manual_seed(seed + 206)
    for lo, hi in tasks:
        m = (y_tr >= lo) & (y_tr < hi)
        xp, yp = x_tr[m], y_tr[m]
        perm = torch.randperm(xp.shape[0], generator=g_bp, device=device)
        for s in range(0, xp.shape[0], 256):
            idx = perm[s : s + 256]
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(mlp(xp[idx]), yp[idx]).backward()
            opt.step()
    with torch.no_grad():
        acc_bp = 100.0 * float((mlp(x_te).argmax(dim=1) == y_te).float().mean().item())

    return {
        "d2_dmcn_v2_acc": acc_dmcn,
        "d2_baseline_linear_rls_acc": acc_rls,
        "d2_baseline_bp_mlp_adam_acc": acc_bp,
        "d2_null_untrained_acc": acc_untr,
        "d2_null_blind_acc": blind_dmcn,
        "d2_null_shuffled_acc": acc_shuf,
    }


# ---------------- D3: Conflicting Continuous Regimes (CPU) ----------------


def _generate_lorenz(seed: int, n_steps: int, dt: float = 0.02) -> np.ndarray:
    rng = np.random.RandomState(seed)
    state = np.array([1.0, 1.0, 1.0], dtype=np.float64) + rng.normal(0.0, 0.5, size=3)
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
    traj = np.zeros((n_steps + 200, 3), dtype=np.float64)
    for t in range(n_steps + 200):
        x, y, z = state
        state = state + dt * np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])
        traj[t] = state
    return (traj[200:] / 20.0).astype(np.float32)


def run_domain_d3_conflicting_dynamics(seed: int, params: Dict[str, Any]) -> Dict[str, float]:
    rng = np.random.RandomState(seed + 300)
    # D3a: Unseen Chaotic Lorenz 1-step forecasting
    tr_lor = _generate_lorenz(seed + 310, 500)
    te_lor = _generate_lorenz(seed + 320, 300)
    var_lor = float(np.var(te_lor[1:])) + 1e-12
    pers_nmse = float(np.mean((te_lor[:-1] - te_lor[1:]) ** 2) / var_lor)

    cfg_lor = make_single_config(seed + 301, params)
    net_lor = UnifiedDMCNv2Network([3, 64, 3], cfg_lor, dtype=torch.float32)
    net_lor_sh = UnifiedDMCNv2Network([3, 64, 3], cfg_lor, dtype=torch.float32)
    # Low readout ridge for continuous low-noise regression via exact same config's ridge scaled gently?
    # NO — strict single-config rule: keep exact same UnifiedDMCNv2Config untouched!
    perm_lor = rng.permutation(len(tr_lor) - 1)
    net_lor.reset_state()
    net_lor_sh.reset_state()
    for t in range(len(tr_lor) - 1):
        xt = torch.from_numpy(tr_lor[t])
        h = net_lor.layers[0](xt, dt=1.0, stateless_eval=False)
        net_lor.layers[1](h, stateless_eval=False)
        net_lor.layers[1].accumulate_gram(torch.from_numpy(tr_lor[t + 1]))

        hs = net_lor_sh.layers[0](xt, dt=1.0, stateless_eval=False)
        net_lor_sh.layers[1](hs, stateless_eval=False)
        net_lor_sh.layers[1].accumulate_gram(torch.from_numpy(tr_lor[perm_lor[t] + 1]))
    net_lor.solve_readout_gram()
    net_lor_sh.solve_readout_gram()

    net_lor.reset_state()
    net_lor_sh.reset_state()
    p_lor, p_lor_sh = [], []
    for t in range(len(te_lor) - 1):
        xt = torch.from_numpy(te_lor[t])
        p_lor.append(net_lor(xt, dt=1.0, stateless_eval=False).numpy())
        p_lor_sh.append(net_lor_sh(xt, dt=1.0, stateless_eval=False).numpy())
    d3a_nmse = float(np.mean((np.asarray(p_lor) - te_lor[1:]) ** 2) / var_lor)
    d3a_shuf_nmse = float(np.mean((np.asarray(p_lor_sh) - te_lor[1:]) ** 2) / var_lor)

    # D3b: 100x Sensor Gain-Shock Nonlinear Regression (gains in [0.2, 20.0])
    w_gs = rng.randn(2, 6).astype(np.float32) * 0.8
    train_gains = [1.0, 20.0, 0.2, 10.0]
    gs_x, gs_y = [], []
    for i in range(400):
        xb = rng.randn(6).astype(np.float32)
        xb_u = xb / (float(np.sqrt(np.mean(xb * xb))) + 1e-6)
        gs_x.append(xb * float(train_gains[i // 100]))
        gs_y.append(np.tanh(w_gs @ xb_u).astype(np.float32))
    gs_x_a = np.asarray(gs_x)
    gs_y_a = np.asarray(gs_y)

    gs_te_x, gs_te_y = [], []
    for _ in range(150):
        xb = rng.randn(6).astype(np.float32)
        xb_u = xb / (float(np.sqrt(np.mean(xb * xb))) + 1e-6)
        g_te = float(np.exp(rng.uniform(np.log(0.2), np.log(20.0))))
        gs_te_x.append(xb * g_te)
        gs_te_y.append(np.tanh(w_gs @ xb_u).astype(np.float32))
    gs_te_x_a = np.asarray(gs_te_x)
    gs_te_y_a = np.asarray(gs_te_y)
    var_gs = float(np.var(gs_te_y_a)) + 1e-12

    cfg_gs = make_single_config(seed + 302, params)
    net_gs = UnifiedDMCNv2Network([6, 64, 2], cfg_gs, dtype=torch.float32)
    net_gs_sh = UnifiedDMCNv2Network([6, 64, 2], cfg_gs, dtype=torch.float32)
    net_gs.warmup_weight_mirrors(25)
    net_gs_sh.warmup_weight_mirrors(25)
    perm_gs = rng.permutation(400)
    # Online learning lets the single scalar scale_gate_logit adapt locally against 100x gain shocks!
    for ep in range(3):
        for i in range(0, 400, 32):
            xb_t = torch.from_numpy(gs_x_a[i : i + 32])
            yb_t = torch.from_numpy(gs_y_a[i : i + 32])
            yb_sh = torch.from_numpy(gs_y_a[perm_gs[i : i + 32]])
            if ep < 2:
                net_gs.learn_step(xb_t, yb_t, update_projector=False)
                net_gs.solve_readout_gram(align_fb_steps=2)
                net_gs_sh.learn_step(xb_t, yb_sh, update_projector=False)
                net_gs_sh.solve_readout_gram(align_fb_steps=2)
            else:
                if i == 0:
                    assert net_gs.layers[1].gram_head is not None and net_gs_sh.layers[1].gram_head is not None
                    net_gs.layers[1].gram_head.reset()
                    net_gs_sh.layers[1].gram_head.reset()
                h = net_gs.layers[0](xb_t, stateless_eval=True)
                net_gs.layers[1](h, stateless_eval=False)
                net_gs.layers[1].accumulate_gram(yb_t)
                hs = net_gs_sh.layers[0](xb_t, stateless_eval=True)
                net_gs_sh.layers[1](hs, stateless_eval=False)
                net_gs_sh.layers[1].accumulate_gram(yb_sh)
    net_gs.solve_readout_gram()
    net_gs_sh.solve_readout_gram()

    p_gs = net_gs(torch.from_numpy(gs_te_x_a), stateless_eval=True).numpy()
    p_gs_sh = net_gs_sh(torch.from_numpy(gs_te_x_a), stateless_eval=True).numpy()
    d3b_nmse = float(np.mean((p_gs - gs_te_y_a) ** 2) / var_gs)
    d3b_shuf_nmse = float(np.mean((p_gs_sh - gs_te_y_a) ** 2) / var_gs)

    # Baseline: BP MLP Adam on 100x Gain-Shock
    torch.manual_seed(seed + 305)
    mlp_gs = nn.Sequential(nn.Linear(6, 64), nn.Tanh(), nn.Linear(64, 2))
    opt_gs = torch.optim.Adam(mlp_gs.parameters(), lr=5e-3)
    xt_gs, yt_gs = torch.from_numpy(gs_x_a), torch.from_numpy(gs_y_a)
    for _ in range(80):
        opt_gs.zero_grad(set_to_none=True)
        ((mlp_gs(xt_gs) - yt_gs) ** 2).mean().backward()
        opt_gs.step()
    with torch.no_grad():
        p_bp_gs = mlp_gs(torch.from_numpy(gs_te_x_a)).numpy()
    d3b_bp_nmse = float(np.mean((p_bp_gs - gs_te_y_a) ** 2) / var_gs)

    # D3c: 4-Step Delayed-Cue Classification with 50x gain shock
    cues = np.array([[1.0, 1.0, -1.0, -1.0], [-1.0, -1.0, 1.0, 1.0]], dtype=np.float32)
    cfg_dc = make_single_config(seed + 303, params)
    net_dc = UnifiedDMCNv2Network([4, 32, 1], cfg_dc, dtype=torch.float32)
    net_dc_sh = UnifiedDMCNv2Network([4, 32, 1], cfg_dc, dtype=torch.float32)

    def _make_dc_batch(n_ep: int) -> Tuple[torch.Tensor, np.ndarray]:
        seqs = np.zeros((n_ep, 5, 4), dtype=np.float32)
        lbls = np.zeros(n_ep, dtype=np.int64)
        for i in range(n_ep):
            lbl = i % 2
            lbls[i] = lbl
            g = float(np.exp(rng.uniform(np.log(0.2), np.log(10.0))))
            seqs[i, 0] = (cues[lbl] + rng.normal(0.0, 0.15, size=4)).astype(np.float32) * g
            seqs[i, 1:] = rng.normal(0.0, 0.10, size=(4, 4)).astype(np.float32) * g
        return torch.from_numpy(seqs), lbls

    dc_tr_x, dc_tr_y = _make_dc_batch(160)
    dc_te_x, dc_te_y = _make_dc_batch(80)
    y_sgn = torch.tensor(np.where(dc_tr_y == 1, 1.0, -1.0), dtype=torch.float32).unsqueeze(1)
    y_sgn_sh = y_sgn[rng.permutation(160)]

    h_dc = net_dc.layers[0](dc_tr_x, dt=1.0, stateless_eval=True)
    net_dc.layers[1](h_dc, stateless_eval=False)
    net_dc.layers[1].accumulate_gram(y_sgn)
    net_dc.solve_readout_gram()

    h_dcs = net_dc_sh.layers[0](dc_tr_x, dt=1.0, stateless_eval=True)
    net_dc_sh.layers[1](h_dcs, stateless_eval=False)
    net_dc_sh.layers[1].accumulate_gram(y_sgn_sh)
    net_dc_sh.solve_readout_gram()

    p_dc = (net_dc(dc_te_x, dt=1.0, stateless_eval=True).squeeze(1).numpy() > 0.0).astype(np.int64)
    p_dc_bl = (net_dc(torch.zeros_like(dc_te_x), dt=1.0, stateless_eval=True).squeeze(1).numpy() > 0.0).astype(np.int64)
    p_dc_sh = (net_dc_sh(dc_te_x, dt=1.0, stateless_eval=True).squeeze(1).numpy() > 0.0).astype(np.int64)

    return {
        "d3a_lorenz_nmse": d3a_nmse,
        "d3a_baseline_persistence_nmse": pers_nmse,
        "d3a_null_shuffled_nmse": d3a_shuf_nmse,
        "d3b_shock100x_nmse": d3b_nmse,
        "d3b_baseline_bp_mlp_nmse": d3b_bp_nmse,
        "d3b_null_shuffled_nmse": d3b_shuf_nmse,
        "d3c_delay4_acc": 100.0 * float(np.mean(p_dc == dc_te_y)),
        "d3c_null_blind_acc": 100.0 * float(np.mean(p_dc_bl == dc_te_y)),
        "d3c_null_shuffled_acc": 100.0 * float(np.mean(p_dc_sh == dc_te_y)),
    }


# ---------------- D4: Zero-Shot Rule x Operand Composition (CPU) ----------------


def run_domain_d4_compositional(seed: int, params: Dict[str, Any]) -> Dict[str, float]:
    rng = np.random.RandomState(seed + 400)
    perm = rng.permutation(8)
    ops_m = [np.eye(4), -np.eye(4), np.roll(np.eye(4), 1, axis=0), np.roll(np.eye(4), 2, axis=0)]
    operands = rng.randn(12, 4)
    operands /= np.linalg.norm(operands, axis=1, keepdims=True) + 1e-8

    all_p = [(o, v) for o in range(4) for v in range(12)]
    test_p = {(o, (3 * o + k) % 12) for o in range(4) for k in range(3)}
    train_p = [p for p in all_p if p not in test_p]

    def _sample(pairs: List[Tuple[int, int]], n_per: int) -> Tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for o, vi in pairs:
            op_vec = np.zeros(4, dtype=np.float32)
            op_vec[o] = 1.0
            v = operands[vi].astype(np.float32)
            tgt = (ops_m[o] @ v).astype(np.float32)
            for _ in range(n_per):
                raw = np.concatenate([op_vec, v]) + rng.normal(0.0, 0.03, size=8).astype(np.float32)
                xs.append(raw[perm])
                ys.append(tgt)
        return np.asarray(xs), np.asarray(ys)

    x_tr_np, y_tr_np = _sample(train_p, 15)
    x_te_np, y_te_np = _sample(list(test_p), 10)
    x_tr = torch.from_numpy(x_tr_np)
    y_tr = torch.from_numpy(y_tr_np)
    x_te = torch.from_numpy(x_te_np)

    def _cos_acc(preds: np.ndarray) -> float:
        ok = 0
        for i in range(len(preds)):
            p_n = preds[i] / (np.linalg.norm(preds[i]) + 1e-8)
            t_n = y_te_np[i] / (np.linalg.norm(y_te_np[i]) + 1e-8)
            if float(np.dot(p_n, t_n)) > 0.70:
                ok += 1
        return 100.0 * ok / float(len(preds))

    def _run_v2(shuffle_targets: bool = False, untrained: bool = False) -> Tuple[float, float]:
        cfg = make_single_config(seed + 401, params)
        net = UnifiedDMCNv2Network([8, 128, 4], cfg, dtype=torch.float32)
        if not untrained:
            net.warmup_weight_mirrors(30)
            y_src = y_tr[rng.permutation(len(y_tr))] if shuffle_targets else y_tr
            # Online local PDNCv2 + Gram-Cholesky readout refinement (zero backprop!)
            for ep in range(25):
                ord_i = rng.permutation(len(x_tr))
                for s in range(0, len(x_tr), 32):
                    idx = ord_i[s : s + 32]
                    net.learn_step(x_tr[idx], y_src[idx], update_projector=False)
                net.solve_readout_gram(align_fb_steps=4)
            # Final clean exact readout solve on settled hidden representations
            assert net.layers[1].gram_head is not None
            net.layers[1].gram_head.reset()
            h_all = net.layers[0](x_tr, stateless_eval=True)
            net.layers[1](h_all, stateless_eval=False)
            net.layers[1].accumulate_gram(y_src)
            net.solve_readout_gram()

        p = net(x_te, stateless_eval=True).numpy()
        acc = _cos_acc(p)
        blind = _cos_acc(net(torch.zeros_like(x_te), stateless_eval=True).numpy()) if (not untrained and not shuffle_targets) else 0.0
        return acc, blind

    acc_dmcn, blind_dmcn = _run_v2(False, False)
    acc_untr, _ = _run_v2(False, True)
    acc_shuf, _ = _run_v2(True, False)

    # Baselines: BP MLP Adam + Linear Ridge
    torch.manual_seed(seed + 405)
    mlp = nn.Sequential(nn.Linear(8, 128), nn.Tanh(), nn.Linear(128, 4))
    opt = torch.optim.Adam(mlp.parameters(), lr=1e-2)
    for _ in range(250):
        opt.zero_grad(set_to_none=True)
        ((mlp(x_tr) - y_tr) ** 2).mean().backward()
        opt.step()
    with torch.no_grad():
        acc_bp = _cos_acc(mlp(x_te).numpy())

    xa_tr = torch.cat([x_tr, torch.ones((len(x_tr), 1))], dim=1)
    xa_te = torch.cat([x_te, torch.ones((len(x_te), 1))], dim=1)
    w_lin = torch.linalg.solve(xa_tr.T @ xa_tr + 0.1 * torch.eye(9), xa_tr.T @ y_tr)
    acc_lin = _cos_acc((xa_te @ w_lin).numpy())

    return {
        "d4_dmcn_v2_unseen_acc": acc_dmcn,
        "d4_baseline_bp_mlp_adam_acc": acc_bp,
        "d4_baseline_linear_ridge_acc": acc_lin,
        "d4_null_untrained_acc": acc_untr,
        "d4_null_blind_acc": blind_dmcn,
        "d4_null_shuffled_acc": acc_shuf,
    }


# ---------------- D5: Coordinate-Free 16x16 Pixel Pong RL (CPU) ----------------


def run_domain_d5_pixel_pong(seed: int, params: Dict[str, Any]) -> Dict[str, float]:
    torch.set_num_threads(1)
    perm = np.random.RandomState(seed + 5555).permutation(256)
    n_train, n_eval = 2000, 100

    def _mk(s: int) -> UnifiedDMCNv2ActorCritic:
        cfg = make_single_config(s, params)
        ac = UnifiedDMCNv2ActorCritic(
            d_obs=256,
            hidden_dims=[64],
            n_actions=3,
            cfg=cfg,
            beta_entropy=0.015,
            critic_apical_weight=0.5,
            critic_eta_mult=2.0,
            clean_readout_heads=True,
            terminal_only_td=False,
            device="cpu",
            dtype=torch.float32,
        )
        ac.warmup_weight_mirrors(40)
        return ac

    ag_std = _mk(seed + 500)
    _train_ac(ag_std, np.random.RandomState(seed + 2000), n_train)
    hit_std, _ = _eval_ac(ag_std, np.random.RandomState(seed + 7000), n_eval)
    hit_blind, _ = _eval_ac(ag_std, np.random.RandomState(seed + 7000), n_eval, blind=True)

    ag_perm = _mk(seed + 500)
    _train_ac(ag_perm, np.random.RandomState(seed + 2000), n_train, perm=perm)
    hit_perm, _ = _eval_ac(ag_perm, np.random.RandomState(seed + 7000), n_eval, perm=perm)

    ag_shuf = _mk(seed + 500)
    _train_ac(ag_shuf, np.random.RandomState(seed + 2000), n_train, shuffle_reward=True)
    hit_shuf, _ = _eval_ac(ag_shuf, np.random.RandomState(seed + 7000), n_eval)

    ag_untr = _mk(seed + 500)
    hit_untr, _ = _eval_ac(ag_untr, np.random.RandomState(seed + 7000), n_eval)

    bp_std = TorchA2CBaseline(d_hid=128, seed=seed + 77, lr=1.5e-3)
    env_bp = PongEnv()
    rng_bp = np.random.RandomState(seed + 2000)
    for _ in range(n_train):
        env_bp.reset_serve(rng_bp, ood=False)
        bp_std.train_serve(env_bp)
    hit_bp = bp_std.eval_serves(np.random.RandomState(seed + 7000), n_eval)

    return {
        "d5_dmcn_v2_std_hit_rate": hit_std,
        "d5_dmcn_v2_perm_hit_rate": hit_perm,
        "d5_baseline_bp_a2c_hit_rate": hit_bp,
        "d5_null_untrained_hit_rate": hit_untr,
        "d5_null_blind_hit_rate": hit_blind,
        "d5_null_shuffled_reward_hit_rate": hit_shuf,
        "d5_null_random_hit_rate": _eval_random(np.random.RandomState(seed + 7000), n_eval),
    }


# ---------------- D6: Depth-3 (L=3) 24D Noisy XOR (CPU) ----------------


def run_domain_d6_depth3_noisy_xor(seed: int, params: Dict[str, Any]) -> Dict[str, float]:
    rng = np.random.RandomState(seed + 600)
    x_tr = torch.from_numpy(rng.randn(1600, 24).astype(np.float32))
    y_tr = torch.sign(x_tr[:, 0] * x_tr[:, 1]).unsqueeze(1)
    x_te = torch.from_numpy(rng.randn(400, 24).astype(np.float32))
    y_te = torch.sign(x_te[:, 0] * x_te[:, 1]).unsqueeze(1)

    def _run_d3(ablation: Optional[DMCNv2Ablation] = None, shuffle_labels: bool = False, untrained: bool = False) -> Tuple[float, float]:
        cfg = make_single_config(seed + 601, params, ablation=ablation)
        net = UnifiedDMCNv2Network([24, 64, 32, 1], cfg, dtype=torch.float32)
        if not untrained:
            net.warmup_weight_mirrors(40)
            y_src = y_tr[rng.permutation(len(y_tr))] if shuffle_labels else y_tr
            for _ in range(20):
                ord_i = rng.permutation(len(x_tr))
                for s in range(0, len(x_tr), 32):
                    idx = ord_i[s : s + 32]
                    net.learn_step(x_tr[idx], y_src[idx], update_projector=False)
                net.solve_readout_gram(align_fb_steps=4)
            assert net.layers[-1].gram_head is not None
            net.layers[-1].gram_head.reset()
            h_cur = x_tr
            for lyr in net.layers[:-1]:
                h_cur = lyr(h_cur, stateless_eval=True)
            net.layers[-1](h_cur, stateless_eval=False)
            net.layers[-1].accumulate_gram(y_src)
            net.solve_readout_gram()
        pred = torch.sign(net(x_te, stateless_eval=True))
        acc = 100.0 * float((pred == y_te).float().mean().item())
        blind = 0.0
        if not untrained and not shuffle_labels and ablation is None:
            pb = torch.sign(net(torch.zeros_like(x_te), stateless_eval=True))
            blind = 100.0 * float((pb == y_te).float().mean().item())
        return acc, blind

    acc_dmcn, blind_dmcn = _run_d3()
    acc_shuf_ap, _ = _run_d3(ablation=DMCNv2Ablation(shuffle_apical=True))
    acc_untr, _ = _run_d3(untrained=True)
    acc_shuf_lbl, _ = _run_d3(shuffle_labels=True)

    # Depth-3 BP MLP Adam + Linear Ridge
    torch.manual_seed(seed + 605)
    mlp = nn.Sequential(nn.Linear(24, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1))
    opt = torch.optim.Adam(mlp.parameters(), lr=3e-3)
    for _ in range(20):
        ord_i = rng.permutation(len(x_tr))
        for s in range(0, len(x_tr), 32):
            idx = ord_i[s : s + 32]
            opt.zero_grad(set_to_none=True)
            ((mlp(x_tr[idx]) - y_tr[idx]) ** 2).mean().backward()
            opt.step()
    with torch.no_grad():
        acc_bp = 100.0 * float((torch.sign(mlp(x_te)) == y_te).float().mean().item())

    xa_tr = torch.cat([x_tr, torch.ones((len(x_tr), 1))], dim=1)
    xa_te = torch.cat([x_te, torch.ones((len(x_te), 1))], dim=1)
    w_lin = torch.linalg.solve(xa_tr.T @ xa_tr + 1.0 * torch.eye(25), xa_tr.T @ y_tr)
    acc_lin = 100.0 * float((torch.sign(xa_te @ w_lin) == y_te).float().mean().item())

    return {
        "d6_dmcn_v2_depth3_acc": acc_dmcn,
        "d6_baseline_bp_depth3_acc": acc_bp,
        "d6_baseline_linear_acc": acc_lin,
        "d6_null_shuffle_apical_acc": acc_shuf_ap,
        "d6_null_untrained_acc": acc_untr,
        "d6_null_blind_acc": blind_dmcn,
        "d6_null_shuffled_acc": acc_shuf_lbl,
    }


def _cpu_domains_worker(args_tuple: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
    seed, params = args_tuple
    torch.set_num_threads(1)
    row: Dict[str, Any] = {"seed": seed}
    row.update(run_domain_d3_conflicting_dynamics(seed, params))
    row.update(run_domain_d4_compositional(seed, params))
    row.update(run_domain_d5_pixel_pong(seed, params))
    row.update(run_domain_d6_depth3_noisy_xor(seed, params))
    return row


def run_all_domains(seeds: List[int], params: Dict[str, Any], workers: int = 10) -> List[Dict[str, Any]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with ProcessPoolExecutor(max_workers=min(workers, len(seeds))) as ex:
        cpu_rows = list(ex.map(_cpu_domains_worker, [(s, params) for s in seeds]))
    for row in cpu_rows:
        s = int(row["seed"])
        row.update(run_domain_d1_temporal_mnist(s, device, params))
        row.update(run_domain_d2_cifar100(s, device, params))
    return cpu_rows


# Up to 4 pre-registered single-config candidates on disjoint validation seed 999
VAL_CANDIDATES: List[Dict[str, Any]] = [
    {
        "name": "g1_spines3_ridge5_eta0015",
        "n_branches": 2,
        "n_spine_scales": 3,
        "tau_min": 2.0,
        "tau_max": 24.0,
        "gamma_mul": 0.35,
        "dcaap_mix": 0.20,
        "lateral_strength": 0.05,
        "owm_blocks": 4,
        "owm_ridge": 5.0,
        "mesu_floor": 0.02,
        "eta": 0.0015,
        "eta_oja": 0.0,
        "eta_scale_gate": 0.05,
        "lambda_kp": 0.001,
        "weight_init_scale": 1.0,
    },
    {
        "name": "g2_spines3_ridge1_eta002",
        "n_branches": 2,
        "n_spine_scales": 3,
        "tau_min": 2.0,
        "tau_max": 24.0,
        "gamma_mul": 0.40,
        "dcaap_mix": 0.20,
        "lateral_strength": 0.05,
        "owm_blocks": 4,
        "owm_ridge": 1.0,
        "mesu_floor": 0.02,
        "eta": 0.002,
        "eta_oja": 0.0,
        "eta_scale_gate": 0.08,
        "lambda_kp": 0.001,
        "weight_init_scale": 1.0,
    },
    {
        "name": "g3_spines2_ridge2_eta0015",
        "n_branches": 2,
        "n_spine_scales": 2,
        "tau_min": 2.0,
        "tau_max": 20.0,
        "gamma_mul": 0.40,
        "dcaap_mix": 0.20,
        "lateral_strength": 0.05,
        "owm_blocks": 4,
        "owm_ridge": 2.0,
        "mesu_floor": 0.02,
        "eta": 0.0015,
        "eta_oja": 0.0,
        "eta_scale_gate": 0.08,
        "lambda_kp": 0.001,
        "weight_init_scale": 1.2,
    },
    {
        "name": "g4_spines3_ridge2_eta0015_w12",
        "n_branches": 2,
        "n_spine_scales": 3,
        "tau_min": 2.0,
        "tau_max": 24.0,
        "gamma_mul": 0.45,
        "dcaap_mix": 0.25,
        "lateral_strength": 0.05,
        "owm_blocks": 4,
        "owm_ridge": 2.0,
        "mesu_floor": 0.02,
        "eta": 0.0015,
        "eta_oja": 0.0,
        "eta_scale_gate": 0.10,
        "lambda_kp": 0.001,
        "weight_init_scale": 1.2,
    },
]


def _val_composite(row: Dict[str, Any]) -> float:
    """Balanced normalized score across all 6 domains on validation seed 999."""
    s1 = float(row["d1_dmcn_v2_acc"]) / 100.0
    s2 = float(row["d2_dmcn_v2_acc"]) / 100.0
    s3 = (
        max(0.0, 1.0 - float(row["d3a_lorenz_nmse"]))
        + max(0.0, 1.0 - float(row["d3b_shock100x_nmse"]))
        + float(row["d3c_delay4_acc"]) / 100.0
    ) / 3.0
    s4 = float(row["d4_dmcn_v2_unseen_acc"]) / 100.0
    s5 = 0.5 * (float(row["d5_dmcn_v2_std_hit_rate"]) + float(row["d5_dmcn_v2_perm_hit_rate"])) / 100.0
    s6 = float(row["d6_dmcn_v2_depth3_acc"]) / 100.0
    return float((s1 + s2 + s3 + s4 + s5 + s6) / 6.0)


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
        entries: List[Dict[str, Any]] = []
        for idx, cand in enumerate(VAL_CANDIDATES):
            tc = time.perf_counter()
            row = run_all_domains([999], cand, workers=1)[0]
            comp = _val_composite(row)
            entries.append(
                {
                    "run_index": idx + 1,
                    "candidate": cand["name"],
                    "params": cand,
                    "elapsed_sec": time.perf_counter() - tc,
                    "composite_score": comp,
                    "metrics": row,
                }
            )
        best = max(entries, key=lambda e: e["composite_score"])
        log_path = out_dir / "tuning_log.json"
        meta_val = results_meta.build_meta(
            exp_id=f"{EXP_ID}_val",
            seeds=list(range(980, 1000)),
            config={"purpose": "validation_seed_999_all_6_domains", "n_candidates": len(entries)},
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
                    "candidates": [
                        {
                            "name": e["candidate"],
                            "score": round(e["composite_score"], 4),
                            "D1_mnist": round(e["metrics"]["d1_dmcn_v2_acc"], 2),
                            "D2_c100": round(e["metrics"]["d2_dmcn_v2_acc"], 2),
                            "D3a_lor": round(e["metrics"]["d3a_lorenz_nmse"], 4),
                            "D3b_shk": round(e["metrics"]["d3b_shock100x_nmse"], 4),
                            "D3c_del": round(e["metrics"]["d3c_delay4_acc"], 2),
                            "D4_comp": round(e["metrics"]["d4_dmcn_v2_unseen_acc"], 2),
                            "D5_std": round(e["metrics"]["d5_dmcn_v2_std_hit_rate"], 2),
                            "D5_perm": round(e["metrics"]["d5_dmcn_v2_perm_hit_rate"], 2),
                            "D6_xor3": round(e["metrics"]["d6_dmcn_v2_depth3_acc"], 2),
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
    per_seed = run_all_domains(test_seeds, chosen, workers=args.workers)
    elapsed = time.perf_counter() - t0

    metric_keys = [k for k in per_seed[0].keys() if k != "seed"]
    summary = {k: summarize([float(r[k]) for r in per_seed]) for k in metric_keys}

    falsifiers = {
        "F1_d1_temporal_mnist": bool(
            summary["d1_dmcn_v2_acc"]["mean"] >= 82.0
            and max(
                summary["d1_null_untrained_acc"]["mean"],
                summary["d1_null_blind_acc"]["mean"],
                summary["d1_null_shuffled_acc"]["mean"],
            )
            <= 15.0
        ),
        "F2_d2_cifar100": bool(
            summary["d2_dmcn_v2_acc"]["mean"] >= 64.0
            and max(
                summary["d2_null_untrained_acc"]["mean"],
                summary["d2_null_blind_acc"]["mean"],
                summary["d2_null_shuffled_acc"]["mean"],
            )
            <= 5.0
        ),
        "F3_d3_conflicting_dynamics": bool(
            summary["d3a_lorenz_nmse"]["mean"] <= 0.05
            and summary["d3b_shock100x_nmse"]["mean"] <= 0.20
            and summary["d3c_delay4_acc"]["mean"] >= 90.0
            and max(summary["d3c_null_blind_acc"]["mean"], summary["d3c_null_shuffled_acc"]["mean"]) <= 60.0
        ),
        "F4_d4_compositional": bool(
            summary["d4_dmcn_v2_unseen_acc"]["mean"] >= 85.0
            and max(
                summary["d4_null_untrained_acc"]["mean"],
                summary["d4_null_blind_acc"]["mean"],
                summary["d4_null_shuffled_acc"]["mean"],
            )
            <= 25.0
        ),
        "F5_d5_pixel_pong_rl": bool(
            summary["d5_dmcn_v2_std_hit_rate"]["mean"] >= 68.0
            and summary["d5_dmcn_v2_perm_hit_rate"]["mean"] >= 65.0
            and max(
                summary["d5_null_untrained_hit_rate"]["mean"],
                summary["d5_null_blind_hit_rate"]["mean"],
                summary["d5_null_shuffled_reward_hit_rate"]["mean"],
                summary["d5_null_random_hit_rate"]["mean"],
            )
            <= 38.0
        ),
        "F6_d6_depth3_noisy_xor": bool(
            summary["d6_dmcn_v2_depth3_acc"]["mean"] >= 80.0
            and max(
                summary["d6_null_shuffle_apical_acc"]["mean"],
                summary["d6_null_untrained_acc"]["mean"],
                summary["d6_null_blind_acc"]["mean"],
                summary["d6_null_shuffled_acc"]["mean"],
            )
            <= 60.0
        ),
    }

    payload = {
        "headline_metric": "single_config_6_domain_gauntlet",
        "n_seeds": len(test_seeds),
        "selected_candidate": chosen["name"],
        "selected_params": chosen,
        "frozen_single_config": asdict(make_single_config(2000, chosen)),
        "elapsed_test_sec": float(elapsed),
        "summary": summary,
        "falsifiers": falsifiers,
        "all_passed": bool(all(falsifiers.values())),
        "per_seed": per_seed,
    }
    meta = results_meta.build_meta(
        exp_id=EXP_ID,
        seeds=test_seeds,
        tuning_seeds=[999],
        config={"candidate": chosen["name"], "params": chosen, "domains": "D1..D6_single_frozen_config"},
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
