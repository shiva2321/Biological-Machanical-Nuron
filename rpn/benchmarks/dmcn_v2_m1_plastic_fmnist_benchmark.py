"""Pre-registered 20-Seed Milestone M1 Benchmark (`dmcn_v2_m1_plastic_fmnist`).

Evaluates whether `UnifiedDMCNv2Network` with plastic hidden Layer 1 (`Block-OWM`
+ MESU floor + null-space-only weight decay + subspace-preserving per-branch RMS
+ antithetic Weight Mirroring) eliminates the `-10.6 pp` hidden-drift continual
forgetting drop seen in `v1` on boundary-free, replay-free `Split-FashionMNIST`
(`d_hid = 256`).

Follows `GEMINI.md` §4-§10 strictly:
- Pre-registration: `results/dmcn_v2_m1_plastic_fmnist/PREREG.md`
- Validation tuning (`--mode val`): disjoint `seed = 999`, logged to `tuning_log.json`
- Frozen test (`--mode test`): 20 held-out seeds `[2000..2019]`, logged to `results.json`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
from dmcn_v2 import DMCNv2Ablation, UnifiedDMCNv2Config, UnifiedDMCNv2Network  # noqa: E402
from neuron_v2.dmcn import PDNCConfig, PDNCTorchNetwork  # noqa: E402

EXP_ID = "dmcn_v2_m1_plastic_fmnist_v2"
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
_DATA_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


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


@torch.no_grad()
def load_fmnist(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = str(device)
    if key not in _DATA_CACHE:
        root = Path.home() / ".cache" / "torchvision_fmnist"
        tr = datasets.FashionMNIST(root=str(root), train=True, download=True)
        te = datasets.FashionMNIST(root=str(root), train=False, download=True)
        _DATA_CACHE[key] = (
            (tr.data.reshape(-1, 784).float() / 255.0).to(device),
            tr.targets.long().to(device),
            (te.data.reshape(-1, 784).float() / 255.0).to(device),
            te.targets.long().to(device),
        )
    return _DATA_CACHE[key]


def _seed_all(seed: int, device: torch.device) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _eval_dmcn_v2(
    net: UnifiedDMCNv2Network,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    p0_te: torch.Tensor,
    blind: bool = False,
) -> Tuple[float, float]:
    net.solve_readout_gram()
    xin = torch.zeros_like(x_te) if blind else x_te
    logits = net(xin, stateless_eval=True)
    preds = logits.argmax(dim=1)
    all_acc = 100.0 * float((preds == y_te).float().mean().item())
    p0_acc = 100.0 * float((preds[p0_te] == y_te[p0_te]).float().mean().item())
    return all_acc, p0_acc


@torch.no_grad()
def run_dmcn_v2_variant(
    seed: int,
    device: torch.device,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    p0_te: torch.Tensor,
    cfg: UnifiedDMCNv2Config,
    *,
    freeze_l1: bool = False,
    shuffle_labels: bool = False,
    untrained: bool = False,
    readout_solve_every: int = 8,
    readout_ridge: float = 20.0,
) -> Dict[str, float]:
    _seed_all(seed + 100, device)
    net = UnifiedDMCNv2Network([784, 256, 10], cfg, device=device, dtype=torch.float32)
    # Match readout ridge for exact Gram-Cholesky head while keeping L1 OWM ridge independent
    if net.layers[-1].gram_head is not None:
        net.layers[-1].gram_head.ridge = float(readout_ridge)
        net.layers[-1].gram_head.reset()

    if untrained:
        all_acc, p0_acc = _eval_dmcn_v2(net, x_te, y_te, p0_te)
        return {"acc": all_acc, "p0_ret": p0_acc, "l1_drift": 0.0}

    net.warmup_weight_mirrors(n_steps=40, batch_probes=32, probe_std=0.5)
    gen = torch.Generator(device=device).manual_seed(seed + 303)

    # Probe hidden-feature drift on Pair-0 test images between end of Pair 0 and end of Pair 4
    h_p0_after_t0: torch.Tensor | None = None
    step_idx = 0
    y_stream = y_tr[torch.randperm(y_tr.shape[0], generator=gen, device=device)] if shuffle_labels else y_tr

    for pair_idx, (c0, c1) in enumerate(PAIRS):
        mask = (y_tr == c0) | (y_tr == c1)
        xp = x_tr[mask]
        yp = y_stream[mask]
        yp_oh = torch.zeros((xp.shape[0], 10), device=device, dtype=torch.float32)
        yp_oh.scatter_(1, yp.unsqueeze(1), 1.0)

        perm = torch.randperm(xp.shape[0], generator=gen, device=device)
        for s in range(0, xp.shape[0], 256):
            idx = perm[s : s + 256]
            xb = xp[idx]
            yb = yp_oh[idx]
            if freeze_l1:
                h = net.layers[0](xb, stateless_eval=True)
                net.layers[1](h, stateless_eval=False)
                net.layers[1].accumulate_gram(yb)
            else:
                net.learn_step(xb, yb, update_projector=True)
                step_idx += 1
                if readout_solve_every > 0 and (step_idx % readout_solve_every == 0):
                    net.solve_readout_gram(align_fb_steps=4)

        if pair_idx == 0:
            h_p0_after_t0 = net.layers[0](x_te[p0_te], stateless_eval=True).clone()

    h_p0_final = net.layers[0](x_te[p0_te], stateless_eval=True)
    assert h_p0_after_t0 is not None
    l1_drift = float(
        (h_p0_final - h_p0_after_t0).norm().item() / (h_p0_after_t0.norm().item() + 1e-12)
    )
    all_acc, p0_acc = _eval_dmcn_v2(net, x_te, y_te, p0_te)
    blind_acc, _ = _eval_dmcn_v2(net, x_te, y_te, p0_te, blind=True)
    return {"acc": all_acc, "p0_ret": p0_acc, "blind_acc": blind_acc, "l1_drift": l1_drift}


@torch.no_grad()
def run_v1_pdnc_subspace(
    seed: int,
    device: torch.device,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    p0_te: torch.Tensor,
) -> Tuple[float, float]:
    _seed_all(seed + 700, device)
    net = PDNCTorchNetwork(
        [
            PDNCConfig(
                d_in=784,
                d_out=256,
                activation="tanh",
                precision_mode="subspace",
                alpha_null=0.05,
                scale_null_by_batch=True,
                eta=0.004,
                weight_decay=0.02,
                weight_init_scale=1.2,
                bias_init_scale=0.35,
                prospective_beta=0.8,
                lambda_kp=0.0,
                seed=seed + 701,
            ),
            PDNCConfig(
                d_in=256,
                d_out=10,
                activation="linear",
                precision_mode="woodbury",
                precision_ridge=20.0,
                alpha_null=1.0,
                eta=1.0,
                weight_init_scale=0.0,
                fb_init_scale=0.5,
                seed=seed + 702,
            ),
        ],
        device=device,
        dtype=torch.float32,
    )
    gen = torch.Generator(device=device).manual_seed(seed + 703)
    for c0, c1 in PAIRS:
        m = (y_tr == c0) | (y_tr == c1)
        xp, yp = x_tr[m], y_tr[m]
        yp_oh = torch.zeros((xp.shape[0], 10), device=device, dtype=torch.float32)
        yp_oh.scatter_(1, yp.unsqueeze(1), 1.0)
        perm = torch.randperm(xp.shape[0], generator=gen, device=device)
        for s in range(0, xp.shape[0], 256):
            idx = perm[s : s + 256]
            net(xp[idx])
            net.learn_prospective(yp_oh[idx])
    logits = net(x_te)
    all_acc = 100.0 * float((logits.argmax(1) == y_te).float().mean().item())
    p0_acc = 100.0 * float((logits[p0_te].argmax(1) == y_te[p0_te]).float().mean().item())
    return all_acc, p0_acc


@torch.no_grad()
def run_linear_rls(
    device: torch.device,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    p0_te: torch.Tensor,
    ridge: float = 20.0,
) -> Tuple[float, float]:
    ones_tr = torch.ones((x_tr.shape[0], 1), device=device, dtype=torch.float32)
    ones_te = torch.ones((x_te.shape[0], 1), device=device, dtype=torch.float32)
    xa_tr = torch.cat([x_tr, ones_tr], dim=1)
    xa_te = torch.cat([x_te, ones_te], dim=1)
    d = xa_tr.shape[1]
    gram = torch.eye(d, device=device, dtype=torch.float32) * ridge
    cross = torch.zeros((d, 10), device=device, dtype=torch.float32)
    for c0, c1 in PAIRS:
        m = (y_tr == c0) | (y_tr == c1)
        xp, yp = xa_tr[m], y_tr[m]
        yp_oh = torch.zeros((xp.shape[0], 10), device=device, dtype=torch.float32)
        yp_oh.scatter_(1, yp.unsqueeze(1), 1.0)
        gram.add_(xp.T @ xp)
        cross.add_(xp.T @ yp_oh)
    w = torch.linalg.solve(gram, cross)
    logits = xa_te @ w
    all_acc = 100.0 * float((logits.argmax(1) == y_te).float().mean().item())
    p0_acc = 100.0 * float((logits[p0_te].argmax(1) == y_te[p0_te]).float().mean().item())
    return all_acc, p0_acc


def run_bp_mlp_baseline(
    seed: int,
    device: torch.device,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    p0_te: torch.Tensor,
    opt_name: str,
    use_ewc: bool = False,
) -> Tuple[float, float]:
    _seed_all(seed + 900, device)
    model = nn.Sequential(nn.Linear(784, 256), nn.Tanh(), nn.Linear(256, 10)).to(device)
    if opt_name == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    ewc_lambda = 500.0
    saved_params: List[List[torch.Tensor]] = []
    saved_fishers: List[List[torch.Tensor]] = []
    gen = torch.Generator(device=device).manual_seed(seed + 901)

    for c0, c1 in PAIRS:
        m = (y_tr == c0) | (y_tr == c1)
        xp, yp = x_tr[m], y_tr[m]
        perm = torch.randperm(xp.shape[0], generator=gen, device=device)
        for s in range(0, xp.shape[0], 256):
            idx = perm[s : s + 256]
            opt.zero_grad()
            loss = F.cross_entropy(model(xp[idx]), yp[idx])
            if use_ewc and saved_params:
                pen = torch.zeros((), device=device)
                for p_old, f_old in zip(saved_params, saved_fishers):
                    for p_cur, po, fo in zip(model.parameters(), p_old, f_old):
                        pen = pen + (fo * (p_cur - po) ** 2).sum()
                loss = loss + 0.5 * ewc_lambda * pen
            loss.backward()
            opt.step()

        if use_ewc:
            # Estimate diagonal Fisher at task boundary (oracle boundary baseline)
            fisher = [torch.zeros_like(p) for p in model.parameters()]
            n_f = min(1024, xp.shape[0])
            for s in range(0, n_f, 128):
                opt.zero_grad()
                fl = F.cross_entropy(model(xp[s : s + 128]), yp[s : s + 128])
                fl.backward()
                for fi, p in zip(fisher, model.parameters()):
                    if p.grad is not None:
                        fi.add_(p.grad.detach() ** 2)
            n_chunks = max(1, (n_f + 127) // 128)
            saved_fishers.append([fi / float(n_chunks) for fi in fisher])
            saved_params.append([p.detach().clone() for p in model.parameters()])

    with torch.no_grad():
        logits = model(x_te)
        all_acc = 100.0 * float((logits.argmax(1) == y_te).float().mean().item())
        p0_acc = 100.0 * float((logits[p0_te].argmax(1) == y_te[p0_te]).float().mean().item())
    return all_acc, p0_acc


def make_cfg(
    seed: int,
    params: Dict[str, Any],
    ablation: DMCNv2Ablation | None = None,
) -> UnifiedDMCNv2Config:
    return UnifiedDMCNv2Config(
        n_branches=int(params["n_branches"]),
        n_spine_scales=0,
        gamma_mul=float(params["gamma_mul"]),
        dcaap_mix=float(params["dcaap_mix"]),
        lateral_strength=float(params["lateral_strength"]),
        connectivity_density=float(params["connectivity_density"]),
        sparse_threshold=64,
        rewire_interval=int(params["rewire_interval"]),
        rewire_fraction=0.05,
        owm_blocks=int(params["owm_blocks"]),
        owm_ridge=float(params["owm_ridge"]),
        mesu_floor=float(params["mesu_floor"]),
        use_gram_cholesky_readout=True,
        eta=float(params["eta"]),
        eta_fb=float(params["eta"]),
        eta_oja=float(params["eta_oja"]),
        lambda_kp=float(params["lambda_kp"]),
        prospective_beta=0.5,
        weight_init_scale=float(params["weight_init_scale"]),
        seed=seed,
        ablation=ablation or DMCNv2Ablation(),
    )


def evaluate_seed(
    seed: int,
    device: torch.device,
    params: Dict[str, Any],
    include_baselines: bool = True,
) -> Dict[str, Any]:
    x_tr, y_tr, x_te, y_te = load_fmnist(device)
    p0_te = (y_te == 0) | (y_te == 1)
    r_every = int(params["readout_solve_every"])
    r_ridge = float(params["readout_ridge"])

    res_plastic = run_dmcn_v2_variant(
        seed,
        device,
        x_tr,
        y_tr,
        x_te,
        y_te,
        p0_te,
        make_cfg(seed, params),
        readout_solve_every=r_every,
        readout_ridge=r_ridge,
    )
    res_frozen = run_dmcn_v2_variant(
        seed,
        device,
        x_tr,
        y_tr,
        x_te,
        y_te,
        p0_te,
        make_cfg(seed, params),
        freeze_l1=True,
        readout_ridge=r_ridge,
    )
    res_no_owm = run_dmcn_v2_variant(
        seed,
        device,
        x_tr,
        y_tr,
        x_te,
        y_te,
        p0_te,
        make_cfg(seed, params, DMCNv2Ablation(ablate_orthogonal_projector=True)),
        readout_solve_every=r_every,
        readout_ridge=r_ridge,
    )
    res_shuf_ap = run_dmcn_v2_variant(
        seed,
        device,
        x_tr,
        y_tr,
        x_te,
        y_te,
        p0_te,
        make_cfg(seed, params, DMCNv2Ablation(shuffle_apical=True)),
        readout_solve_every=r_every,
        readout_ridge=r_ridge,
    )

    row: Dict[str, Any] = {
        "seed": seed,
        "dmcn_v2_plastic_l1_acc": res_plastic["acc"],
        "dmcn_v2_plastic_l1_p0_ret": res_plastic["p0_ret"],
        "dmcn_v2_plastic_l1_drift": res_plastic["l1_drift"],
        "dmcn_v2_frozen_l1_acc": res_frozen["acc"],
        "dmcn_v2_frozen_l1_p0_ret": res_frozen["p0_ret"],
        "dmcn_v2_ablate_owm_acc": res_no_owm["acc"],
        "dmcn_v2_ablate_owm_p0_ret": res_no_owm["p0_ret"],
        "dmcn_v2_ablate_owm_drift": res_no_owm["l1_drift"],
        "dmcn_v2_shuffle_apical_acc": res_shuf_ap["acc"],
        "null_blind_acc": res_plastic["blind_acc"],
    }

    if include_baselines:
        res_untr = run_dmcn_v2_variant(
            seed,
            device,
            x_tr,
            y_tr,
            x_te,
            y_te,
            p0_te,
            make_cfg(seed, params),
            untrained=True,
            readout_ridge=r_ridge,
        )
        res_shuf_lbl = run_dmcn_v2_variant(
            seed,
            device,
            x_tr,
            y_tr,
            x_te,
            y_te,
            p0_te,
            make_cfg(seed, params),
            shuffle_labels=True,
            readout_solve_every=r_every,
            readout_ridge=r_ridge,
        )
        maj_cls = int(torch.bincount(y_tr).argmax().item())
        maj_acc = 100.0 * float((y_te == maj_cls).float().mean().item())

        v1_acc, v1_p0 = run_v1_pdnc_subspace(seed, device, x_tr, y_tr, x_te, y_te, p0_te)
        rls_acc, rls_p0 = run_linear_rls(device, x_tr, y_tr, x_te, y_te, p0_te, ridge=20.0)
        sgd_acc, sgd_p0 = run_bp_mlp_baseline(seed, device, x_tr, y_tr, x_te, y_te, p0_te, "sgd")
        adam_acc, adam_p0 = run_bp_mlp_baseline(seed, device, x_tr, y_tr, x_te, y_te, p0_te, "adam")
        ewc_acc, ewc_p0 = run_bp_mlp_baseline(
            seed, device, x_tr, y_tr, x_te, y_te, p0_te, "adam", use_ewc=True
        )

        row.update(
            {
                "null_untrained_acc": res_untr["acc"],
                "null_shuffled_labels_acc": res_shuf_lbl["acc"],
                "null_majority_acc": maj_acc,
                "baseline_v1_pdnc_subspace_acc": v1_acc,
                "baseline_v1_pdnc_subspace_p0_ret": v1_p0,
                "baseline_linear_rls_acc": rls_acc,
                "baseline_linear_rls_p0_ret": rls_p0,
                "baseline_bp_mlp_sgd_acc": sgd_acc,
                "baseline_bp_mlp_sgd_p0_ret": sgd_p0,
                "baseline_bp_mlp_adam_acc": adam_acc,
                "baseline_bp_mlp_adam_p0_ret": adam_p0,
                "baseline_bp_mlp_ewc_oracle_acc": ewc_acc,
                "baseline_bp_mlp_ewc_oracle_p0_ret": ewc_p0,
            }
        )
    return row


# Pre-registered validation candidates (max 6 per PREREG.md)
VAL_CANDIDATES: List[Dict[str, Any]] = [
    {
        "name": "c1_sparse_owm_mesu002",
        "n_branches": 2,
        "gamma_mul": 0.5,
        "dcaap_mix": 0.25,
        "lateral_strength": 0.15,
        "connectivity_density": 0.25,
        "rewire_interval": 200,
        "owm_blocks": 4,
        "owm_ridge": 50.0,
        "mesu_floor": 0.02,
        "eta": 0.004,
        "eta_oja": 0.002,
        "lambda_kp": 0.005,
        "weight_init_scale": 1.2,
        "readout_solve_every": 8,
        "readout_ridge": 20.0,
    },
    {
        "name": "c2_dense_owm_mesu001",
        "n_branches": 2,
        "gamma_mul": 0.5,
        "dcaap_mix": 0.25,
        "lateral_strength": 0.15,
        "connectivity_density": 1.0,
        "rewire_interval": 200,
        "owm_blocks": 4,
        "owm_ridge": 50.0,
        "mesu_floor": 0.01,
        "eta": 0.004,
        "eta_oja": 0.002,
        "lambda_kp": 0.005,
        "weight_init_scale": 1.4,
        "readout_solve_every": 8,
        "readout_ridge": 20.0,
    },
    {
        "name": "c3_dense_owm_low_eta",
        "n_branches": 2,
        "gamma_mul": 0.5,
        "dcaap_mix": 0.25,
        "lateral_strength": 0.15,
        "connectivity_density": 1.0,
        "rewire_interval": 200,
        "owm_blocks": 4,
        "owm_ridge": 20.0,
        "mesu_floor": 0.005,
        "eta": 0.0015,
        "eta_oja": 0.001,
        "lambda_kp": 0.002,
        "weight_init_scale": 1.6,
        "readout_solve_every": 8,
        "readout_ridge": 20.0,
    },
    {
        "name": "c4_dense_1blk_owm",
        "n_branches": 2,
        "gamma_mul": 0.5,
        "dcaap_mix": 0.25,
        "lateral_strength": 0.10,
        "connectivity_density": 1.0,
        "rewire_interval": 200,
        "owm_blocks": 1,
        "owm_ridge": 20.0,
        "mesu_floor": 0.0,
        "eta": 0.002,
        "eta_oja": 0.001,
        "lambda_kp": 0.002,
        "weight_init_scale": 1.6,
        "readout_solve_every": 8,
        "readout_ridge": 20.0,
    },
    {
        "name": "c5_sparse05_1blk_owm",
        "n_branches": 2,
        "gamma_mul": 0.5,
        "dcaap_mix": 0.25,
        "lateral_strength": 0.10,
        "connectivity_density": 0.5,
        "rewire_interval": 200,
        "owm_blocks": 1,
        "owm_ridge": 20.0,
        "mesu_floor": 0.0,
        "eta": 0.002,
        "eta_oja": 0.001,
        "lambda_kp": 0.002,
        "weight_init_scale": 1.6,
        "readout_solve_every": 8,
        "readout_ridge": 20.0,
    },
    {
        "name": "c6_dense_1blk_strong_init",
        "n_branches": 2,
        "gamma_mul": 0.5,
        "dcaap_mix": 0.25,
        "lateral_strength": 0.05,
        "connectivity_density": 1.0,
        "rewire_interval": 200,
        "owm_blocks": 1,
        "owm_ridge": 10.0,
        "mesu_floor": 0.0,
        "eta": 0.001,
        "eta_oja": 0.0005,
        "lambda_kp": 0.001,
        "weight_init_scale": 2.0,
        "readout_solve_every": 4,
        "readout_ridge": 15.0,
    },
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["val", "test"], default="val")
    ap.add_argument("--candidate", type=str, default="", help="Candidate name for test mode")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = REPO_ROOT / "results" / EXP_ID
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "val":
        entries: List[Dict[str, Any]] = []
        t0 = time.perf_counter()
        for idx, cand in enumerate(VAL_CANDIDATES):
            t_c = time.perf_counter()
            row = evaluate_seed(999, device, cand, include_baselines=(idx == 0))
            entries.append(
                {
                    "run_index": idx + 1,
                    "candidate": cand["name"],
                    "params": cand,
                    "elapsed_sec": time.perf_counter() - t_c,
                    "metrics": row,
                }
            )
        best = max(entries, key=lambda e: e["metrics"]["dmcn_v2_plastic_l1_acc"])
        log_path = out_dir / "tuning_log.json"
        meta_val = results_meta.build_meta(
            exp_id=f"{EXP_ID}_val",
            seeds=list(range(980, 1000)),
            config={"purpose": "validation_seed_999", "n_candidates": len(entries)},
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

    # Frozen test mode on 20 held-out seeds [2000..2019]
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
    per_seed = [evaluate_seed(s, device, chosen, include_baselines=True) for s in test_seeds]
    elapsed = time.perf_counter() - t0

    metric_keys = [k for k in per_seed[0].keys() if k != "seed"]
    summary = {k: summarize([float(r[k]) for r in per_seed]) for k in metric_keys}

    falsifiers = {
        "F1_plastic_acc_ge_80_5": bool(summary["dmcn_v2_plastic_l1_acc"]["mean"] >= 80.5),
        "F2_plastic_within_0_5pp_of_frozen": bool(
            summary["dmcn_v2_plastic_l1_acc"]["mean"] >= summary["dmcn_v2_frozen_l1_acc"]["mean"] - 0.5
        ),
        "F3_plastic_p0_ret_ge_75": bool(summary["dmcn_v2_plastic_l1_p0_ret"]["mean"] >= 75.0),
        "F4_null_controls_le_15": bool(
            max(
                summary["null_untrained_acc"]["mean"],
                summary["null_blind_acc"]["mean"],
                summary["null_shuffled_labels_acc"]["mean"],
                summary["null_majority_acc"]["mean"],
            )
            <= 15.0
        ),
    }

    payload = {
        "headline_metric": "dmcn_v2_plastic_l1_acc",
        "direction": "higher_is_better",
        "n_seeds": len(test_seeds),
        "device": str(device),
        "selected_candidate": chosen["name"],
        "selected_params": chosen,
        "sample_cfg": asdict(make_cfg(2000, chosen)),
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
        config={"candidate": chosen["name"], "params": chosen, "dataset": "Split-FashionMNIST-5pair-1pass"},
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
