"""Generate publication figures for the DMCN/PDNC v2 comprehensive paper.

All plotted values, error bars (95% CI), and SD annotations are loaded dynamically
from the immutable 20-seed JSON result files under `results/` (zero hardcoded data).
Outputs PNG (300 DPI) and SVG files to `docs/figures_v2/`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "docs" / "figures_v2"


def _load(rel_path: str) -> Dict[str, Any]:
    return json.loads((REPO_ROOT / rel_path).read_text(encoding="utf-8"))


def _m_ci(summary: Dict[str, Any], key: str) -> Tuple[float, float, float]:
    d = summary[key]
    return float(d["mean"]), float(d.get("ci95", 0.0)), float(d.get("sd", 0.0))


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.7)
    ax.set_axisbelow(True)


def make_fig0_architecture() -> None:
    """Schematic overview of DMCNv2 neuron cell & PDNCv2 local learning loop."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=300)
    for ax in (ax_a, ax_b):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

    def box(ax: plt.Axes, x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.18,rounding_size=0.25",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.6,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#111827")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=8.0, color="#374151")

    def arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = "#374151", ls: str = "-") -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, ls=ls, shrinkA=2, shrinkB=2),
        )

    # Panel A: DMCNv2 Forward Circuit
    ax_a.set_title("A. DMCNv2 Unified Stateful Neuron Cell (Forward Circuit)", fontsize=11, fontweight="bold", pad=10)
    box(ax_a, 3.2, 8.3, 3.6, 1.1, "Incoming Input x(t)", "1D Step, 2D Batch, or 3D Sequence", "#F3F4F6", "#6B7280")
    box(
        ax_a,
        1.2,
        6.3,
        7.6,
        1.35,
        "1. Causal Volume Knob & Scale Meter",
        "e_t = max((1-a) e_{t-1}, mean(x_t^2)) -> x_norm = clip(x_t / sqrt(e_t), -8, 8)\n+ 1 locally gated log-energy hint: g_scale * tanh(0.5 log(e_t))",
        "#DBEAFE",
        "#2563EB",
    )
    box(ax_a, 0.4, 4.2, 2.7, 1.4, "2a. Present Signal", "x_norm(t)\n(shock-invariant)", "#E0F2FE", "#0284C7")
    box(ax_a, 3.6, 4.2, 2.8, 1.4, "2b. Motion / Transient", "x_norm(t) - EMA(t)\n(catches change)", "#E0F2FE", "#0284C7")
    box(ax_a, 6.9, 4.2, 2.7, 1.4, "2c. Complex Spines (K)", "z_k[t] = r_k e^{iw_k} z + ...\nO(K d_in) phase memory", "#EDE9FE", "#7C3AED")

    box(
        ax_a,
        1.0,
        2.0,
        8.0,
        1.5,
        "3. Paired Active Dendrites (2+ Branches per Neuron)",
        "Branch u_b -> (1-p) tanh(u_b) + p [sig(on) - sig(off)]   (dCaAP band-pass)\nPair Sum + Coincidence: d_even + d_odd + gamma_mul * (d_even * d_odd)",
        "#FEF3C7",
        "#D97706",
    )
    box(
        ax_a,
        2.2,
        0.3,
        5.6,
        1.1,
        "Soma + Divisive Lateral Competition",
        "h(t) = tanh(v) / sqrt(1 + c_lat * mean(tanh(v)^2))",
        "#DCFCE7",
        "#16A34A",
    )

    arrow(ax_a, 5.0, 8.3, 5.0, 7.68)
    arrow(ax_a, 3.0, 6.3, 1.75, 5.63)
    arrow(ax_a, 5.0, 6.3, 5.0, 5.63)
    arrow(ax_a, 7.0, 6.3, 8.25, 5.63)
    arrow(ax_a, 1.75, 4.2, 3.0, 3.53)
    arrow(ax_a, 5.0, 4.2, 5.0, 3.53)
    arrow(ax_a, 8.25, 4.2, 7.0, 3.53)
    arrow(ax_a, 5.0, 2.0, 5.0, 1.43)

    # Panel B: PDNCv2 Local Learning Loop
    ax_b.set_title("B. PDNCv2 Local Plasticity Engine (Zero .backward(), Zero Weight Transport)", fontsize=11, fontweight="bold", pad=10)
    box(ax_b, 0.6, 7.7, 3.8, 1.45, "Layer l Forward Pass", "psi_l -> W_l -> h_l\n(caches local pre/post only)", "#DBEAFE", "#2563EB")
    box(ax_b, 5.6, 7.7, 3.8, 1.45, "Readout / Next Layer l+1", "Clean head [h_L, 1]\nGram-Cholesky or TD error", "#DCFCE7", "#16A34A")
    box(
        ax_b,
        5.3,
        5.1,
        4.3,
        1.7,
        "1. Reciprocal Apical Wire B_fb",
        "Disjoint RNG from W (no transport!)\nAntithetic Weight Mirror (+xi / -xi)\n+ Kolen-Pollack endpoint match",
        "#FCE7F3",
        "#DB2777",
    )
    box(
        ax_b,
        0.4,
        5.1,
        4.3,
        1.7,
        "2. Prospective 2-Pass Settling",
        "Hidden layers update beta * dW first\nRecompute settled h_settled\nReadout learns on settled state",
        "#FEF3C7",
        "#D97706",
    )
    box(
        ax_b,
        0.4,
        2.5,
        4.3,
        1.8,
        "3. Continual Memory Protection",
        "Block-OWM P projects dW sideways\nNull-space-only decay (P @ W)\nSubspace-safe per-branch RMS",
        "#EDE9FE",
        "#7C3AED",
    )
    box(
        ax_b,
        5.3,
        2.5,
        4.3,
        1.8,
        "4. Delayed-Reward RL Traces",
        "TD(lambda) trace E_W in O(1) RAM\nScale-only RMS TD norm (unbiased)\nBurst-gated Oja when surprise != 0",
        "#E0F2FE",
        "#0284C7",
    )
    box(
        ax_b,
        1.5,
        0.4,
        7.0,
        1.3,
        "Updated Synaptic Weights W_l and Feedback B_fb",
        "Strict no-autograd buffers (requires_grad = False everywhere)",
        "#F3F4F6",
        "#374151",
    )

    arrow(ax_b, 4.43, 8.4, 5.57, 8.4, color="#2563EB")
    arrow(ax_b, 7.5, 7.67, 7.5, 6.83, color="#DB2777", ls="--")
    arrow(ax_b, 5.27, 5.95, 4.73, 5.95, color="#DB2777", ls="--")
    arrow(ax_b, 2.55, 5.07, 2.55, 4.33, color="#7C3AED")
    arrow(ax_b, 7.45, 5.07, 7.45, 4.33, color="#0284C7")
    arrow(ax_b, 2.55, 2.47, 3.8, 1.73, color="#374151")
    arrow(ax_b, 7.45, 2.47, 6.2, 1.73, color="#374151")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_v2_0_architecture.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_v2_0_architecture.svg", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_v2_0_architecture.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig1_m1_plastic_fmnist() -> None:
    """Milestone M1 v2: Plastic L1 Split-FashionMNIST parity, OWM lift, and drift."""
    d_m1 = _load("results/dmcn_v2_m1_plastic_fmnist_v2/results.json")["summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=300, gridspec_kw={"width_ratios": [1.55, 1.0]})

    items = [
        ("DMCNv2\nPlastic L1", "dmcn_v2_plastic_l1_acc", "#2563EB"),
        ("DMCNv2\nFrozen L1", "dmcn_v2_frozen_l1_acc", "#60A5FA"),
        ("Linear-RLS\n(Raw Pixels)", "baseline_linear_rls_acc", "#059669"),
        ("v1 PDNC\nSubspace", "baseline_v1_pdnc_subspace_acc", "#F59E0B"),
        ("DMCNv2\n-OWM", "dmcn_v2_ablate_owm_acc", "#DC2626"),
        ("BP MLP\nAdam", "baseline_bp_mlp_adam_acc", "#6B7280"),
        ("BP EWC\n(Oracle)", "baseline_bp_mlp_ewc_oracle_acc", "#9CA3AF"),
        ("Null:\nShuf Lbl", "null_shuffled_labels_acc", "#D1D5DB"),
    ]
    labels = [x[0] for x in items]
    means = [_m_ci(d_m1, x[1])[0] for x in items]
    cis = [_m_ci(d_m1, x[1])[1] for x in items]
    colors = [x[2] for x in items]

    x = np.arange(len(items))
    bars = ax1.bar(x, means, yerr=cis, capsize=3.5, color=colors, edgecolor="#1F2937", linewidth=0.8, width=0.68)
    ax1.axhline(10.0, color="#9CA3AF", ls=":", lw=1.0, label="10-class chance (10%)")
    for b, m in zip(bars, means):
        ax1.text(b.get_x() + b.get_width() / 2, m + 1.8, f"{m:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.2)
    ax1.set_ylim(0, 96)
    ax1.set_ylabel("Held-Out 10-Class Accuracy (%)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Boundary-Free Split-FashionMNIST (d=256, 1 Pass, 0 Replay, n=20)", fontsize=10.2, fontweight="bold")
    _style_ax(ax1)

    # Panel B: Pair-0 retention & relative L1 hidden drift
    ret_items = [
        ("DMCNv2 Plastic L1", "dmcn_v2_plastic_l1_p0_ret", "#2563EB"),
        ("DMCNv2 Frozen L1", "dmcn_v2_frozen_l1_p0_ret", "#60A5FA"),
        ("v1 PDNC Subspace", "baseline_v1_pdnc_subspace_p0_ret", "#F59E0B"),
        ("DMCNv2 -OWM", "dmcn_v2_ablate_owm_p0_ret", "#DC2626"),
    ]
    rx = np.arange(len(ret_items))
    rmeans = [_m_ci(d_m1, k[1])[0] for k in ret_items]
    rcis = [_m_ci(d_m1, k[1])[1] for k in ret_items]
    rcols = [k[2] for k in ret_items]
    rbars = ax2.bar(rx, rmeans, yerr=rcis, capsize=3.5, color=rcols, edgecolor="#1F2937", linewidth=0.8, width=0.56)
    for b, m in zip(rbars, rmeans):
        ax2.text(b.get_x() + b.get_width() / 2, m + 2.0, f"{m:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(rx)
    ax2.set_xticklabels([k[0].replace(" ", "\n") for k in ret_items], fontsize=8.2)
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("Pair-0 {0, 1} Retention (%)", fontsize=9.5, fontweight="bold")
    d_pl = _m_ci(d_m1, "dmcn_v2_plastic_l1_drift")[0]
    d_ab = _m_ci(d_m1, "dmcn_v2_ablate_owm_drift")[0]
    ax2.set_title(f"B. Pair-0 Retention & L1 Drift ({d_pl:.4f} vs {d_ab:.3f} -OWM)", fontsize=10.2, fontweight="bold")
    _style_ax(ax2)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_v2_1_m1_plastic_fmnist.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_v2_1_m1_plastic_fmnist.svg", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_v2_1_m1_plastic_fmnist.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2_m2_pong_rl() -> None:
    """Milestone M2 progression + full ablation & null controls on 16x16 Pixel Pong RL."""
    s_v1_dense = _load("results/dmcn_pdnc_general_v1/results.json")["summary"]
    s_v1_patch = _load("results/dmcn_v4_efficiency_and_patch_pdnc_v1/results.json")["summary"]
    s_m2_v2 = _load("results/dmcn_v2_m2_pong_rl_v2/results.json")["summary"]
    s_m2_v3 = _load("results/dmcn_v2_m2_pong_rl_v3/results.json")["summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.1), dpi=300, gridspec_kw={"width_ratios": [1.1, 1.35]})

    prog_labels = [
        "v1 Dense\nPDNC",
        "v1 4x4 Patch\nPDNC*",
        "v2 M2-v2\n(pre-fix)",
        "BP A2C\n(65.5k L1)",
        "DMCNv2 M2-v3\nStd (0 mask)",
        "DMCNv2 M2-v3\nPermuted",
    ]
    prog_vals = [
        _m_ci(s_v1_dense, "t2_pdnc_pixel_hit_rate"),
        _m_ci(s_v1_patch, "pong__patch_pdnc_hit"),
        _m_ci(s_m2_v2, "dmcn_v2_std_hit_rate"),
        _m_ci(s_m2_v3, "baseline_bp_a2c_std_hit_rate"),
        _m_ci(s_m2_v3, "dmcn_v2_std_hit_rate"),
        _m_ci(s_m2_v3, "dmcn_v2_perm_hit_rate"),
    ]
    prog_cols = ["#94A3B8", "#64748B", "#FCA5A5", "#10B981", "#2563EB", "#1D4ED8"]
    px = np.arange(len(prog_labels))
    bars1 = ax1.bar(
        px,
        [v[0] for v in prog_vals],
        yerr=[v[1] for v in prog_vals],
        capsize=4,
        color=prog_cols,
        edgecolor="#1F2937",
        linewidth=0.8,
        width=0.62,
    )
    for b, (m, ci, sd) in zip(bars1, prog_vals):
        ax1.text(b.get_x() + b.get_width() / 2, m + ci + 1.6, f"{m:.1f}%\n(SD {sd:.1f})", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(px)
    ax1.set_xticklabels(prog_labels, fontsize=8.0)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Held-Out Pong Hit Rate (%)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Raw 16x16 Pixel Pong Progression (n=20, *v1 used 2D mask)", fontsize=10.2, fontweight="bold")
    _style_ax(ax1)

    # Panel B: M2-v3 Ablations & Null Controls
    ctrl_items = [
        ("Intact\nDMCNv2", "dmcn_v2_std_hit_rate", "#2563EB"),
        ("-Weight\nMirror", "ablate_weight_mirror_hit_rate", "#60A5FA"),
        ("OOD\n(Fast+Narrow)", "dmcn_v2_ood_hit_rate", "#3B82F6"),
        ("-Elig.\nTraces", "ablate_eligibility_hit_rate", "#F59E0B"),
        ("Frozen\nLayer 1", "dmcn_v2_frozen_l1_hit_rate", "#FBBF24"),
        ("Null:\nBlind", "null_blind_hit_rate", "#9CA3AF"),
        ("Null:\nShuf Apical", "null_shuffle_apical_hit_rate", "#EF4444"),
        ("Null:\nShuf Rew", "null_shuffled_reward_hit_rate", "#D1D5DB"),
        ("Null:\nUntrained", "null_untrained_hit_rate", "#E5E7EB"),
    ]
    cx = np.arange(len(ctrl_items))
    cvals = [_m_ci(s_m2_v3, k[1]) for k in ctrl_items]
    ccols = [k[2] for k in ctrl_items]
    bars2 = ax2.bar(
        cx,
        [v[0] for v in cvals],
        yerr=[v[1] for v in cvals],
        capsize=3.5,
        color=ccols,
        edgecolor="#1F2937",
        linewidth=0.8,
        width=0.66,
    )
    for b, (m, ci, _) in zip(bars2, cvals):
        ax2.text(b.get_x() + b.get_width() / 2, m + ci + 1.6, f"{m:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(cx)
    ax2.set_xticklabels([k[0] for k in ctrl_items], fontsize=7.6)
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("Held-Out Pong Hit Rate (%)", fontsize=9.5, fontweight="bold")
    cos_m = _m_ci(s_m2_v3, "dmcn_v2_actor_align_cos")[0]
    ax2.set_title(f"B. M2-v3 Causal Ablations & Nulls (cos={cos_m:.4f}, 0 .backward())", fontsize=10.2, fontweight="bold")
    _style_ax(ax2)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_v2_2_m2_pong_rl.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_v2_2_m2_pong_rl.svg", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_v2_2_m2_pong_rl.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3_phase3_gauntlet() -> None:
    """Phase 3 Single-Config 6-Domain Gauntlet summary across 20 held-out seeds."""
    g = _load("results/dmcn_v2_phase3_gauntlet/results.json")["summary"]

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6), dpi=300)
    panels = [
        (
            axes[0, 0],
            "D1: 50x-Shock Delayed Split-MNIST [PASS]",
            "10-Class Accuracy (%)",
            [
                ("DMCNv2\n(1 Cfg)", "d1_dmcn_v2_acc", "#2563EB"),
                ("Pooled\nACIL+RMS", "d1_baseline_pooled_acil_rms_acc", "#10B981"),
                ("Static\nACIL+RMS", "d1_baseline_static_acil_rms_acc", "#F59E0B"),
                ("Null:\nShuffled", "d1_null_shuffled_acc", "#9CA3AF"),
            ],
            (0, 102),
        ),
        (
            axes[0, 1],
            "D2: 10-Task RGB Split-CIFAR-100 [PASS]",
            "100-Class Accuracy (%)",
            [
                ("DMCNv2\n(1 Cfg)", "d2_dmcn_v2_acc", "#2563EB"),
                ("Linear\nRLS", "d2_baseline_linear_rls_acc", "#10B981"),
                ("BP MLP\nAdam", "d2_baseline_bp_mlp_adam_acc", "#EF4444"),
                ("Null:\nShuffled", "d2_null_shuffled_acc", "#9CA3AF"),
            ],
            (0, 80),
        ),
        (
            axes[0, 2],
            "D3: Conflicting Dynamics (Lower NMSE Better) [PASS]",
            "Normalized MSE (NMSE)",
            [
                ("Lorenz\nDMCNv2", "d3a_lorenz_nmse", "#2563EB"),
                ("Lorenz\nPersist*", "d3a_baseline_persistence_nmse", "#10B981"),
                ("100x Shock\nDMCNv2", "d3b_shock100x_nmse", "#1D4ED8"),
                ("100x Shock\nBP MLP", "d3b_baseline_bp_mlp_nmse", "#EF4444"),
            ],
            (0, 0.28),
        ),
        (
            axes[1, 0],
            "D4: Zero-Shot Rule x Operand [FAIL <85%]",
            "Unseen Pair Accuracy (%)",
            [
                ("DMCNv2\n(1 Cfg)", "d4_dmcn_v2_unseen_acc", "#F59E0B"),
                ("BP MLP\nAdam", "d4_baseline_bp_mlp_adam_acc", "#10B981"),
                ("Linear\nRidge", "d4_baseline_linear_ridge_acc", "#6B7280"),
                ("Null:\nShuffled", "d4_null_shuffled_acc", "#9CA3AF"),
            ],
            (0, 112),
        ),
        (
            axes[1, 1],
            "D5: Raw 16x16 Pixel Pong RL [PASS]",
            "Held-Out Hit Rate (%)",
            [
                ("DMCNv2\nStd", "d5_dmcn_v2_std_hit_rate", "#2563EB"),
                ("DMCNv2\nPerm", "d5_dmcn_v2_perm_hit_rate", "#1D4ED8"),
                ("BP A2C\n(65.5k)", "d5_baseline_bp_a2c_hit_rate", "#10B981"),
                ("Null:\nShufRew", "d5_null_shuffled_reward_hit_rate", "#9CA3AF"),
            ],
            (0, 105),
        ),
        (
            axes[1, 2],
            "D6: Depth-3 24D Noisy XOR [FAIL ShufAp>60%]",
            "Test Accuracy (%)",
            [
                ("DMCNv2\nDepth-3", "d6_dmcn_v2_depth3_acc", "#2563EB"),
                ("BP MLP\nDepth-3", "d6_baseline_bp_depth3_acc", "#10B981"),
                ("Null:\nShufApical", "d6_null_shuffle_apical_acc", "#F59E0B"),
                ("Null:\nShuffled", "d6_null_shuffled_acc", "#9CA3AF"),
            ],
            (0, 110),
        ),
    ]

    for ax, title, ylabel, specs, ylim in panels:
        x = np.arange(len(specs))
        vals = [_m_ci(g, s[1]) for s in specs]
        bars = ax.bar(
            x,
            [v[0] for v in vals],
            yerr=[v[1] for v in vals],
            capsize=3.5,
            color=[s[2] for s in specs],
            edgecolor="#1F2937",
            linewidth=0.8,
            width=0.62,
        )
        fmt = "{:.4f}" if ylim[1] < 1.0 else "{:.1f}%"
        pad = 0.008 if ylim[1] < 1.0 else 1.8
        for b, (m, ci, _) in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, m + ci + pad, fmt.format(m), ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([s[0] for s in specs], fontsize=8.0)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=8.5, fontweight="bold")
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        _style_ax(ax)

    fig.suptitle(
        "Phase 3 Gauntlet: ONE Frozen UnifiedDMCNv2Config Across 6 Domains (n=20 Seeds, 0 .backward(), 0 2D Masks)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_v2_3_phase3_gauntlet.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_v2_3_phase3_gauntlet.svg", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_v2_3_phase3_gauntlet.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_fig0_architecture()
    make_fig1_m1_plastic_fmnist()
    make_fig2_m2_pong_rl()
    make_fig3_phase3_gauntlet()
    created = sorted(p.name for p in OUT_DIR.iterdir())
    print("Generated figures:", ", ".join(created))


if __name__ == "__main__":
    main()
