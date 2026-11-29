"""Unit, causality, mathematical reference, and ablation tests for DMCN/PDNC v2.

Verifies every Phase-1 invariant in `docs/v2/ARCHITECTURE_V2_PLAN.md`:
- Zero autograd / zero `.backward()` (`requires_grad == False` everywhere).
- Strict future-input causality (`atol=0.0, rtol=0.0`).
- Exact positive gain-shock invariance under dual-band causal conditioning.
- Analytical input Jacobian verified against independent central finite differences.
- Antithetic Weight Mirror alignment (`cos > 0.85`) with disjoint RNG (zero weight transport).
- Block-Diagonal OWM orthogonal projection + zero erosion of occupied subspaces + MESU floor.
- Checkpointed Gram-Cholesky equivalence to offline ridge regression across batch orders.
- Coordinate-free Correlation-Guided SET rewiring preserving exact synapse budget.
- Burst-gated Oja silence under zero apical surprise.
- Depth-3 local learning vs `shuffle_apical` null control on CPU & CUDA.
- Buffer-free `O(1)` TD(lambda) Actor-Critic episode execution.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from dmcn_v2 import (
    BlockOWMProjector,
    DMCNv2Ablation,
    UnifiedDMCNv2ActorCritic,
    UnifiedDMCNv2Config,
    UnifiedDMCNv2Network,
    UnifiedDendriticLayer,
)


def _available_devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def test_zero_autograd_and_no_trainable_parameters():
    """All weights and states must live in non-differentiable buffers (zero autograd)."""
    cfg = UnifiedDMCNv2Config(seed=11)
    net = UnifiedDMCNv2Network([8, 16, 8, 3], cfg, dtype=torch.float64)

    assert sum(1 for _ in net.parameters()) == 0
    for _, buf in net.named_buffers():
        assert not buf.requires_grad

    x = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    y = torch.randn(4, 3, dtype=torch.float64)
    out, mse = net.learn_step(x, y)
    assert out.grad_fn is None
    assert not out.requires_grad
    assert np.isfinite(mse)


def test_strict_future_causality():
    """Altering future inputs x[10:] must yield bit-identical outputs for all t < 10."""
    cfg = UnifiedDMCNv2Config(n_branches=2, n_spine_scales=3, seed=17)
    gen = torch.Generator().manual_seed(17)
    seq_a = torch.randn(20, 6, generator=gen, dtype=torch.float64)
    seq_b = seq_a.clone()
    seq_b[10:] = torch.randn(10, 6, generator=gen, dtype=torch.float64) * 10.0

    net_a = UnifiedDMCNv2Network([6, 10, 4], cfg, dtype=torch.float64)
    net_b = UnifiedDMCNv2Network([6, 10, 4], cfg, dtype=torch.float64)

    for t in range(10):
        ya = net_a(seq_a[t], dt=0.5).numpy()
        yb = net_b(seq_b[t], dt=0.5).numpy()
        np.testing.assert_allclose(ya, yb, atol=0.0, rtol=0.0)


def test_exact_positive_gain_shock_invariance():
    """Scaling a stream by 100x leaves contrast-normalized outputs invariant (ablate_scale_gate=True)."""
    cfg_inv = UnifiedDMCNv2Config(
        n_branches=2,
        n_spine_scales=3,
        eps_rms=1e-12,
        seed=23,
        ablation=DMCNv2Ablation(ablate_scale_gate=True),
    )
    cfg_raw = UnifiedDMCNv2Config(
        n_branches=2,
        n_spine_scales=3,
        eps_rms=1e-12,
        seed=23,
        ablation=DMCNv2Ablation(ablate_sensory_conditioning=True),
    )
    gen = torch.Generator().manual_seed(23)
    seq = torch.randn(15, 5, generator=gen, dtype=torch.float64) + 0.5
    seq_100x = seq * 100.0

    l_a = UnifiedDendriticLayer(5, 4, cfg_inv, dtype=torch.float64)
    l_b = UnifiedDendriticLayer(5, 4, cfg_inv, dtype=torch.float64)
    raw_a = UnifiedDendriticLayer(5, 4, cfg_raw, is_readout=True, linear_readout=True, dtype=torch.float64)
    raw_b = UnifiedDendriticLayer(5, 4, cfg_raw, is_readout=True, linear_readout=True, dtype=torch.float64)

    max_diff_inv = 0.0
    max_diff_raw = 0.0
    for t in range(15):
        ya = l_a(seq[t])
        yb = l_b(seq_100x[t])
        max_diff_inv = max(max_diff_inv, float((ya - yb).abs().max().item()))

        ra = raw_a(seq[t])
        rb = raw_b(seq_100x[t])
        max_diff_raw = max(max_diff_raw, float((ra - rb).abs().max().item()))

    assert max_diff_inv < 1e-6
    assert max_diff_raw > 10.0


def test_analytical_input_jacobian_matches_finite_differences():
    """Verify diagnostic `effective_input_jacobian` against independent central finite differences."""
    cfg = UnifiedDMCNv2Config(
        n_branches=4,
        n_spine_scales=2,
        gamma_mul=0.6,
        dcaap_mix=0.35,
        lateral_strength=0.0,
        seed=31,
        ablation=DMCNv2Ablation(ablate_sensory_conditioning=True),
    )
    layer = UnifiedDendriticLayer(6, 5, cfg, is_readout=False, dtype=torch.float64)
    # Give non-zero biases so resting derivatives are nontrivial
    layer.W[:, layer.idx_bias] = torch.linspace(-0.4, 0.4, layer.n_rows, dtype=torch.float64)

    j_ana = layer.effective_input_jacobian().numpy()
    eps = 1e-6
    j_num = np.zeros_like(j_ana)
    for j in range(6):
        dx = torch.zeros(2, 6, dtype=torch.float64)
        dx[0, j] = eps
        dx[1, j] = -eps
        out = layer(dx, stateless_eval=True).numpy()
        j_num[:, j] = (out[0] - out[1]) / (2.0 * eps)

    np.testing.assert_allclose(j_ana, j_num, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("device", _available_devices())
def test_antithetic_weight_mirror_aligns_without_weight_transport(device: str):
    """Weight Mirroring aligns disjoint-RNG `B_fb` to forward `J^T` (`cos > 0.85`) without reading `W`."""
    cfg = UnifiedDMCNv2Config(n_branches=2, n_spine_scales=2, eta_wm=0.08, seed=41)
    net = UnifiedDMCNv2Network([12, 16, 8, 4], cfg, device=device, dtype=torch.float32)

    init_cos = [layer.alignment_cosine() for layer in net.layers]
    # Disjoint RNG initialization should start unaligned
    assert max(abs(c) for c in init_cos) < 0.45

    after_cos = net.warmup_weight_mirrors(n_steps=80, batch_probes=48, probe_std=0.5)
    for c in after_cos:
        assert c > 0.85

    # Ablation check: ablate_weight_mirror must keep B_fb unchanged
    cfg_abl = UnifiedDMCNv2Config(
        n_branches=2,
        n_spine_scales=2,
        eta_wm=0.08,
        seed=41,
        ablation=DMCNv2Ablation(ablate_weight_mirror=True),
    )
    net_abl = UnifiedDMCNv2Network([12, 16, 8, 4], cfg_abl, device=device, dtype=torch.float32)
    b_before = [layer.B_fb.clone() for layer in net_abl.layers]
    net_abl.warmup_weight_mirrors(n_steps=20)
    for layer, b0 in zip(net_abl.layers, b_before):
        torch.testing.assert_close(layer.B_fb, b0)


def test_block_owm_orthogonal_protection_and_zero_subspace_erosion():
    """Block-OWM protects occupied task subspaces and null-space decay causes near-zero old-task drift."""
    d_psi = 32
    proj = BlockOWMProjector(d_psi=d_psi, n_blocks=4, ridge=0.01, mesu_floor=0.0, dtype=torch.float64)

    # Create two orthogonal subspaces within each 8D block
    x_old = torch.zeros(16, d_psi, dtype=torch.float64)
    x_new = torch.zeros(16, d_psi, dtype=torch.float64)
    gen = torch.Generator().manual_seed(53)
    for blk in range(4):
        s = blk * 8
        x_old[:, s : s + 4] = torch.randn(16, 4, generator=gen, dtype=torch.float64) * 3.0
        x_new[:, s + 4 : s + 8] = torch.randn(16, 4, generator=gen, dtype=torch.float64) * 3.0

    proj.update(x_old)

    grad = torch.randn(6, d_psi, generator=gen, dtype=torch.float64)
    g_proj = proj.project(grad)

    old_leak = float((g_proj @ x_old.T).abs().mean().item())
    new_pass = float((g_proj @ x_new.T).abs().mean().item())
    assert old_leak < 0.02 * new_pass

    # Verify null-space-only weight decay inside UnifiedDendriticLayer preserves old-subspace outputs
    cfg = UnifiedDMCNv2Config(
        n_branches=2,
        n_spine_scales=0,
        owm_blocks=2,
        owm_ridge=0.01,
        mesu_floor=0.0,
        lambda_kp=0.2,
        eta=0.1,
        seed=53,
        ablation=DMCNv2Ablation(ablate_sensory_conditioning=True, ablate_scale_gate=True),
    )
    layer = UnifiedDendriticLayer(8, 4, cfg, is_readout=True, linear_readout=True, dtype=torch.float64)
    x_task0 = torch.zeros(24, 8, dtype=torch.float64)
    x_task0[:, :4] = torch.randn(24, 4, generator=gen, dtype=torch.float64) * 2.0

    y_before = layer(x_task0, stateless_eval=False)
    # Absorb task0 subspace into projector
    assert layer._last_psi is not None
    layer.projector.update(layer._last_psi)

    # Apply 25 zero-error steps (pure null-space weight decay)
    zeros_err = torch.zeros_like(y_before)
    for _ in range(25):
        layer(x_task0, stateless_eval=False)
        layer.learn_local(zeros_err, update_projector=False)

    y_after = layer(x_task0, stateless_eval=True)
    rel_drift = float((y_after - y_before).norm().item() / (y_before.norm().item() + 1e-12))
    assert rel_drift < 0.01

    # Verify MESU floor maintains minimum projection eigenvalue >= mesu_floor
    proj_mesu = BlockOWMProjector(d_psi=16, n_blocks=2, ridge=0.001, mesu_floor=0.05, dtype=torch.float64)
    proj_mesu.update(torch.randn(100, 16, generator=gen, dtype=torch.float64) * 5.0)
    eye_proj = proj_mesu.project(torch.eye(16, dtype=torch.float64))
    min_eig = float(torch.linalg.eigvalsh(0.5 * (eye_proj + eye_proj.T)).min().item())
    assert min_eig >= 0.049


def test_checkpointed_gram_cholesky_matches_exact_ridge_reference():
    """Checkpointed Gram-Cholesky readout must match exact offline FP64 ridge regression across batch orders."""
    ridge = 2.5
    cfg = UnifiedDMCNv2Config(
        n_branches=2,
        n_spine_scales=0,
        owm_ridge=ridge,
        use_gram_cholesky_readout=True,
        seed=61,
        ablation=DMCNv2Ablation(ablate_sensory_conditioning=True, ablate_scale_gate=True),
    )
    gen = torch.Generator().manual_seed(61)
    xs = torch.randn(60, 8, generator=gen, dtype=torch.float64)
    w_true = torch.randn(8, 3, generator=gen, dtype=torch.float64)
    ys = xs @ w_true + 0.05 * torch.randn(60, 3, generator=gen, dtype=torch.float64)

    # Stream in unequal batch sizes through single-layer linear readout
    net = UnifiedDMCNv2Network([8, 3], cfg, dtype=torch.float64)
    splits = [0, 7, 23, 41, 60]
    psi_all = []
    for a, b in zip(splits[:-1], splits[1:]):
        net.learn_step(xs[a:b], ys[a:b])
        assert net.layers[0]._last_psi is not None
        psi_all.append(net.layers[0]._last_psi.clone())
    net.solve_readout_gram()

    # Independent offline ridge reference
    psi_cat = torch.cat(psi_all, dim=0)
    d_psi = psi_cat.shape[1]
    w_ref = torch.linalg.solve(
        psi_cat.T @ psi_cat + ridge * torch.eye(d_psi, dtype=torch.float64),
        psi_cat.T @ ys,
    ).T

    torch.testing.assert_close(net.layers[0].W, w_ref, atol=1e-5, rtol=1e-5)


def test_coordinate_free_sparse_set_rewiring():
    """Correlation-Guided SET preserves exact fan-in and recruits high-correlation inactive synapses."""
    cfg = UnifiedDMCNv2Config(
        n_branches=2,
        n_spine_scales=0,
        connectivity_density=0.25,
        sparse_threshold=32,
        rewire_interval=5,
        rewire_fraction=0.20,
        seed=71,
        ablation=DMCNv2Ablation(ablate_sensory_conditioning=True),
    )
    layer = UnifiedDendriticLayer(40, 4, cfg, dtype=torch.float64)
    assert layer.topology.is_sparse
    init_count = layer.topology.active_synapse_count()
    init_mask = layer.topology.mask.clone()

    # Drive strong correlation on currently inactive columns by placing large amplitude there
    gen = torch.Generator().manual_seed(71)
    for _ in range(10):
        x = torch.randn(8, 40, generator=gen, dtype=torch.float64)
        x[:, :4] *= 25.0  # salient dimensions
        _ = layer(x)
        err = torch.ones(8, 4, dtype=torch.float64)
        layer.learn_local(err)

    assert layer.topology.rewire_events == 2
    assert layer.topology.active_synapse_count() == init_count
    assert not torch.equal(layer.topology.mask, init_mask)
    # Weights must strictly vanish where mask == 0
    zero_mask_max = float((layer.W * (1.0 - layer.topology.mask)).abs().max().item())
    assert zero_mask_max == 0.0

    # Ablation check: ablate_rewiring keeps mask frozen
    cfg_no_rw = UnifiedDMCNv2Config(
        n_branches=2,
        n_spine_scales=0,
        connectivity_density=0.25,
        sparse_threshold=32,
        rewire_interval=5,
        rewire_fraction=0.20,
        seed=71,
        ablation=DMCNv2Ablation(ablate_sensory_conditioning=True, ablate_rewiring=True),
    )
    layer_no_rw = UnifiedDendriticLayer(40, 4, cfg_no_rw, dtype=torch.float64)
    mask0 = layer_no_rw.topology.mask.clone()
    for _ in range(10):
        x = torch.randn(8, 40, generator=gen, dtype=torch.float64)
        layer_no_rw(x)
        layer_no_rw.learn_local(torch.ones(8, 4, dtype=torch.float64))
    assert layer_no_rw.topology.rewire_events == 0
    torch.testing.assert_close(layer_no_rw.topology.mask, mask0)


def test_burst_gated_oja_silent_when_apical_zero():
    """Zero apical surprise must produce zero Burst-Gated Oja drift (prevents distractor capture)."""
    cfg = UnifiedDMCNv2Config(
        n_branches=2,
        n_spine_scales=0,
        eta_oja=0.5,
        lambda_kp=0.0,
        seed=79,
    )
    layer = UnifiedDendriticLayer(8, 4, cfg, dtype=torch.float64)
    w_before = layer.W.clone()

    gen = torch.Generator().manual_seed(79)
    for _ in range(20):
        x = torch.randn(4, 8, generator=gen, dtype=torch.float64) * 10.0
        layer(x)
        layer.learn_local(torch.zeros(4, 4, dtype=torch.float64), update_projector=False)

    torch.testing.assert_close(layer.W, w_before, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("device", _available_devices())
def test_depth3_gradient_free_learning_vs_shuffle_apical_null(device: str):
    """Depth-3 `UnifiedDMCNv2Network` reduces nonlinear regression MSE and outperforms `shuffle_apical`."""
    gen = torch.Generator().manual_seed(89)
    xs = torch.randn(256, 8, generator=gen, dtype=torch.float32)
    # Smooth nonlinear target with multiplicative interaction
    y0 = torch.sin(xs[:, 0] + xs[:, 1]) + 0.5 * xs[:, 2] * xs[:, 3]
    y1 = torch.cos(xs[:, 4] - xs[:, 5]) - 0.5 * xs[:, 6] * xs[:, 7]
    ys = torch.stack([y0, y1], dim=1)

    xs_dev = xs.to(device)
    ys_dev = ys.to(device)

    cfg_intact = UnifiedDMCNv2Config(
        n_branches=2,
        n_spine_scales=0,
        eta=0.04,
        eta_fb=0.04,
        owm_ridge=10.0,
        mesu_floor=0.2,
        lambda_kp=0.002,
        seed=89,
        ablation=DMCNv2Ablation(ablate_sensory_conditioning=True),
    )
    cfg_shuf = UnifiedDMCNv2Config(
        n_branches=2,
        n_spine_scales=0,
        eta=0.04,
        eta_fb=0.04,
        owm_ridge=10.0,
        mesu_floor=0.2,
        lambda_kp=0.002,
        seed=89,
        ablation=DMCNv2Ablation(ablate_sensory_conditioning=True, shuffle_apical=True),
    )

    net_intact = UnifiedDMCNv2Network([8, 24, 16, 2], cfg_intact, device=device)
    net_shuf = UnifiedDMCNv2Network([8, 24, 16, 2], cfg_shuf, device=device)
    net_intact.warmup_weight_mirrors(n_steps=40)
    net_shuf.warmup_weight_mirrors(n_steps=40)

    init_mse = float(((net_intact(xs_dev, stateless_eval=True) - ys_dev) ** 2).mean().item())
    for _ in range(30):
        for i in range(0, 256, 32):
            net_intact.learn_step(xs_dev[i : i + 32], ys_dev[i : i + 32])
            net_shuf.learn_step(xs_dev[i : i + 32], ys_dev[i : i + 32])

    final_mse = float(((net_intact(xs_dev, stateless_eval=True) - ys_dev) ** 2).mean().item())
    shuf_mse = float(((net_shuf(xs_dev, stateless_eval=True) - ys_dev) ** 2).mean().item())
    assert final_mse < 0.5 * init_mse
    assert final_mse < 0.8 * shuf_mse


def test_actor_critic_o1_state_and_td_eligibility():
    """Actor-Critic runs buffer-free episodes with constant memory and updates weights on TD RPE."""
    cfg = UnifiedDMCNv2Config(n_branches=2, n_spine_scales=2, eta=0.03, seed=97)
    ac = UnifiedDMCNv2ActorCritic(d_obs=6, hidden_dims=[12, 8], n_actions=3, cfg=cfg, dtype=torch.float64)
    cosines = ac.warmup_weight_mirrors(n_steps=50)
    assert all(c > 0.75 for c in cosines)

    w0_enc = ac.encoder[0].W.clone()
    w0_act = ac.actor.W.clone()
    buf_bytes_start = sum(b.numel() * b.element_size() for b in ac.buffers())

    gen = torch.Generator().manual_seed(97)
    ac.reset_episode()
    for step in range(25):
        obs = torch.randn(6, generator=gen, dtype=torch.float64)
        act, val = ac.select_action(obs, greedy=False)
        assert 0 <= act < 3
        assert np.isfinite(val)
        done = step == 24
        next_obs = torch.randn(6, generator=gen, dtype=torch.float64)
        v_next = 0.0 if done else ac.value_only(next_obs)
        r = 1.0 if done else 0.0
        ac.apply_td_update(val, r, v_next, done=done)

    buf_bytes_end = sum(b.numel() * b.element_size() for b in ac.buffers())
    assert buf_bytes_end == buf_bytes_start
    assert float((ac.encoder[0].W - w0_enc).abs().max().item()) > 0.0
    assert float((ac.actor.W - w0_act).abs().max().item()) > 0.0


def test_batched_3d_sequence_matches_step_by_step_exact_parity():
    """3D batched sequence forward `(B, T, d_in)` must match step-by-step `(d_in,)` forward identically."""
    cfg = UnifiedDMCNv2Config(n_branches=2, n_spine_scales=3, seed=103)
    layer_seq = UnifiedDendriticLayer(5, 4, cfg, dtype=torch.float64)
    layer_step = UnifiedDendriticLayer(5, 4, cfg, dtype=torch.float64)

    gen = torch.Generator().manual_seed(103)
    seqs = torch.randn(3, 8, 5, generator=gen, dtype=torch.float64) * 2.5

    y_batch = layer_seq(seqs, dt=1.0, stateless_eval=True)
    y_steps = []
    for b in range(3):
        layer_step.reset_temporal_state()
        yb = None
        for t in range(8):
            yb = layer_step(seqs[b, t], dt=1.0, stateless_eval=False)
        assert yb is not None
        y_steps.append(yb)
    y_ref = torch.stack(y_steps, dim=0)
    torch.testing.assert_close(y_batch, y_ref, atol=1e-10, rtol=1e-10)

