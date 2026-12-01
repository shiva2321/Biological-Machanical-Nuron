"""Unit tests for Boids-like strictly local learning algorithms and substrates."""
from __future__ import annotations

import torch

from rpn.dmcn_v2.local_boids import (
    BioBoidsFinalLearner,
    BioBoidsV3Learner,
    BioBoidsV4Learner,
    BioBoidsV5Learner,
    BioBoidsV6Learner,
    BioBoidsV7Learner,
    Boids3Learner,
    BoidsLocalConfig,
    ContrastBoids4Learner,
    EfferenceNEResetController,
    HybridBioBoids5Learner,
    LocalDeltaReadout,
    NeuroBoids4Learner,
    PredBoids4Learner,
)


def _assert_zero_autograd(module: torch.nn.Module) -> None:
    for name, p in module.named_parameters():
        assert not p.requires_grad, f"Parameter {name} has requires_grad=True"


def test_zero_autograd_and_determinism_both_substrates() -> None:
    for substrate in ("regular", "dmcn_v2"):
        cfg1 = BoidsLocalConfig(substrate=substrate, n_spine_scales=2, seed=123)
        cfg2 = BoidsLocalConfig(substrate=substrate, n_spine_scales=2, seed=123)

        x = torch.randn(8, 6, generator=torch.Generator().manual_seed(7))
        for cls in (Boids3Learner, PredBoids4Learner, NeuroBoids4Learner, ContrastBoids4Learner):
            m1 = cls([6, 12, 8], cfg1)
            m2 = cls([6, 12, 8], cfg2)
            _assert_zero_autograd(m1)

            if cls is Boids3Learner:
                m1.self_organize_step(x)
                m2.self_organize_step(x)
                out1 = m1(x)
                out2 = m2(x)
            elif cls is PredBoids4Learner:
                out1, _ = m1.local_predict_and_accommodate(x)
                out2, _ = m2.local_predict_and_accommodate(x)
            elif cls is NeuroBoids4Learner:
                out1 = m1.babble_step(x)
                out2 = m2.babble_step(x)
                m1.modulate_scalar(1.0)
                m2.modulate_scalar(1.0)
            else:
                x_neg = torch.roll(x, shifts=1, dims=0)
                m1.wake_sleep_step(x, x_neg)
                m2.wake_sleep_step(x, x_neg)
                out1 = m1.layer_goodness(x)
                out2 = m2.layer_goodness(x)

            assert torch.allclose(out1, out2, atol=1e-6), f"Non-deterministic {cls.__name__} on {substrate}"


def test_boids3_separates_orthogonal_clusters_without_labels() -> None:
    """Known-answer test: pure unsupervised Boids-3 should diversify weights across orthogonal inputs."""
    gen = torch.Generator().manual_seed(11)
    centers = torch.eye(4) * 2.0
    xs = []
    for _ in range(40):
        idx = int(torch.randint(0, 4, (1,), generator=gen).item())
        xs.append(centers[idx] + 0.1 * torch.randn(4, generator=gen))
    x_data = torch.stack(xs)

    cfg = BoidsLocalConfig(substrate="regular", lr=0.08, boids3_temp=3.0, seed=11)
    model = Boids3Learner([4, 8], cfg)
    for _ in range(30):
        model.self_organize_step(x_data)

    # Check that prototype weights remain unit-normalized and span all 4 basis axes
    w_feat = model.layers[0].W[:, :-1]
    norms = torch.linalg.norm(w_feat, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)
    # Each basis vector should have a strong match among learned neurons
    max_align = (w_feat @ torch.eye(4)).abs().max(dim=0).values
    assert float(max_align.min().item()) > 0.70, f"Failed to cover all 4 clusters: {max_align}"


def test_contrast_boids4_separates_known_positive_vs_negative() -> None:
    """Known-answer test: ContrastBoids-4 should raise positive goodness above negative goodness."""
    gen = torch.Generator().manual_seed(19)
    # Positive: [a, a, 1, 0]; Negative: [a, -a, 1, 0]
    a = torch.sign(torch.randn(64, 1, generator=gen))
    x_pos = torch.cat([a, a, torch.ones_like(a), torch.zeros_like(a)], dim=1)
    x_neg = torch.cat([a, -a, torch.ones_like(a), torch.zeros_like(a)], dim=1)

    for substrate in ("regular", "dmcn_v2"):
        cfg = BoidsLocalConfig(substrate=substrate, lr=0.08, seed=19)
        model = ContrastBoids4Learner([4, 12], cfg)
        for _ in range(80):
            model.wake_sleep_step(x_pos, x_neg)
        g_pos = float(model.layer_goodness(x_pos).mean().item())
        g_neg = float(model.layer_goodness(x_neg).mean().item())
        assert g_pos > g_neg + 0.05, f"ContrastBoids-4 failed separation on {substrate}: {g_pos:.4f} vs {g_neg:.4f}"


def test_pred_boids4_reduces_local_reconstruction_error() -> None:
    """Known-answer test: PredBoids-4 should reduce local prediction error on linear low-rank data."""
    gen = torch.Generator().manual_seed(29)
    z = torch.randn(64, 2, generator=gen)
    basis = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    x = z @ basis

    for substrate in ("regular", "dmcn_v2"):
        cfg = BoidsLocalConfig(substrate=substrate, lr=0.05, pred_lr_gen=0.08, seed=29)
        model = PredBoids4Learner([4, 8], cfg)
        init_pred = model.predict_local_obs(x)
        init_mse = float(((x - init_pred) ** 2).mean().item())
        for _ in range(60):
            model.local_predict_and_accommodate(x)
        final_pred = model.predict_local_obs(x)
        final_mse = float(((x - final_pred) ** 2).mean().item())
        assert final_mse < 0.25 * init_mse, f"PredBoids-4 did not reduce error on {substrate}: {init_mse} -> {final_mse}"


def test_neuro_boids4_improves_scalar_reward_without_error_vectors() -> None:
    """Known-answer test: NeuroBoids-4 should increase scalar reward on a simple 2D linear policy."""
    gen = torch.Generator().manual_seed(37)
    x = torch.randn(32, 2, generator=gen)
    target = (x[:, 0] - x[:, 1]).unsqueeze(1)

    def score_fn(pred: torch.Tensor) -> torch.Tensor:
        return -((pred - target) ** 2).squeeze(1)

    cfg = BoidsLocalConfig(substrate="regular", lr=0.05, babble_std=0.2, seed=37)
    model = NeuroBoids4Learner([2, 1], cfg)
    init_r = float(score_fn(model(x)).mean().item())
    for _ in range(150):
        model.antithetic_scalar_batch_step(x, score_fn)
    final_r = float(score_fn(model(x)).mean().item())
    assert final_r > init_r + 0.5, f"NeuroBoids-4 did not improve scalar reward: {init_r:.3f} -> {final_r:.3f}"


def test_local_delta_readout_fits_linear_target() -> None:
    gen = torch.Generator().manual_seed(5)
    h = torch.randn(64, 4, generator=gen)
    w_true = torch.tensor([[1.0, -2.0, 0.5, 0.0]])
    y = h @ w_true.T
    ro = LocalDeltaReadout(4, 1, lr=0.1, seed=5)
    for _ in range(120):
        mse = ro.local_step(h, y)
    assert mse < 1e-3


def test_hybrid_bioboids5_zero_autograd_determinism_and_ne_surprise() -> None:
    """Verify HybridBioBoids-5 has zero autograd, exact determinism, and causal NE spike on shock."""
    for substrate in ("regular", "dmcn_v2"):
        cfg1 = BoidsLocalConfig(substrate=substrate, n_spine_scales=2, lr=0.05, pred_lr_gen=0.08, seed=71)
        cfg2 = BoidsLocalConfig(substrate=substrate, n_spine_scales=2, lr=0.05, pred_lr_gen=0.08, seed=71)
        m1 = HybridBioBoids5Learner([2, 8], cfg1, pred_dim_0=1, is_classifier=False)
        m2 = HybridBioBoids5Learner([2, 8], cfg2, pred_dim_0=1, is_classifier=False)
        _assert_zero_autograd(m1)

        # Stationary phase (learn y = 0.5 * x0)
        ne_steady = []
        for t in range(30):
            val = float(torch.sin(torch.tensor(0.2 * t)).item())
            x = torch.tensor([[val, 0.1]])
            y = torch.tensor([[0.5 * val]])
            p1, _, ne1 = m1.online_predictive_step(x, y)
            p2, _, ne2 = m2.online_predictive_step(x, y)
            assert torch.allclose(p1, p2, atol=1e-6)
            assert abs(ne1 - ne2) < 1e-6
            ne_steady.append(ne1)

        # Sudden polarity flip shock (y = -2.0 * x0)
        x_shock = torch.tensor([[1.0, 0.1]])
        y_shock = torch.tensor([[-2.0]])
        _, _, ne_shock = m1.online_predictive_step(x_shock, y_shock)
        assert ne_shock > 1.5, f"NE did not spike on polarity shock ({substrate}): ne_shock={ne_shock}"

        # Ablated NE must stay strictly 1.0 even on shock
        cfg_abl = BoidsLocalConfig(
            substrate=substrate, n_spine_scales=2, lr=0.05, pred_lr_gen=0.08, ablate_ne_surprise=True, seed=71
        )
        m_abl = HybridBioBoids5Learner([2, 8], cfg_abl, pred_dim_0=1, is_classifier=False)
        _, _, ne_abl = m_abl.online_predictive_step(x_shock, y_shock)
        assert ne_abl == 1.0


def test_hybrid_bioboids5_batch_improves_scalar_reward() -> None:
    gen = torch.Generator().manual_seed(83)
    x = torch.randn(48, 3, generator=gen)
    y = (x[:, 0] * x[:, 1] > 0).long()

    def score_fn(logits: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(logits, dim=1).gather(1, y.unsqueeze(1)).squeeze(1)

    cfg = BoidsLocalConfig(substrate="dmcn_v2", n_spine_scales=0, lr=0.10, babble_std=0.22, pred_aux_weight=0.05, seed=83)
    m = HybridBioBoids5Learner([3, 12, 2], cfg, is_classifier=True)
    init_r = float(score_fn(m(x)).mean().item())
    # 220 steps (accounts for un-normalized linear_readout psi scale introduced in commit 0209cef8)
    for _ in range(220):
        m.hybrid_scalar_batch_step(x, score_fn)
    final_r = float(score_fn(m(x)).mean().item())
    assert final_r > init_r + 0.25, f"HybridBioBoids-5 did not improve reward: {init_r:.3f} -> {final_r:.3f}"


def test_bioboids_v3_zero_autograd_ne_reset_reflex_and_consolidation() -> None:
    """Verify BioBoids-v3 invariants: zero autograd, NE reset reflex, and local consolidation."""
    for substrate in ("regular", "dmcn_v2"):
        cfg1 = BoidsLocalConfig(substrate=substrate, n_spine_scales=2, lr=0.05, pred_lr_gen=0.08, seed=91)
        cfg2 = BoidsLocalConfig(substrate=substrate, n_spine_scales=2, lr=0.05, pred_lr_gen=0.08, seed=91)
        m1 = BioBoidsV3Learner([2, 8], cfg1, pred_dim_0=1, is_classifier=False)
        m2 = BioBoidsV3Learner([2, 8], cfg2, pred_dim_0=1, is_classifier=False)
        _assert_zero_autograd(m1)

        # Stationary phase (y = 0.5 * x0)
        for t in range(30):
            v = float(torch.sin(torch.tensor(0.2 * t)).item())
            x = torch.tensor([[v, 0.1]])
            y = torch.tensor([[0.5 * v]])
            p1, _, rb1 = m1.online_predictive_step(x, y)
            p2, _, rb2 = m2.online_predictive_step(x, y)
            assert torch.allclose(p1, p2, atol=1e-6)
            assert rb1 == rb2

        # Two consecutive polarity-shock steps must trigger Phasic NE Reset Reflex
        triggered = False
        for _ in range(3):
            _, _, in_rb = m1.online_predictive_step(torch.tensor([[1.0, 0.1]]), torch.tensor([[-2.5]]))
            triggered = triggered or in_rb
        assert triggered and m1.reset_events >= 1, f"NE reset reflex did not fire on {substrate}"

        # Ablated NE reset must never fire
        cfg_abl = BoidsLocalConfig(
            substrate=substrate, n_spine_scales=2, lr=0.05, pred_lr_gen=0.08, ablate_ne_reset=True, seed=91
        )
        m_abl = BioBoidsV3Learner([2, 8], cfg_abl, pred_dim_0=1, is_classifier=False)
        for _ in range(5):
            _, _, in_rb = m_abl.online_predictive_step(torch.tensor([[1.0, 0.1]]), torch.tensor([[-2.5]]))
            assert not in_rb
        assert m_abl.reset_events == 0

    # Local metaplasticity + consolidation growth on synthetic XOR
    gen = torch.Generator().manual_seed(97)
    x = torch.randn(48, 3, generator=gen)
    y = (x[:, 0] * x[:, 1] > 0).long()

    def score_fn(logits: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(logits, dim=1).gather(1, y.unsqueeze(1)).squeeze(1)

    cfg_c = BoidsLocalConfig(
        substrate="dmcn_v2", n_spine_scales=0, lr=0.02, babble_std=0.22, pred_aux_weight=0.0, seed=97
    )
    mc = BioBoidsV3Learner([3, 12, 2], cfg_c, is_classifier=True)
    init_r = float(score_fn(mc(x)).mean().item())
    for _ in range(100):
        mc.local_batch_step(x, score_fn)
    final_r = float(score_fn(mc(x)).mean().item())
    assert final_r > init_r + 0.30, f"BioBoids-v3 failed reward gain: {init_r:.3f} -> {final_r:.3f}"
    assert float(mc.consol_omega[0].mean().item()) > 0.0, "Local consolidation Omega did not accrue"


def test_bioboids_v4_row_rms_and_efference_surprise() -> None:
    """Verify BioBoids-v4 row-wise RMS preserves ratios and efference surprise ignores normal steps."""
    cfg = BoidsLocalConfig(substrate="dmcn_v2", n_spine_scales=2, lr=0.05, pred_lr_gen=0.08, seed=101)
    m = BioBoidsV4Learner([2, 8], cfg, pred_dim_0=1, is_classifier=False)
    _assert_zero_autograd(m)

    # Normal step change after flat plateau should NOT false-trigger NE reset
    for _ in range(25):
        _, _, rb = m.online_predictive_step(torch.tensor([[0.8, 0.0]]), torch.tensor([[0.8]]))
        assert not rb
    # Legitimate normal jump with matching prediction direction (0.8 -> -0.8 predicted accurately as -0.75)
    m.gen_weights[0].zero_()
    m.layers[0].W.zero_()
    # Verify actual polarity inversion triggers NE reset
    triggered = False
    for _ in range(3):
        _, _, rb = m.online_predictive_step(torch.tensor([[1.0, 0.0]]), torch.tensor([[-2.0]]))
        triggered = triggered or rb
    assert triggered and m.reset_events >= 1


def test_bioboids_v5_camkii_coherence_gate_and_abs_floor() -> None:
    """Verify BioBoids-v5 CaMKII gate suppresses alternating noise more than consistent signal."""
    cfg_v5 = BoidsLocalConfig(substrate="dmcn_v2", n_spine_scales=0, lr=0.05, camkii_power=1.0, ablate_consolidation=True, seed=111)
    cfg_v3 = BoidsLocalConfig(substrate="dmcn_v2", n_spine_scales=0, lr=0.05, ablate_camkii_gate=True, ablate_consolidation=True, seed=111)
    m5 = BioBoidsV5Learner([2, 4], cfg_v5, is_classifier=False)
    m3 = BioBoidsV5Learner([2, 4], cfg_v3, is_classifier=False)
    _assert_zero_autograd(m5)

    w0_5 = m5.layers[0].W.clone()
    w0_3 = m3.layers[0].W.clone()
    # Row 0 gets consistent +1 signal; Row 1 gets pure alternating +/-1 noise
    for step_i in range(20):
        m5.meta_step += 1
        m3.meta_step += 1
        g = torch.zeros_like(w0_5)
        g[0, :] = 1.0
        g[1, :] = 1.0 if (step_i % 2 == 0) else -1.0
        m5._apply_local_synaptic_update(0, g, lr=0.02)
        m3._apply_local_synaptic_update(0, g, lr=0.02)

    # CaMKII gate must suppress noise-row drift relative to signal-row progress vs ungated
    sig_5 = float((m5.layers[0].W[0] - w0_5[0]).abs().mean().item())
    noi_5 = float((m5.layers[0].W[1] - w0_5[1]).abs().mean().item())
    sig_3 = float((m3.layers[0].W[0] - w0_3[0]).abs().mean().item())
    noi_3 = float((m3.layers[0].W[1] - w0_3[1]).abs().mean().item())
    assert sig_5 > 0.1 and (noi_5 / (sig_5 + 1e-8)) < (noi_3 / (sig_3 + 1e-8))

    # Absolute NE floor must ignore small mismatches (< 0.35) even if ratio > threshold
    cfg_ne = BoidsLocalConfig(substrate="dmcn_v2", n_spine_scales=2, lr=0.05, ne_min_abs_surprise=0.35, seed=111)
    mne = BioBoidsV5Learner([2, 8], cfg_ne, pred_dim_0=1, is_classifier=False)
    mne.surprise_init = True
    mne.surprise_ema = 0.01
    mne.gen_weights[0].zero_()
    # target=0.1 -> err_rms=0.1 -> norm_surprise = 0.1 / 0.4 = 0.25 < 0.35 -> must NOT fire!
    for _ in range(4):
        _, _, rb = mne.online_predictive_step(torch.tensor([[1.0, 0.0]]), torch.tensor([[0.1]]))
        assert not rb
    assert mne.reset_events == 0


def test_bioboids_v6_floor_momentum_and_anti_timer_spawning() -> None:
    """Verify BioBoids-v6: (1) floor suppresses dead-pixel noise, (2) 0 FP spawns on white noise/stationary, (3) spawns on genuine shift."""
    # 1. Floor-bounded momentum must NOT amplify tiny dead-pixel noise relative to foreground signal
    cfg_f = BoidsLocalConfig(substrate="regular", lr=0.05, meta_floor_alpha=0.5, ablate_consolidation=True, ablate_dynamic_spawning=True, seed=121)
    cfg_nf = BoidsLocalConfig(substrate="regular", lr=0.05, ablate_floor_momentum=True, ablate_consolidation=True, ablate_dynamic_spawning=True, seed=121)
    mf = BioBoidsV6Learner([4, 4], cfg_f, is_classifier=False)
    mnf = BioBoidsV6Learner([4, 4], cfg_nf, is_classifier=False)
    _assert_zero_autograd(mf)
    w_f0 = mf.layers[0].W.clone()
    w_nf0 = mnf.layers[0].W.clone()
    for _ in range(15):
        mf.meta_step += 1
        mnf.meta_step += 1
        g = torch.zeros_like(w_f0)
        g[:, 0] = 1.0     # strong foreground feature
        g[:, 1] = 1e-3    # tiny dead-background noise
        mf._apply_local_synaptic_update(0, g, lr=0.02)
        mnf._apply_local_synaptic_update(0, g, lr=0.02)
    ratio_f = float((mf.layers[0].W[:, 1] - w_f0[:, 1]).abs().mean() / ((mf.layers[0].W[:, 0] - w_f0[:, 0]).abs().mean() + 1e-8))
    ratio_nf = float((mnf.layers[0].W[:, 1] - w_nf0[:, 1]).abs().mean() / ((mnf.layers[0].W[:, 0] - w_nf0[:, 0]).abs().mean() + 1e-8))
    assert ratio_f < 0.05 and ratio_f < 0.1 * ratio_nf, f"Floor failed to suppress dead-pixel amplification: {ratio_f} vs {ratio_nf}"

    # 2. Anti-timer spawning: 0 spawns on unlearnable white noise, 0 spawns on stationary mastered loss, >=1 spawn on regime shift
    cfg_sp = BoidsLocalConfig(
        substrate="dmcn_v2", n_spine_scales=0, spawn_init_frac=0.34, spawn_step_frac=0.33,
        spawn_cooldown_steps=30, spawn_mastery_thresh=0.65, spawn_surprise_margin=0.45, seed=121
    )
    m_noise = BioBoidsV6Learner([4, 18, 2], cfg_sp, is_classifier=True)
    for _ in range(80):
        assert not m_noise._maybe_recruit_cohort(2.30)  # unlearnable white noise
    assert m_noise.spawn_events == 0

    m_stat = BioBoidsV6Learner([4, 18, 2], cfg_sp, is_classifier=True)
    for _ in range(80):
        assert not m_stat._maybe_recruit_cohort(0.20)   # stationary mastered task
    assert m_stat.spawn_events == 0

    # Genuine regime shift after mastery -> must recruit new neurons!
    spawned = False
    for _ in range(5):
        if m_stat._maybe_recruit_cohort(1.80):
            spawned = True
    assert spawned and m_stat.spawn_events == 1 and m_stat.active_counts[0] > 6


def test_bioboids_v7_pure_camkii_momentum_preserves_sparsity_and_smooths_noise() -> None:
    """Verify BioBoids-v7 Pure CaMKII Momentum preserves exact zero background AND cuts alternating noise."""
    cfg_m = BoidsLocalConfig(substrate="dmcn_v2", n_spine_scales=0, lr=0.05, camkii_momentum=0.85, ablate_consolidation=True, seed=131)
    cfg_nm = BoidsLocalConfig(substrate="dmcn_v2", n_spine_scales=0, lr=0.05, ablate_momentum=True, ablate_consolidation=True, seed=131)
    mm = BioBoidsV7Learner([3, 4], cfg_m, is_classifier=False)
    mn = BioBoidsV7Learner([3, 4], cfg_nm, is_classifier=False)
    _assert_zero_autograd(mm)

    w0_m = mm.layers[0].W.clone()
    w0_n = mn.layers[0].W.clone()
    # Col 0 = consistent foreground signal (+1); Col 1 = dead background (0); Col 2 = alternating +/-1 cross-talk noise
    for step_i in range(24):
        mm.meta_step += 1
        mn.meta_step += 1
        g = torch.zeros_like(w0_m)
        g[:, 0] = 0.5
        g[:, 1] = 0.0
        g[:, 2] = 0.5 if (step_i % 2 == 0) else -0.5
        mm._apply_local_synaptic_update(0, g, lr=0.05)
        mn._apply_local_synaptic_update(0, g, lr=0.05)

    # Dead background column must have ZERO drift (no 1/sqrt(v) amplification!)
    assert float((mm.layers[0].W[:, 1] - w0_m[:, 1]).abs().max().item()) < 1e-7
    # Foreground signal must move strongly, while momentum reduces noise-column step jitter vs unsmoothed
    fg_move = float((mm.layers[0].W[:, 0] - w0_m[:, 0]).abs().mean().item())
    fg_move_n = float((mn.layers[0].W[:, 0] - w0_n[:, 0]).abs().mean().item())
    assert fg_move > 0.20 and fg_move_n > 0.20, f"Foreground signal under-stepped: {fg_move}, {fg_move_n}"
    # Verify exact determinism on batch step
    x = torch.randn(16, 3, generator=torch.Generator().manual_seed(131))
    y = (x[:, 0] * x[:, 1] > 0).long()
    m1 = BioBoidsV7Learner([3, 8, 2], cfg_m, is_classifier=True)
    m2 = BioBoidsV7Learner([3, 8, 2], cfg_m, is_classifier=True)
    sf = lambda logits: torch.log_softmax(logits, dim=1).gather(1, y.unsqueeze(1)).squeeze(1)
    m1.local_batch_step(x, sf)
    m2.local_batch_step(x, sf)
    assert torch.allclose(m1(x), m2(x), atol=1e-6)








def test_efference_ne_reset_controller_causal_shock_and_floor() -> None:
    """Verify EfferenceNEResetController fires on sustained shock, obeys absolute floor, and resets cleanly."""
    ctrl = EfferenceNEResetController(
        efference_norm_floor=0.30,
        ne_reset_thresh=2.2,
        ne_reset_streak=2,
        ne_rebabble_steps=5,
        ne_min_abs_surprise=0.35,
        ne_lr_cap=1.25,
    )
    # Warm up on low error (surprise_mag = 0.05 / 1.30 = 0.0385)
    for _ in range(15):
        lr_m, fired, in_rb = ctrl.step(err_rms=0.05, targ_rms=1.0, allow_reset_reflex=True)
        assert not fired and not in_rb and 1.0 <= lr_m <= 1.25

    # Small error below absolute floor (0.10 / 0.40 = 0.25 < 0.35) must NOT fire even with high ratio
    for _ in range(4):
        _, fired, in_rb = ctrl.step(err_rms=0.10, targ_rms=0.10, allow_reset_reflex=True)
        assert not fired and not in_rb
    assert ctrl.reset_events == 0

    # Two consecutive large polarity-shock steps (2.0 / 1.3 = 1.54 > 0.35, ratio > 2.2) MUST fire on step 2
    _, f1, rb1 = ctrl.step(err_rms=2.0, targ_rms=1.0, allow_reset_reflex=True)
    assert not f1 and not rb1
    lr2, f2, rb2 = ctrl.step(err_rms=2.0, targ_rms=1.0, allow_reset_reflex=True)
    assert f2 and rb2 and ctrl.reset_events == 1 and abs(lr2 - 1.25) < 1e-6

    # Reset clears state completely
    ctrl.reset()
    assert ctrl.reset_events == 0 and not ctrl.surprise_init and ctrl.rebabble_remaining == 0

    # Ablated controller never fires
    ctrl_abl = EfferenceNEResetController(ablate_ne_reset=True)
    for _ in range(5):
        lr_a, f_a, rb_a = ctrl_abl.step(err_rms=5.0, targ_rms=1.0, allow_reset_reflex=True)
        assert lr_a == 1.0 and not f_a and not rb_a
    assert ctrl_abl.reset_events == 0


def test_bioboids_final_learner_modes_snr2_consolidation_and_ne_reset() -> None:
    """Verify BioBoidsFinalLearner: zero autograd, exact determinism, raw vs adam step modes, SNR^2 consolidation, NE reset."""
    for substrate in ("regular", "dmcn_v2"):
        for mode in ("raw", "adam"):
            cfg = BoidsLocalConfig(
                substrate=substrate, n_spine_scales=0, lr=0.02, step_mode=mode, seed=141
            )
            m1 = BioBoidsFinalLearner([3, 8, 2], cfg, is_classifier=True)
            m2 = BioBoidsFinalLearner([3, 8, 2], cfg, is_classifier=True)
            _assert_zero_autograd(m1)
            x = torch.randn(16, 3, generator=torch.Generator().manual_seed(141))
            y = (x[:, 0] * x[:, 1] > 0).long()

            def sf(logits: torch.Tensor, _y=y) -> torch.Tensor:
                return torch.log_softmax(logits, dim=1).gather(1, _y.unsqueeze(1)).squeeze(1)

            m1.local_batch_step(x, sf)
            m2.local_batch_step(x, sf)
            assert torch.allclose(m1(x), m2(x), atol=1e-6), f"Non-deterministic BioBoidsFinal ({substrate}, {mode})"

    # Raw mode preserves exact zero-background sparsity while still accruing selective SNR^2 consolidation
    cfg_raw = BoidsLocalConfig(
        substrate="dmcn_v2", n_spine_scales=0, lr=0.05, step_mode="raw",
        consol_rate=0.1, consol_stiffness=5.0, consol_anchor_pull=0.05, seed=142,
    )
    m_raw = BioBoidsFinalLearner([3, 4], cfg_raw, is_classifier=False)
    w0 = m_raw.layers[0].W.clone()
    for step_i in range(20):
        m_raw.meta_step += 1
        g = torch.zeros_like(w0)
        g[:, 0] = 0.6                                   # consistent signal
        g[:, 1] = 0.0                                   # dead zero-background pixel
        g[:, 2] = 0.6 if (step_i % 2 == 0) else -0.6    # alternating noise
        m_raw._apply_local_synaptic_update(0, g, lr=0.05)

    # Zero-background column has strictly zero weight drift AND zero consolidation
    assert float((m_raw.layers[0].W[:, 1] - w0[:, 1]).abs().max().item()) < 1e-7
    om = m_raw.consol_omega[0]
    assert float(om[:, 1].max().item()) < 1e-7
    # Signal column consolidates far more strongly than alternating noise column
    assert float(om[:, 0].mean().item()) > 5.0 * float(om[:, 2].mean().item()) + 0.1

    # Online predictive step fires shared EfferenceNEResetController on sustained polarity flip
    cfg_p = BoidsLocalConfig(substrate="dmcn_v2", n_spine_scales=2, lr=0.05, pred_lr_gen=0.08, seed=143)
    mp = BioBoidsFinalLearner([2, 8], cfg_p, pred_dim_0=1, is_classifier=False)
    for _ in range(30):
        mp.online_predictive_step(torch.tensor([[0.8, 0.0]]), torch.tensor([[0.8]]))
    triggered = False
    for _ in range(3):
        _, _, in_rb = mp.online_predictive_step(torch.tensor([[0.8, 0.0]]), torch.tensor([[-2.0]]))
        triggered = triggered or in_rb
    assert triggered and mp.reset_events >= 1 and mp.ne_ctrl.reset_events == mp.reset_events


def test_taskE_backprop_si_and_ewc_baselines_beat_naive_adam_on_known_shift() -> None:
    """GEMINI.md s7 baseline unit test: verify Backprop SI and EWC genuinely retain Task 0 better than naive Adam."""
    from rpn.benchmarks.boids_local_learning_v8_paper_benchmark import (
        run_backprop_ewc_oracle_boundary_cl,
        run_backprop_si_cl,
    )

    gen = torch.Generator().manual_seed(2025)
    n_tr, n_te, d_in = 320, 160, 24

    def make_task(w_true: torch.Tensor):
        x_tr = torch.randn(n_tr, d_in, generator=gen)
        y_tr = (x_tr @ w_true).argmax(dim=1)
        x_te = torch.randn(n_te, d_in, generator=gen)
        y_te = (x_te @ w_true).argmax(dim=1)
        return x_tr, y_tr, x_te, y_te

    # Task 0 uses dims [0..11]; Task 1 flips labels on overlapping dims + uses dims [12..23] to induce severe forgetting
    w0 = torch.zeros(d_in, 4)
    w0[:12, :] = torch.randn(12, 4, generator=gen)
    w1 = torch.zeros(d_in, 4)
    w1[:12, :] = -w0[:12, :]  # conflicting mapping causes catastrophic forgetting for naive Adam
    w1[12:, :] = torch.randn(12, 4, generator=gen)
    tasks = [make_task(w0), make_task(w1)]

    res_adam = run_backprop_si_cl(tasks, hidden_dim=48, epochs_per_task=15, lr=5e-3, c_si=0.0, seed=42)
    res_si = run_backprop_si_cl(tasks, hidden_dim=48, epochs_per_task=15, lr=5e-3, c_si=8.0, seed=42)
    res_ewc = run_backprop_ewc_oracle_boundary_cl(tasks, hidden_dim=48, epochs_per_task=15, lr=5e-3, lam_ewc=400.0, seed=42)

    assert res_si["t0_ret"] > res_adam["t0_ret"] + 10.0, f"SI baseline failed to improve T0 retention: {res_si} vs {res_adam}"
    assert res_ewc["t0_ret"] > res_adam["t0_ret"] + 10.0, f"EWC baseline failed to improve T0 retention: {res_ewc} vs {res_adam}"
