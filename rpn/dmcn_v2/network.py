"""Arbitrary-depth `UnifiedDMCNv2Network` and `UnifiedDMCNv2ActorCritic`.

Orchestrates stacks of identical `UnifiedDendriticLayer` cells with:
- Zero `.backward()` / zero autograd graphs (`requires_grad == False` everywhere).
- Zero-cold-start Weight Mirroring across all layers.
- Two-pass Prospective Dendritic Settling (hidden layers settle before upper readout).
- Optional checkpointed Gram-Cholesky exact readout solving.
- Buffer-free TD(lambda) Actor-Critic with causal online advantage normalization.
"""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn

from .config import DMCNv2Ablation, UnifiedDMCNv2Config
from .neuron import UnifiedDendriticLayer


class UnifiedDMCNv2Network(nn.Module):
    """Arbitrary-depth stack of `UnifiedDendriticLayer` cells trained by `PDNCv2`."""

    def __init__(
        self,
        dims: Sequence[int],
        cfg: UnifiedDMCNv2Config,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if len(dims) < 2:
            raise ValueError(f"dims must contain at least [d_in, d_out], got {dims}")
        self.dims = [int(d) for d in dims]
        self.cfg = cfg

        n_layers = len(self.dims) - 1
        layer_list: List[UnifiedDendriticLayer] = []
        for idx in range(n_layers):
            is_last = idx == n_layers - 1
            layer_list.append(
                UnifiedDendriticLayer(
                    d_in=self.dims[idx],
                    d_out=self.dims[idx + 1],
                    cfg=cfg,
                    is_readout=is_last,
                    linear_readout=is_last and cfg.use_gram_cholesky_readout,
                    layer_seed_offset=idx,
                    device=device,
                    dtype=dtype,
                )
            )
        self.layers = nn.ModuleList(layer_list)

    @torch.no_grad()
    def reset_state(self) -> None:
        for layer in self.layers:
            layer.reset_temporal_state()

    @torch.no_grad()
    def warmup_weight_mirrors(
        self,
        n_steps: int = 40,
        batch_probes: int = 32,
        probe_std: float = 0.5,
    ) -> List[float]:
        """Align reciprocal apical feedback `B_fb` across all layers before training."""
        cosines: List[float] = []
        for layer in self.layers:
            cos_val = layer.alignment_cosine()
            for _ in range(int(n_steps)):
                cos_val = layer.weight_mirror_step(batch_probes=batch_probes, probe_std=probe_std)
            cosines.append(cos_val)
        return cosines

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        dt: float = 1.0,
        stateless_eval: bool = False,
    ) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h, dt=dt, stateless_eval=stateless_eval)
        return h

    @torch.no_grad()
    def learn_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        dt: float = 1.0,
        update_projector: bool = True,
    ) -> Tuple[torch.Tensor, float]:
        """Run forward pass and one local `PDNCv2` prospective plasticity update."""
        y_pred = self.forward(x, dt=dt, stateless_eval=False)
        t_dev = target.to(device=y_pred.device, dtype=y_pred.dtype)
        if y_pred.ndim == 1 and t_dev.ndim == 2 and t_dev.shape[0] == 1:
            t_dev = t_dev[0]
        err = t_dev - y_pred
        mse = float((err * err).mean().item())

        n_layers = len(self.layers)
        if n_layers == 1:
            top = self.layers[0]
            if top.gram_head is not None:
                top.accumulate_gram(t_dev)
            else:
                top.learn_local(err, eta_scale=1.0, update_projector=update_projector)
            return y_pred, mse

        if self.cfg.ablation.ablate_prospective:
            # Single top-down pass without prospective activity settling
            sig = err
            for idx in range(n_layers - 1, -1, -1):
                layer = self.layers[idx]
                if idx == n_layers - 1 and layer.gram_head is not None:
                    sig = layer.propagate_apical_only(sig)
                    layer.accumulate_gram(t_dev)
                else:
                    sig = layer.learn_local(sig, eta_scale=1.0, update_projector=update_projector)
            return y_pred, mse

        # Two-pass Prospective Dendritic Settling (Song et al. 2024):
        # Pass 1: propagate top-down apical targets read-only to hidden layers, then update hidden layers
        apical_targets: List[Optional[torch.Tensor]] = [None] * n_layers
        sig = err
        apical_targets[n_layers - 1] = sig
        for idx in range(n_layers - 1, 0, -1):
            sig = self.layers[idx].propagate_apical_only(sig)
            apical_targets[idx - 1] = sig

        beta = float(self.cfg.prospective_beta)
        for idx in range(n_layers - 1):
            ap_i = apical_targets[idx]
            assert ap_i is not None
            self.layers[idx].learn_local(ap_i, eta_scale=beta, update_projector=update_projector)

        # Pass 2: forward-settle hidden representations after hidden plasticity (cached input at layer 0)
        h_settled = self.layers[0].recompute_cached()
        for idx in range(1, n_layers - 1):
            h_settled = self.layers[idx](h_settled, dt=dt, stateless_eval=False)

        top_layer = self.layers[-1]
        y_settled = top_layer(h_settled, dt=dt, stateless_eval=False)
        err_settled = t_dev - y_settled

        # Consolidate readout on settled representations
        if top_layer.gram_head is not None:
            top_layer.accumulate_gram(t_dev)
        else:
            top_layer.learn_local(err_settled, eta_scale=1.0, update_projector=update_projector)

        # Optional residual consolidation on hidden layers if beta < 1.0
        rem_scale = max(0.0, 1.0 - beta)
        if rem_scale > 1e-6:
            sig_rem = top_layer.propagate_apical_only(err_settled)
            for idx in range(n_layers - 2, -1, -1):
                sig_rem = self.layers[idx].learn_local(
                    sig_rem, eta_scale=rem_scale, update_projector=False
                )

        return y_pred, mse

    @torch.no_grad()
    def solve_readout_gram(self, align_fb_steps: int = 0) -> None:
        top = self.layers[-1]
        if top.gram_head is not None:
            top.solve_gram()
            for _ in range(int(align_fb_steps)):
                top.weight_mirror_step(batch_probes=32, probe_std=0.5, eta_wm=0.25)

    @torch.no_grad()
    def layer_diagnostics(self) -> List[Dict[str, float]]:
        return [layer.diagnostics() for layer in self.layers]


class UnifiedDMCNv2ActorCritic(nn.Module):
    """Buffer-free, `.backward()`-free multi-layer Actor-Critic using `UnifiedDendriticLayer`."""

    def __init__(
        self,
        d_obs: int,
        hidden_dims: Sequence[int],
        n_actions: int,
        cfg: UnifiedDMCNv2Config,
        beta_entropy: float = 0.01,
        critic_apical_weight: float = 0.5,
        critic_eta_mult: float = 1.0,
        clean_readout_heads: bool = True,
        terminal_only_td: bool = False,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if len(hidden_dims) < 1:
            raise ValueError("hidden_dims must specify at least one hidden layer")
        self.cfg = cfg
        self.n_actions = int(n_actions)
        self.beta_entropy = float(beta_entropy)
        self.critic_apical_weight = float(critic_apical_weight)
        self.terminal_only_td = bool(terminal_only_td)

        enc_dims = [int(d_obs), *[int(d) for d in hidden_dims]]
        enc_layers: List[UnifiedDendriticLayer] = []
        for idx in range(len(enc_dims) - 1):
            enc_layers.append(
                UnifiedDendriticLayer(
                    d_in=enc_dims[idx],
                    d_out=enc_dims[idx + 1],
                    cfg=cfg,
                    is_readout=False,
                    layer_seed_offset=idx,
                    device=device,
                    dtype=dtype,
                )
            )
        self.encoder = nn.ModuleList(enc_layers)
        d_feat = enc_dims[-1]

        # Readout heads avoid redundant second-stage sensory RMS/transient on already-conditioned h
        if clean_readout_heads:
            head_abl = replace(
                cfg.ablation,
                ablate_sensory_conditioning=True,
                ablate_spine_bank=True,
            )
            actor_cfg = replace(
                cfg,
                ablation=head_abl,
                weight_init_scale=cfg.weight_init_scale * 0.12,
                fb_init_scale=cfg.fb_init_scale * 0.12,
            )
            critic_cfg = replace(
                cfg,
                ablation=head_abl,
                eta=cfg.eta * float(critic_eta_mult),
                eta_fb=cfg.eta_fb * float(critic_eta_mult),
                weight_init_scale=cfg.weight_init_scale * 0.03,
                fb_init_scale=cfg.fb_init_scale * 0.03,
            )
        else:
            actor_cfg = cfg
            critic_cfg = replace(
                cfg,
                eta=cfg.eta * float(critic_eta_mult),
                eta_fb=cfg.eta_fb * float(critic_eta_mult),
            )

        self.actor = UnifiedDendriticLayer(
            d_in=d_feat,
            d_out=self.n_actions,
            cfg=actor_cfg,
            is_readout=True,
            linear_readout=True,
            layer_seed_offset=len(enc_layers) + 1,
            device=device,
            dtype=dtype,
        )
        self.critic = UnifiedDendriticLayer(
            d_in=d_feat,
            d_out=1,
            cfg=critic_cfg,
            is_readout=True,
            linear_readout=True,
            layer_seed_offset=len(enc_layers) + 2,
            device=device,
            dtype=dtype,
        )

        # Online causal RMS scale tracker for TD error (zero mean-shift so Bellman V(s) stays unbiased!)
        self.td_rms_sq = 1.0
        self._act_gen = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + 42421)

    @torch.no_grad()
    def warmup_weight_mirrors(self, n_steps: int = 40) -> List[float]:
        cosines: List[float] = []
        for layer in [*self.encoder, self.actor, self.critic]:
            cos_val = layer.alignment_cosine()
            for _ in range(int(n_steps)):
                cos_val = layer.weight_mirror_step()
            cosines.append(cos_val)
        return cosines

    @torch.no_grad()
    def reset_episode(self) -> None:
        for layer in [*self.encoder, self.actor, self.critic]:
            layer.reset_temporal_state()

    @torch.no_grad()
    def _encode(self, obs: torch.Tensor, dt: float = 1.0, stateless_eval: bool = False) -> torch.Tensor:
        h = obs
        for layer in self.encoder:
            h = layer(h, dt=dt, stateless_eval=stateless_eval)
        return h

    @torch.no_grad()
    def select_action(
        self,
        obs: torch.Tensor,
        greedy: bool = False,
        dt: float = 1.0,
    ) -> Tuple[int, float]:
        """Select action, compute V(s), and accumulate local TD(lambda) eligibility traces.

        Note: temporal state (causal transient & spines) updates normally during greedy
        episode rollouts (`reset_episode()` clears state between episodes); only `value_only()`
        peeks statelessly at `s_{t+1}` without mutating step-t caches.
        """
        h = self._encode(obs, dt=dt, stateless_eval=False)
        logits = self.actor(h, dt=dt, stateless_eval=False)
        val = float(self.critic(h, dt=dt, stateless_eval=False)[0].item())

        probs = torch.softmax(logits, dim=-1)
        if greedy:
            act = int(torch.argmax(probs).item())
            return act, val

        probs_cpu = probs.detach().cpu().to(dtype=torch.float64)
        probs_cpu = torch.clamp(probs_cpu, min=1e-8)
        probs_cpu = probs_cpu / probs_cpu.sum()
        act = int(torch.multinomial(probs_cpu, num_samples=1, generator=self._act_gen).item())

        # Local Actor policy score + entropy gradient
        log_p = torch.log(torch.clamp(probs, min=1e-8))
        ent = -(probs * log_p).sum()
        ent_grad = -probs * (log_p + ent)
        score_pi = -probs.clone()
        score_pi[act] = score_pi[act] + 1.0
        score_pi = score_pi + self.beta_entropy * ent_grad

        apical_pi = self.actor.accumulate_eligibility(score_pi)
        apical_v = self.critic.accumulate_eligibility(
            torch.ones(1, device=logits.device, dtype=logits.dtype)
        )
        apical = apical_pi + self.critic_apical_weight * apical_v
        for idx in range(len(self.encoder) - 1, -1, -1):
            apical = self.encoder[idx].accumulate_eligibility(apical)
        return act, val

    @torch.no_grad()
    def value_only(self, obs: torch.Tensor, dt: float = 1.0) -> float:
        h = self._encode(obs, dt=dt, stateless_eval=True)
        return float(self.critic(h, dt=dt, stateless_eval=True)[0].item())

    @torch.no_grad()
    def apply_td_update(
        self,
        v_curr: float,
        reward: float,
        v_next: float,
        done: bool,
        consolidate: Optional[bool] = None,
    ) -> float:
        """Compute unbiased causal TD error and modulate all local eligibility traces."""
        if self.terminal_only_td and (not done) and reward == 0.0:
            return 0.0
        td_err = float(reward + (0.0 if done else self.cfg.gamma_elig * v_next) - v_curr)
        # Scale-only causal RMS normalization on terminal steps (never shifts 0.0 -> nonzero!)
        if done:
            self.td_rms_sq = 0.98 * self.td_rms_sq + 0.02 * (td_err * td_err)
        rms = math.sqrt(max(0.25, self.td_rms_sq))
        td_clip = max(-2.0, min(2.0, td_err / rms))

        do_cons = bool(done) if consolidate is None else bool(consolidate)
        self.actor.apply_rpe(td_clip, consolidate=do_cons)
        self.critic.apply_rpe(td_clip, consolidate=do_cons)
        for layer in self.encoder:
            layer.apply_rpe(td_clip, consolidate=do_cons)
        return td_err
