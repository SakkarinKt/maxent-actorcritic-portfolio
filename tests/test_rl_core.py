"""Phase 3 RL-core tests: Dirichlet policy, TQC critics, target entropy, round-trips."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from maxent_portfolio.networks import DirichletPolicy, QuantileQNetwork
from maxent_portfolio.sac import (
    SACAgent,
    SACConfig,
    compute_target_entropy,
    quantile_huber_loss,
    truncated_target_atoms,
)

STATE_DIM = 12
ACTION_DIM = 5


def _sac_config(**overrides) -> SACConfig:
    base = dict(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        hidden_dim=32,
        gamma=0.99,
        tau=0.005,
        actor_lr=1e-3,
        critic_lr=1e-3,
        alpha_lr=1e-3,
        alpha=0.2,
        batch_size=8,
        replay_size=256,
        warmup_steps=8,
        updates_per_step=1,
        entropy_tuning=True,
        target_entropy_scale=1.0,
        device="cpu",
    )
    base.update(overrides)
    return SACConfig(**base)


def _fill_buffer(agent: SACAgent, steps: int = 32, terminal_every: int = 7) -> None:
    rng = np.random.default_rng(0)
    for i in range(steps):
        state = rng.standard_normal(STATE_DIM).astype(np.float32)
        action = rng.dirichlet(np.ones(ACTION_DIM)).astype(np.float32)
        next_state = rng.standard_normal(STATE_DIM).astype(np.float32)
        agent.replay_buffer.add(state, action, float(rng.normal()), next_state, done=(i % terminal_every == 0))


class TestDirichletPolicy:
    def test_samples_live_on_simplex(self):
        torch.manual_seed(0)
        policy = DirichletPolicy(STATE_DIM, ACTION_DIM, 32)
        states = torch.randn(64, STATE_DIM)
        actions, log_prob, concentration = policy.sample(states)
        assert torch.allclose(actions.sum(dim=-1), torch.ones(64), atol=1e-5)
        assert (actions >= 0.0).all()
        assert torch.isfinite(log_prob).all()
        assert (concentration > 1.0).all()

    def test_concentration_extremes_stay_finite(self):
        torch.manual_seed(0)
        policy = DirichletPolicy(STATE_DIM, ACTION_DIM, 32, min_concentration=1.0, max_concentration=100.0)
        with torch.no_grad():
            policy.head.weight.zero_()
            policy.head.bias.fill_(-50.0)  # softplus -> ~0, concentration -> min
        actions, log_prob, concentration = policy.sample(torch.randn(32, STATE_DIM))
        assert torch.isfinite(log_prob).all()
        assert (concentration <= 100.0).all()

        with torch.no_grad():
            policy.head.bias.fill_(500.0)  # softplus explodes, concentration -> max clamp
        actions, log_prob, concentration = policy.sample(torch.randn(32, STATE_DIM))
        assert torch.isfinite(log_prob).all()
        assert (concentration <= 100.0 + 1e-5).all()

    def test_gradients_flow_and_are_finite(self):
        torch.manual_seed(1)
        policy = DirichletPolicy(STATE_DIM, ACTION_DIM, 32)
        states = torch.randn(16, STATE_DIM)
        actions, log_prob, _ = policy.sample(states)
        loss = actions.pow(2).sum() + log_prob.mean()
        loss.backward()
        grads = [p.grad for p in policy.parameters() if p.grad is not None]
        assert grads
        assert all(torch.isfinite(g).all() for g in grads)

    def test_deterministic_action_is_mean(self):
        torch.manual_seed(2)
        policy = DirichletPolicy(STATE_DIM, ACTION_DIM, 32)
        states = torch.randn(4, STATE_DIM)
        concentration = policy(states)
        expected = concentration / concentration.sum(dim=-1, keepdim=True)
        assert torch.allclose(policy.deterministic_action(states), expected)
        assert torch.allclose(policy.deterministic_action(states).sum(dim=-1), torch.ones(4), atol=1e-6)


class TestTargetEntropy:
    def test_dirichlet_target_anchored_at_uniform_maximum(self):
        config = _sac_config(policy_type="dirichlet", target_entropy_offset=1.0)
        expected = -math.lgamma(ACTION_DIM) - 1.0  # -log((K-1)!) - offset = -log(24) - 1
        assert compute_target_entropy(config) == pytest.approx(expected)
        assert compute_target_entropy(config) == pytest.approx(-math.log(24.0) - 1.0)

    def test_gaussian_keeps_legacy_heuristic(self):
        config = _sac_config(policy_type="gaussian_softmax", target_entropy_scale=0.8)
        assert compute_target_entropy(config) == pytest.approx(-0.8 * ACTION_DIM)


class TestTQC:
    def test_truncation_drops_exactly_the_largest_pooled_atoms(self):
        atoms = torch.tensor([[[3.0, 1.0, 5.0], [2.0, 6.0, 4.0]]])  # (1, N=2, M=3)
        kept = truncated_target_atoms(atoms, drop_per_critic=1)
        # pooled sorted: 1,2,3,4,5,6 -> drop top d*N=2 -> keep 1,2,3,4
        assert kept.tolist() == [[1.0, 2.0, 3.0, 4.0]]

    def test_truncation_rejects_dropping_everything(self):
        atoms = torch.zeros(2, 2, 3)
        with pytest.raises(ValueError):
            truncated_target_atoms(atoms, drop_per_critic=3)

    def test_quantile_loss_decreases_when_fitting_fixed_targets(self):
        torch.manual_seed(3)
        critic = QuantileQNetwork(STATE_DIM, ACTION_DIM, 32, n_quantiles=11, layer_norm=True)
        optimizer = torch.optim.Adam(critic.parameters(), lr=1e-2)
        states = torch.randn(64, STATE_DIM)
        actions = torch.softmax(torch.randn(64, ACTION_DIM), dim=-1)
        targets = torch.randn(64, 15).sort(dim=1).values

        first_loss = None
        for _ in range(60):
            atoms = critic(states, actions).unsqueeze(1)  # (B, 1, M)
            loss = quantile_huber_loss(atoms, targets)
            if first_loss is None:
                first_loss = float(loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        assert float(loss.item()) < first_loss * 0.8

    def test_update_is_nan_free_with_terminals(self):
        torch.manual_seed(4)
        agent = SACAgent(
            _sac_config(policy_type="dirichlet", critic_type="tqc", n_critics=3, n_quantiles=7, drop_per_critic=1),
            seed=4,
        )
        _fill_buffer(agent, steps=48, terminal_every=3)
        for _ in range(10):
            metrics = agent.update()
        assert metrics is not None
        assert all(math.isfinite(value) for value in metrics.values())


class TestAgentRoundTrips:
    @pytest.mark.parametrize(
        "policy_type,critic_type",
        [("gaussian_softmax", "twin_q"), ("dirichlet", "tqc")],
    )
    def test_save_load_bit_identical_eval(self, tmp_path, policy_type, critic_type):
        torch.manual_seed(5)
        agent = SACAgent(_sac_config(policy_type=policy_type, critic_type=critic_type, n_quantiles=7), seed=5)
        _fill_buffer(agent)
        for _ in range(5):
            agent.update()

        checkpoint = tmp_path / "agent.pt"
        agent.save(checkpoint, metadata={"note": "test"})
        restored = SACAgent.from_checkpoint(checkpoint)

        states = np.random.default_rng(6).standard_normal((10, STATE_DIM)).astype(np.float32)
        for state in states:
            original = agent.act(state, deterministic=True)
            reloaded = restored.act(state, deterministic=True)
            assert np.array_equal(original, reloaded)

    def test_same_seed_reproduces_identical_updates(self):
        metrics = []
        for _ in range(2):
            torch.manual_seed(0)
            agent = SACAgent(_sac_config(), seed=11)
            _fill_buffer(agent)
            last = None
            for _ in range(5):
                last = agent.update()
            metrics.append(last)
        assert metrics[0] == metrics[1]

    def test_rejects_wrong_checkpoint_version(self, tmp_path):
        torch.save({"version": 1, "actor": {}}, tmp_path / "old.pt")
        with pytest.raises(ValueError, match="version"):
            SACAgent.load_payload(tmp_path / "old.pt")
