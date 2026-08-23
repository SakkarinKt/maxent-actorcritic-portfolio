from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

os.environ.setdefault("KMP_WARNINGS", "0")

import torch
from torch import nn
from torch.optim import Adam

from .networks import GaussianPolicy, QNetwork
from .replay import ReplayBuffer
from .utils import ensure_dir

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover - exercised when tensorboard missing
    SummaryWriter = None

CHECKPOINT_VERSION = 2

LOG_ALPHA_MIN = -10.0
LOG_ALPHA_MAX = 4.0


@dataclass
class SACConfig:
    state_dim: int
    action_dim: int
    hidden_dim: int
    gamma: float
    tau: float
    actor_lr: float
    critic_lr: float
    alpha_lr: float
    alpha: float
    batch_size: int
    replay_size: int
    warmup_steps: int
    updates_per_step: int
    entropy_tuning: bool
    target_entropy_scale: float
    device: str
    policy_type: str = "gaussian_softmax"
    critic_type: str = "twin_q"
    n_critics: int = 2
    n_quantiles: int = 25
    drop_per_critic: int = 2
    layer_norm: bool = False
    dropout: float = 0.0
    min_concentration: float = 1.0
    max_concentration: float = 1.0e4
    target_entropy_offset: float = 1.0
    max_grad_norm: float = 10.0
    extra: dict = field(default_factory=dict)


def compute_target_entropy(config: SACConfig) -> float:
    """Target entropy per policy family.

    - ``gaussian_softmax``: legacy heuristic ``-scale * action_dim`` (a box-space
      convention; kept for the ablation baseline).
    - ``dirichlet``: anchored at the simplex maximum. The uniform Dirichlet has
      differential entropy ``-lgamma(K)`` (the maximum over the simplex), and
      entropy is unbounded below, so the target is ``-lgamma(K) - offset`` nats.
    """
    if config.policy_type == "dirichlet":
        return -math.lgamma(config.action_dim) - config.target_entropy_offset
    return -config.target_entropy_scale * config.action_dim


def truncated_target_atoms(atoms: torch.Tensor, drop_per_critic: int) -> torch.Tensor:
    """Pool (B, N, M) target atoms, sort ascending, drop the top ``drop_per_critic * N``."""
    batch, n_critics, n_quantiles = atoms.shape
    pooled, _ = atoms.reshape(batch, n_critics * n_quantiles).sort(dim=1)
    keep = n_critics * n_quantiles - drop_per_critic * n_critics
    if keep <= 0:
        raise ValueError("drop_per_critic is too large: no target atoms would remain")
    return pooled[:, :keep]


def quantile_huber_loss(current_atoms: torch.Tensor, target_atoms: torch.Tensor, kappa: float = 1.0) -> torch.Tensor:
    """Quantile Huber loss between per-critic predicted atoms and pooled targets.

    current_atoms: (B, N, M) at fixed fractions tau_m = (2m+1)/(2M);
    target_atoms: (B, K). Loss is averaged over critics, atoms, and targets.
    """
    batch, n_critics, n_quantiles = current_atoms.shape
    taus = (2.0 * torch.arange(n_quantiles, device=current_atoms.device, dtype=current_atoms.dtype) + 1.0) / (
        2.0 * n_quantiles
    )
    delta = target_atoms[:, None, None, :] - current_atoms[:, :, :, None]  # (B, N, M, K)
    abs_delta = delta.abs()
    huber = torch.where(abs_delta <= kappa, 0.5 * delta.pow(2), kappa * (abs_delta - 0.5 * kappa))
    weight = (taus[None, None, :, None] - (delta < 0.0).to(delta.dtype)).abs()
    return (weight * huber).mean()


def build_policy(config: SACConfig) -> nn.Module:
    if config.policy_type == "gaussian_softmax":
        return GaussianPolicy(config.state_dim, config.action_dim, config.hidden_dim)
    if config.policy_type == "dirichlet":
        from .networks import DirichletPolicy

        return DirichletPolicy(
            config.state_dim,
            config.action_dim,
            config.hidden_dim,
            min_concentration=config.min_concentration,
            max_concentration=config.max_concentration,
        )
    raise ValueError(f"Unsupported policy_type: {config.policy_type}")


def build_critic(config: SACConfig) -> nn.Module:
    if config.critic_type == "twin_q":
        return QNetwork(config.state_dim, config.action_dim, config.hidden_dim)
    if config.critic_type == "tqc":
        from .networks import QuantileQNetwork

        return QuantileQNetwork(
            config.state_dim,
            config.action_dim,
            config.hidden_dim,
            n_quantiles=config.n_quantiles,
            layer_norm=config.layer_norm,
            dropout=config.dropout,
        )
    raise ValueError(f"Unsupported critic_type: {config.critic_type}")


class SACAgent:
    def __init__(self, config: SACConfig, seed: int = 7, log_dir: str | Path | None = None) -> None:
        torch.manual_seed(seed)
        self.device = torch.device(config.device)
        self.config = config

        self.actor = build_policy(config).to(self.device)
        self.critics = nn.ModuleList([build_critic(config) for _ in range(config.n_critics)]).to(self.device)
        self.target_critics = nn.ModuleList([build_critic(config) for _ in range(config.n_critics)]).to(self.device)
        self.target_critics.load_state_dict(self.critics.state_dict())
        for parameter in self.target_critics.parameters():
            parameter.requires_grad_(False)

        self.actor_optimizer = Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_optimizer = Adam(self.critics.parameters(), lr=config.critic_lr)

        self.entropy_tuning = config.entropy_tuning
        self.target_entropy = compute_target_entropy(config)
        if self.entropy_tuning:
            if config.alpha <= 0.0:
                raise ValueError("Initial alpha must be > 0 when entropy tuning is enabled")
            self.log_alpha: torch.Tensor | None = torch.tensor(
                float(np.log(config.alpha)), device=self.device, requires_grad=True
            )
            self.alpha_optimizer: Adam | None = Adam([self.log_alpha], lr=config.alpha_lr)
        else:
            self.log_alpha = None
            self.alpha_optimizer = None
        self._fixed_alpha = float(config.alpha)

        self.replay_buffer = ReplayBuffer(config.replay_size, seed=seed)
        self.writer = (
            SummaryWriter(log_dir=str(log_dir)) if (SummaryWriter is not None and log_dir is not None) else None
        )
        self.global_step = 0

    @property
    def alpha(self) -> torch.Tensor:
        if self.log_alpha is not None:
            return self.log_alpha.clamp(LOG_ALPHA_MIN, LOG_ALPHA_MAX).exp()
        return torch.tensor(self._fixed_alpha, device=self.device)

    def act(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.actor.eval()
        with torch.no_grad():
            if deterministic:
                action = self.actor.deterministic_action(state_tensor)
            else:
                action, _, _ = self.actor.sample(state_tensor)
        self.actor.train()
        return action.squeeze(0).cpu().numpy()

    def _critic_values(self, critics: nn.ModuleList, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Stack critic outputs along dim 1: (B, n_critics) for twin_q, (B, n_critics, M) for tqc."""
        return torch.stack([critic(states, actions).squeeze(-1) for critic in critics], dim=1)

    def update(self) -> dict[str, float] | None:
        if len(self.replay_buffer) < max(self.config.batch_size, self.config.warmup_steps):
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.config.batch_size)
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        alpha = self.alpha.detach()

        if self.config.critic_type == "tqc":
            critic_loss, actor_loss, log_prob = self._update_tqc(states, actions, rewards, next_states, dones, alpha)
        else:
            critic_loss, actor_loss, log_prob = self._update_twin_q(states, actions, rewards, next_states, dones, alpha)

        alpha_loss_value = 0.0
        if self.entropy_tuning and self.alpha_optimizer is not None and self.log_alpha is not None:
            alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            alpha_loss_value = float(alpha_loss.item())

        with torch.no_grad():
            for target, source in zip(self.target_critics, self.critics, strict=True):
                for target_param, source_param in zip(target.parameters(), source.parameters(), strict=True):
                    target_param.data.mul_(1.0 - self.config.tau).add_(source_param.data, alpha=self.config.tau)

        self.global_step += 1
        metrics = {
            "critic_loss": critic_loss,
            "actor_loss": actor_loss,
            "alpha": float(self.alpha.item()),
            "alpha_loss": alpha_loss_value,
            "entropy": float((-log_prob).mean().item()),
        }
        if self.writer is not None:
            for key, value in metrics.items():
                self.writer.add_scalar(key, value, self.global_step)
        return metrics

    def _update_twin_q(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
        alpha: torch.Tensor,
    ) -> tuple[float, float, torch.Tensor]:
        with torch.no_grad():
            next_actions, next_log_prob, _ = self.actor.sample(next_states)
            target_q = self._critic_values(self.target_critics, next_states, next_actions).min(dim=1, keepdim=True)[0]
            target_value = rewards + (1.0 - dones) * self.config.gamma * (target_q - alpha * next_log_prob)

        q_values = self._critic_values(self.critics, states, actions)
        critic_loss = nn.functional.mse_loss(q_values, target_value.expand_as(q_values))
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critics.parameters(), self.config.max_grad_norm)
        self.critic_optimizer.step()

        for parameter in self.critics.parameters():
            parameter.requires_grad_(False)
        new_actions, log_prob, _ = self.actor.sample(states)
        q_new = self._critic_values(self.critics, states, new_actions).min(dim=1, keepdim=True)[0]
        actor_loss = (alpha * log_prob - q_new).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm)
        self.actor_optimizer.step()
        for parameter in self.critics.parameters():
            parameter.requires_grad_(True)

        return float(critic_loss.item()), float(actor_loss.item()), log_prob

    def _update_tqc(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
        alpha: torch.Tensor,
    ) -> tuple[float, float, torch.Tensor]:
        """Truncated Quantile Critics update (Kuznetsov et al. 2020).

        Target: pool all N*M target-critic atoms for a' ~ pi(s'), sort, drop the
        top ``drop_per_critic * N`` (overestimation control), then Bellman-map the
        kept atoms. Critic loss: quantile Huber between each critic's M predicted
        atoms (at fixed fractions) and every kept target atom. Actor maximizes the
        mean over all atoms of all critics.
        """
        with torch.no_grad():
            next_actions, next_log_prob, _ = self.actor.sample(next_states)
            next_atoms = torch.stack(
                [critic(next_states, next_actions) for critic in self.target_critics], dim=1
            )  # (B, N, M)
            kept = truncated_target_atoms(next_atoms, self.config.drop_per_critic)  # (B, K)
            target_atoms = rewards + (1.0 - dones) * self.config.gamma * (kept - alpha * next_log_prob)

        current_atoms = torch.stack([critic(states, actions) for critic in self.critics], dim=1)  # (B, N, M)
        critic_loss = quantile_huber_loss(current_atoms, target_atoms)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critics.parameters(), self.config.max_grad_norm)
        self.critic_optimizer.step()

        for parameter in self.critics.parameters():
            parameter.requires_grad_(False)
        new_actions, log_prob, _ = self.actor.sample(states)
        new_atoms = torch.stack([critic(states, new_actions) for critic in self.critics], dim=1)
        q_new = new_atoms.mean(dim=(1, 2), keepdim=False).unsqueeze(-1)  # (B, 1)
        actor_loss = (alpha * log_prob - q_new).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm)
        self.actor_optimizer.step()
        for parameter in self.critics.parameters():
            parameter.requires_grad_(True)

        return float(critic_loss.item()), float(actor_loss.item()), log_prob

    def save(self, destination: str | Path, metadata: dict | None = None) -> None:
        path = Path(destination)
        ensure_dir(path.parent)
        payload = {
            "version": CHECKPOINT_VERSION,
            "sac_config": asdict(self.config),
            "actor": self.actor.state_dict(),
            "critics": [critic.state_dict() for critic in self.critics],
            "target_critics": [critic.state_dict() for critic in self.target_critics],
            "log_alpha": float(self.log_alpha.detach().cpu().item()) if self.log_alpha is not None else None,
            "fixed_alpha": self._fixed_alpha,
            "global_step": self.global_step,
            "metadata": metadata or {},
        }
        torch.save(payload, path)

    @staticmethod
    def load_payload(checkpoint_path: str | Path, device: str = "cpu") -> dict:
        payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
        version = payload.get("version")
        if version != CHECKPOINT_VERSION:
            raise ValueError(
                f"Unsupported checkpoint version {version!r} (expected {CHECKPOINT_VERSION}). "
                "Checkpoints from before the evaluation-integrity rework cannot be loaded."
            )
        return payload

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str | Path, device: str | None = None) -> SACAgent:
        payload = cls.load_payload(checkpoint_path, device=device or "cpu")
        config_dict = dict(payload["sac_config"])
        if device is not None:
            config_dict["device"] = device
        config = SACConfig(**config_dict)
        agent = cls(config)
        agent.actor.load_state_dict(payload["actor"])
        for critic, state in zip(agent.critics, payload["critics"], strict=True):
            critic.load_state_dict(state)
        for critic, state in zip(agent.target_critics, payload["target_critics"], strict=True):
            critic.load_state_dict(state)
        if payload["log_alpha"] is not None and agent.log_alpha is not None:
            with torch.no_grad():
                agent.log_alpha.fill_(payload["log_alpha"])
        agent._fixed_alpha = float(payload.get("fixed_alpha", agent._fixed_alpha))
        agent.global_step = int(payload.get("global_step", 0))
        return agent
