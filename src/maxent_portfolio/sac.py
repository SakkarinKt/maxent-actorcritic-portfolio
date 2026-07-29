from __future__ import annotations

import os
from dataclasses import dataclass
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


class SACAgent:
    def __init__(self, config: SACConfig, seed: int = 7, log_dir: str | Path | None = None) -> None:
        torch.manual_seed(seed)
        self.device = torch.device(config.device)
        self.config = config

        self.actor = GaussianPolicy(config.state_dim, config.action_dim, config.hidden_dim).to(self.device)
        torch.manual_seed(seed + 1)
        self.q1 = QNetwork(config.state_dim, config.action_dim, config.hidden_dim).to(self.device)
        torch.manual_seed(seed + 1)
        self.target_q1 = QNetwork(config.state_dim, config.action_dim, config.hidden_dim).to(self.device)
        torch.manual_seed(seed + 2)
        self.q2 = QNetwork(config.state_dim, config.action_dim, config.hidden_dim).to(self.device)
        torch.manual_seed(seed + 2)
        self.target_q2 = QNetwork(config.state_dim, config.action_dim, config.hidden_dim).to(self.device)

        self.actor_optimizer = Adam(self.actor.parameters(), lr=config.actor_lr)
        self.q1_optimizer = Adam(self.q1.parameters(), lr=config.critic_lr)
        self.q2_optimizer = Adam(self.q2.parameters(), lr=config.critic_lr)

        self.entropy_tuning = config.entropy_tuning
        self.target_entropy = -config.target_entropy_scale * config.action_dim
        if self.entropy_tuning:
            self.log_alpha = torch.tensor(np.log(max(config.alpha, 1e-6)), device=self.device, requires_grad=True)
            self.alpha_optimizer = Adam([self.log_alpha], lr=config.alpha_lr)
        else:
            self.log_alpha = torch.tensor(np.log(max(config.alpha, 1e-6)), device=self.device)
            self.alpha_optimizer = None

        self.replay_buffer = ReplayBuffer(config.replay_size, seed=seed)
        self.writer = (
            SummaryWriter(log_dir=str(log_dir)) if (SummaryWriter is not None and log_dir is not None) else None
        )
        self.global_step = 0

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def act(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            if deterministic:
                mean, _ = self.actor(state_tensor)
                action = torch.softmax(torch.tanh(mean), dim=-1)
            else:
                action, _, _ = self.actor.sample(state_tensor)
        return action.squeeze(0).cpu().numpy()

    def update(self) -> dict[str, float] | None:
        if len(self.replay_buffer) < max(self.config.batch_size, self.config.warmup_steps):
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.config.batch_size)
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            next_actions, next_log_prob, _ = self.actor.sample(next_states)
            target_q = torch.min(self.target_q1(next_states, next_actions), self.target_q2(next_states, next_actions))
            target_value = rewards + (1.0 - dones) * self.config.gamma * (
                target_q - self.alpha.detach() * next_log_prob
            )

        q1_loss = nn.functional.mse_loss(self.q1(states, actions), target_value)
        q2_loss = nn.functional.mse_loss(self.q2(states, actions), target_value)
        self.q1_optimizer.zero_grad()
        q1_loss.backward()
        self.q1_optimizer.step()
        self.q2_optimizer.zero_grad()
        q2_loss.backward()
        self.q2_optimizer.step()

        new_actions, log_prob, _ = self.actor.sample(states)
        q_new = torch.min(self.q1(states, new_actions), self.q2(states, new_actions))
        actor_loss = (self.alpha.detach() * log_prob - q_new).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        alpha_loss_value = 0.0
        if self.entropy_tuning and self.alpha_optimizer is not None:
            alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            alpha_loss_value = float(alpha_loss.item())

        self._soft_update(self.q1, self.target_q1)
        self._soft_update(self.q2, self.target_q2)
        self.global_step += 1

        metrics = {
            "critic_loss": float((q1_loss + q2_loss).item() / 2.0),
            "actor_loss": float(actor_loss.item()),
            "alpha": float(self.alpha.item()),
            "alpha_loss": alpha_loss_value,
            "entropy": float((-log_prob).mean().item()),
        }
        if self.writer is not None:
            for key, value in metrics.items():
                self.writer.add_scalar(key, value, self.global_step)
        return metrics

    def save(self, destination: str | Path) -> None:
        path = Path(destination)
        ensure_dir(path.parent)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "q1": self.q1.state_dict(),
                "q2": self.q2.state_dict(),
                "target_q1": self.target_q1.state_dict(),
                "target_q2": self.target_q2.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "global_step": self.global_step,
            },
            path,
        )

    def load(self, checkpoint_path: str | Path) -> None:
        payload = torch.load(checkpoint_path, map_location=self.device)
        self._copy_state_dict(self.actor, payload["actor"])
        self._copy_state_dict(self.q1, payload["q1"])
        self._copy_state_dict(self.q2, payload["q2"])
        self._copy_state_dict(self.target_q1, payload["target_q1"])
        self._copy_state_dict(self.target_q2, payload["target_q2"])
        self.log_alpha.data.copy_(payload["log_alpha"].to(self.device))
        self.global_step = int(payload.get("global_step", 0))

    def _soft_update(self, source: nn.Module, target: nn.Module) -> None:
        for target_param, source_param in zip(target.parameters(), source.parameters(), strict=True):
            target_param.data.copy_(target_param.data * (1.0 - self.config.tau) + source_param.data * self.config.tau)

    def _copy_state_dict(self, module: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            own_state = module.state_dict()
            for key, value in state_dict.items():
                own_state[key].copy_(value)
