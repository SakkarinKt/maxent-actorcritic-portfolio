from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        layer_norm: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim
        for _ in range(2):
            layers.append(nn.Linear(in_dim, hidden_dim))
            if layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, output_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs)


class GaussianPolicy(nn.Module):
    """Legacy tanh-squashed Gaussian projected to the simplex via softmax.

    Note: the log-prob accounts for the tanh squash only. The softmax that
    follows is rank-deficient, so no density exists on the simplex — the
    entropy term regularizes the pre-softmax latent, not the emitted action.
    Kept as the ablation baseline; ``DirichletPolicy`` is the corrected policy.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.backbone = MLP(state_dim, hidden_dim, hidden_dim)
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.backbone(states)
        mean = self.mean(hidden)
        log_std = torch.clamp(self.log_std(hidden), min=-5.0, max=2.0)
        return mean, log_std

    def sample(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self(states)
        std = log_std.exp()
        distribution = torch.distributions.Normal(mean, std)
        raw_action = distribution.rsample()
        squashed = torch.tanh(raw_action)
        log_prob = distribution.log_prob(raw_action) - torch.log(1 - squashed.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        weights = torch.softmax(squashed, dim=-1)
        return weights, log_prob, squashed

    def deterministic_action(self, states: torch.Tensor) -> torch.Tensor:
        mean, _ = self(states)
        return torch.softmax(torch.tanh(mean), dim=-1)


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.model = MLP(state_dim + action_dim, hidden_dim, 1)

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.model(torch.cat([states, actions], dim=-1))
