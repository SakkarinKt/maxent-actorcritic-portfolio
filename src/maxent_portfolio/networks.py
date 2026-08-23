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


class DirichletPolicy(nn.Module):
    """Dirichlet policy: the maximum-entropy-correct distribution on the simplex.

    The actor outputs concentration parameters ``alpha(s) = min_concentration +
    softplus(head(s))`` (clamped at ``max_concentration``), giving an exact,
    reparameterized density over portfolio weight vectors — so the SAC entropy
    term regularizes the actual emitted action, unlike the tanh-softmax
    projection. With ``min_concentration >= 1`` the density is bounded and the
    mode is interior, while large relative concentrations still push the mean
    arbitrarily close to a corner allocation.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int,
        min_concentration: float = 1.0,
        max_concentration: float = 1.0e4,
    ) -> None:
        super().__init__()
        if min_concentration <= 0.0:
            raise ValueError("min_concentration must be > 0 for a valid Dirichlet")
        self.backbone = MLP(state_dim, hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, action_dim)
        self.min_concentration = float(min_concentration)
        self.max_concentration = float(max_concentration)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        raw = self.head(self.backbone(states))
        concentration = self.min_concentration + nn.functional.softplus(raw)
        return concentration.clamp(max=self.max_concentration)

    def _distribution(self, states: torch.Tensor) -> torch.distributions.Dirichlet:
        return torch.distributions.Dirichlet(self(states))

    def sample(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution = self._distribution(states)
        action = distribution.rsample()
        # guard against float underflow at the simplex boundary before log_prob
        action = action.clamp_min(1e-8)
        action = action / action.sum(dim=-1, keepdim=True)
        log_prob = distribution.log_prob(action).unsqueeze(-1)
        return action, log_prob, distribution.concentration

    def entropy(self, states: torch.Tensor) -> torch.Tensor:
        return self._distribution(states).entropy()

    def deterministic_action(self, states: torch.Tensor) -> torch.Tensor:
        concentration = self(states)
        return concentration / concentration.sum(dim=-1, keepdim=True)


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.model = MLP(state_dim + action_dim, hidden_dim, 1)

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.model(torch.cat([states, actions], dim=-1))


class QuantileQNetwork(nn.Module):
    """Distributional critic emitting M quantile atoms of the return distribution."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int,
        n_quantiles: int = 25,
        layer_norm: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_quantiles = n_quantiles
        self.model = MLP(state_dim + action_dim, hidden_dim, n_quantiles, layer_norm=layer_norm, dropout=dropout)

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.model(torch.cat([states, actions], dim=-1))
