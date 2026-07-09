"""Actor-critic network used by the PPO agent."""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical


def _mlp(in_features: int, hidden_sizes: tuple[int, ...]) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    for hidden in hidden_sizes:
        layers.append(nn.Linear(in_features, hidden))
        layers.append(nn.Tanh())
        in_features = hidden
    return nn.Sequential(*layers), in_features


class ActorCritic(nn.Module):
    """A shared-torso actor-critic network for discrete action spaces.

    Args:
        state_dim: Dimensionality of the observation space.
        action_dim: Number of discrete actions.
        hidden_sizes: Sizes of the shared hidden layers.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_sizes: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__()
        self.torso, features = _mlp(state_dim, hidden_sizes)
        self.policy_head = nn.Linear(features, action_dim)
        self.value_head = nn.Linear(features, 1)

    def forward(self, state: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        """Return the action distribution and the state-value estimate."""
        features = self.torso(state)
        logits = self.policy_head(features)
        value = self.value_head(features).squeeze(-1)
        return Categorical(logits=logits), value

    @torch.no_grad()
    def act(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample an action and return ``(action, log_prob, value)``."""
        dist, value = self.forward(state)
        action = dist.sample()
        return action, dist.log_prob(action), value
