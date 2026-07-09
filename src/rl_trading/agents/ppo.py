"""Proximal Policy Optimization (PPO) agent."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn, optim

from rl_trading.config import Config
from rl_trading.networks import ActorCritic


class RolloutBuffer:
    """Stores a fixed-length rollout and computes GAE advantages."""

    def __init__(self, length: int, state_dim: int, device: torch.device) -> None:
        self.device = device
        self.states = torch.zeros((length, state_dim), device=device)
        self.actions = torch.zeros(length, dtype=torch.long, device=device)
        self.log_probs = torch.zeros(length, device=device)
        self.rewards = torch.zeros(length, device=device)
        self.values = torch.zeros(length, device=device)
        self.dones = torch.zeros(length, device=device)
        self.length = length
        self._ptr = 0

    def add(self, state, action, log_prob, reward, value, done) -> None:
        i = self._ptr
        self.states[i] = state
        self.actions[i] = action
        self.log_probs[i] = log_prob
        self.rewards[i] = reward
        self.values[i] = value
        self.dones[i] = float(done)
        self._ptr += 1

    def reset(self) -> None:
        self._ptr = 0

    def compute_returns_and_advantages(
        self, last_value: torch.Tensor, gamma: float, gae_lambda: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generalized Advantage Estimation over the stored rollout."""
        advantages = torch.zeros(self.length, device=self.device)
        gae = 0.0
        for t in reversed(range(self.length)):
            next_value = last_value if t == self.length - 1 else self.values[t + 1]
            next_non_terminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            advantages[t] = gae
        returns = advantages + self.values
        return returns, advantages


class PPOAgent:
    """A PPO agent with a clipped surrogate objective and GAE.

    Args:
        state_dim: Dimensionality of the observation space.
        action_dim: Number of discrete actions.
        config: Hyperparameter configuration.
        device: Torch device the network lives on.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: Config,
        device: torch.device | None = None,
    ) -> None:
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = ActorCritic(state_dim, action_dim, config.hidden_sizes).to(self.device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=config.learning_rate)
        self.buffer = RolloutBuffer(config.rollout_length, state_dim, self.device)

    def collect_rollout(self, env, state: np.ndarray) -> np.ndarray:
        """Interact with ``env`` for ``rollout_length`` steps, filling the buffer."""
        self.buffer.reset()
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)

        for _ in range(self.config.rollout_length):
            action, log_prob, value = self.net.act(state_t.unsqueeze(0))
            next_state, reward, terminated, truncated, _ = env.step(int(action.item()))
            done = terminated or truncated

            self.buffer.add(state_t, action.squeeze(0), log_prob.squeeze(0), reward, value.squeeze(0), done)

            if done:
                next_state, _ = env.reset()
            state_t = torch.as_tensor(next_state, dtype=torch.float32, device=self.device)

        self._last_state = state_t
        return state_t.cpu().numpy()

    def update(self) -> dict[str, float]:
        """Run several epochs of minibatch PPO updates over the rollout."""
        cfg = self.config
        with torch.no_grad():
            _, last_value = self.net(self._last_state.unsqueeze(0))
        returns, advantages = self.buffer.compute_returns_and_advantages(
            last_value.squeeze(0), cfg.gamma, cfg.gae_lambda
        )
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        states = self.buffer.states
        actions = self.buffer.actions
        old_log_probs = self.buffer.log_probs

        indices = np.arange(cfg.rollout_length)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        n_updates = 0

        for _ in range(cfg.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, cfg.rollout_length, cfg.minibatch_size):
                batch = indices[start : start + cfg.minibatch_size]
                dist, values = self.net(states[batch])
                new_log_probs = dist.log_prob(actions[batch])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_log_probs - old_log_probs[batch])
                adv = advantages[batch]
                surrogate1 = ratio * adv
                surrogate2 = torch.clamp(ratio, 1 - cfg.clip_range, 1 + cfg.clip_range) * adv
                policy_loss = -torch.min(surrogate1, surrogate2).mean()
                value_loss = nn.functional.mse_loss(values, returns[batch])

                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                stats["policy_loss"] += policy_loss.item()
                stats["value_loss"] += value_loss.item()
                stats["entropy"] += entropy.item()
                n_updates += 1

        return {k: v / max(n_updates, 1) for k, v in stats.items()}

    @torch.no_grad()
    def act_greedy(self, state: np.ndarray) -> int:
        """Select the most probable action (used for evaluation)."""
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        dist, _ = self.net(state_t.unsqueeze(0))
        return int(dist.probs.argmax(dim=-1).item())

    def save(self, path: str) -> None:
        torch.save(self.net.state_dict(), path)

    def load(self, path: str) -> None:
        self.net.load_state_dict(torch.load(path, map_location=self.device))
