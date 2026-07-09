"""A single-asset trading environment following the Gymnasium API."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Discrete actions map to a target market position.
_ACTION_TO_POSITION = {0: -1.0, 1: 0.0, 2: 1.0}  # short / flat / long


class TradingEnv(gym.Env):
    """A minimal, single-asset trading environment.

    At each step the agent observes a window of recent log-returns together with
    its current position, and chooses a target position (short, flat or long).
    The reward is the resulting change in log portfolio value, net of a
    transaction cost applied whenever the position changes.

    Args:
        prices: 1-D array of asset closing prices.
        window_size: Number of past log-returns included in each observation.
        transaction_cost: Proportional cost charged on position changes.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        prices: np.ndarray,
        window_size: int = 30,
        transaction_cost: float = 1e-3,
    ) -> None:
        super().__init__()
        if len(prices) <= window_size + 1:
            raise ValueError("Price series is too short for the given window size.")

        self.prices = np.asarray(prices, dtype=np.float32)
        self.window_size = window_size
        self.transaction_cost = transaction_cost

        # Pre-compute log-returns; index t is the return from t-1 to t.
        self.log_returns = np.diff(np.log(self.prices)).astype(np.float32)

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(window_size + 1,),
            dtype=np.float32,
        )

        self._start = window_size
        self._end = len(self.log_returns) - 1
        self._t = self._start
        self._position = 0.0

    def _get_observation(self) -> np.ndarray:
        window = self.log_returns[self._t - self.window_size : self._t]
        return np.concatenate([window, [self._position]]).astype(np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._t = self._start
        self._position = 0.0
        return self._get_observation(), {"position": self._position}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        target_position = _ACTION_TO_POSITION[int(action)]

        # Cost is charged proportionally to the traded volume.
        cost = self.transaction_cost * abs(target_position - self._position)
        self._position = target_position

        # Reward realised over the next period.
        next_return = float(self.log_returns[self._t])
        reward = self._position * next_return - cost

        self._t += 1
        terminated = self._t >= self._end
        truncated = False

        info = {"position": self._position, "return": next_return, "cost": cost}
        return self._get_observation(), reward, terminated, truncated, info
