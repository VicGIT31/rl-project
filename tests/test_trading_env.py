"""Unit tests for the trading environment."""

import numpy as np
import pytest

from rl_trading.envs import TradingEnv


@pytest.fixture
def prices():
    rng = np.random.default_rng(0)
    return 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(200))).astype(np.float32)


def test_reset_returns_observation_of_expected_shape(prices):
    env = TradingEnv(prices, window_size=20)
    obs, info = env.reset()
    assert obs.shape == (21,)  # 20 returns + current position
    assert info["position"] == 0.0


def test_step_reward_reflects_long_position(prices):
    env = TradingEnv(prices, window_size=20)
    env.reset()
    # Action 2 -> long. Reward should equal next return minus the entry cost.
    _, reward, _, _, info = env.step(2)
    assert info["position"] == 1.0
    expected = info["return"] - info["cost"]
    assert abs(reward - expected) < 1e-6


def test_flat_position_yields_only_cost(prices):
    env = TradingEnv(prices, window_size=20)
    env.reset()
    _, reward, _, _, info = env.step(1)  # stay flat
    assert info["position"] == 0.0
    assert reward == pytest.approx(0.0)


def test_episode_terminates(prices):
    env = TradingEnv(prices, window_size=20)
    env.reset()
    steps, done = 0, False
    while not done and steps < len(prices) + 5:
        _, _, terminated, truncated, _ = env.step(1)
        done = terminated or truncated
        steps += 1
    assert done


def test_short_series_raises():
    with pytest.raises(ValueError):
        TradingEnv(np.arange(5, dtype=np.float32), window_size=20)
