"""Training loop and command-line entry point."""

from __future__ import annotations

import argparse
import os
import random

import numpy as np
import torch

from rl_trading.agents import PPOAgent
from rl_trading.backtest import format_report, run_backtest
from rl_trading.config import Config
from rl_trading.data import generate_synthetic_prices, train_test_split
from rl_trading.envs import TradingEnv


def set_seed(seed: int) -> None:
    """Seed every source of randomness for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(config: Config) -> PPOAgent:
    """Train a PPO trading agent and evaluate it out-of-sample."""
    set_seed(config.seed)

    prices = generate_synthetic_prices(config.n_days, seed=config.seed)
    train_prices, test_prices = train_test_split(prices, config.train_split)

    train_env = TradingEnv(train_prices, config.window_size, config.transaction_cost)
    state_dim = int(train_env.observation_space.shape[0])
    action_dim = int(train_env.action_space.n)
    agent = PPOAgent(state_dim, action_dim, config)

    os.makedirs(config.checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(config.checkpoint_dir, "ppo_trading.pt")

    state, _ = train_env.reset()
    n_updates = config.total_steps // config.rollout_length

    for update in range(1, n_updates + 1):
        state = agent.collect_rollout(train_env, state)
        stats = agent.update()

        if update % config.log_interval == 0 or update == n_updates:
            mean_reward = float(agent.buffer.rewards.mean().item())
            print(
                f"Update {update:3d}/{n_updates} | "
                f"avg step reward {mean_reward:+.5f} | "
                f"policy loss {stats['policy_loss']:+.4f} | "
                f"entropy {stats['entropy']:.3f}"
            )

    agent.save(checkpoint_path)
    print(f"\nSaved checkpoint to {checkpoint_path}")

    test_env = TradingEnv(test_prices, config.window_size, config.transaction_cost)
    result = run_backtest(agent, test_env)
    print(format_report(result))

    return agent


def parse_args(argv: list[str] | None = None) -> Config:
    """Build a :class:`Config` from command-line arguments."""
    defaults = Config()
    parser = argparse.ArgumentParser(description="Train a PPO trading agent.")
    parser.add_argument("--steps", dest="total_steps", type=int, default=defaults.total_steps)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--lr", dest="learning_rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--gamma", type=float, default=defaults.gamma)
    parser.add_argument("--window", dest="window_size", type=int, default=defaults.window_size)
    args = parser.parse_args(argv)
    return Config(
        total_steps=args.total_steps,
        seed=args.seed,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        window_size=args.window_size,
    )


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
