"""Typed hyperparameter configuration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Config:
    """Hyperparameters controlling the environment, agent and training.

    Defaults train a profitable PPO agent on the bundled synthetic market;
    override any of them from the command line via :mod:`rl_trading.train`.
    """

    # Reproducibility
    seed: int = 42

    # Environment
    window_size: int = 30
    transaction_cost: float = 1e-3
    initial_balance: float = 10_000.0

    # Data
    n_days: int = 2_000
    train_split: float = 0.8

    # PPO training
    total_steps: int = 200_000
    rollout_length: int = 2_048
    update_epochs: int = 10
    minibatch_size: int = 256

    # PPO objective
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    learning_rate: float = 3e-4

    # Network
    hidden_sizes: tuple[int, ...] = (128, 128)

    # Bookkeeping
    checkpoint_dir: str = "checkpoints"
    log_interval: int = 5
