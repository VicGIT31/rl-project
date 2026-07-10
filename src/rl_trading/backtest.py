"""Backtesting utilities to evaluate a trained policy out-of-sample."""

from __future__ import annotations

import numpy as np

from rl_trading import metrics
from rl_trading.envs import TradingEnv


def run_backtest(agent, env: TradingEnv) -> dict:
    """Roll a greedy policy through ``env`` and collect per-step results.

    Returns:
        A dictionary with the strategy and buy-and-hold log-return series
        together with the headline performance metrics of the strategy.
    """
    state, _ = env.reset()
    strategy_returns: list[float] = []
    buy_hold_returns: list[float] = []
    positions: list[float] = []

    done = False
    while not done:
        action = agent.act_greedy(state)
        state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        strategy_returns.append(reward)
        buy_hold_returns.append(info["return"])
        positions.append(info["position"])

    strategy = np.asarray(strategy_returns, dtype=np.float64)
    buy_hold = np.asarray(buy_hold_returns, dtype=np.float64)

    return {
        "strategy_returns": strategy,
        "buy_hold_returns": buy_hold,
        "positions": np.asarray(positions, dtype=np.float64),
        "strategy_metrics": metrics.summarize(strategy),
        "buy_hold_metrics": metrics.summarize(buy_hold),
    }


def format_report(result: dict) -> str:
    """Render a human-readable summary table of a backtest result."""
    s = result["strategy_metrics"]
    b = result["buy_hold_metrics"]
    lines = [
        "",
        "Backtest results (out-of-sample)",
        "-" * 52,
        f"{'Metric':<22}{'Strategy':>14}{'Buy & Hold':>16}",
        "-" * 52,
        f"{'Total return':<22}{s['total_return']:>13.1%}{b['total_return']:>16.1%}",
        f"{'Annualized return':<22}{s['annualized_return']:>13.1%}{b['annualized_return']:>16.1%}",
        f"{'Sharpe ratio':<22}{s['sharpe_ratio']:>14.2f}{b['sharpe_ratio']:>16.2f}",
        f"{'Max drawdown':<22}{s['max_drawdown']:>13.1%}{b['max_drawdown']:>16.1%}",
        "-" * 52,
    ]
    return "\n".join(lines)
