"""Financial performance metrics for evaluating a trading strategy."""

from __future__ import annotations

import numpy as np

TRADING_DAYS_PER_YEAR = 252


def equity_curve(log_returns: np.ndarray, initial_balance: float = 1.0) -> np.ndarray:
    """Build a portfolio value curve from a series of per-step log-returns."""
    return initial_balance * np.exp(np.cumsum(log_returns))


def total_return(log_returns: np.ndarray) -> float:
    """Total return over the whole period, as a fraction (0.25 == +25%)."""
    return float(np.exp(np.sum(log_returns)) - 1.0)


def annualized_return(log_returns: np.ndarray, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Compound annual growth rate implied by the return series."""
    if len(log_returns) == 0:
        return 0.0
    growth = np.exp(np.sum(log_returns))
    years = len(log_returns) / periods_per_year
    return float(growth ** (1.0 / years) - 1.0) if years > 0 else 0.0


def sharpe_ratio(
    log_returns: np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualized Sharpe ratio of a per-step return series."""
    if len(log_returns) < 2:
        return 0.0
    excess = log_returns - risk_free_rate / periods_per_year
    std = np.std(excess, ddof=1)
    if std == 0:
        return 0.0
    return float(np.mean(excess) / std * np.sqrt(periods_per_year))


def max_drawdown(log_returns: np.ndarray) -> float:
    """Maximum peak-to-trough decline of the equity curve, as a fraction."""
    curve = equity_curve(log_returns)
    running_max = np.maximum.accumulate(curve)
    drawdowns = curve / running_max - 1.0
    return float(drawdowns.min()) if len(drawdowns) else 0.0


def summarize(log_returns: np.ndarray) -> dict[str, float]:
    """Return a dictionary of the headline performance metrics."""
    return {
        "total_return": total_return(log_returns),
        "annualized_return": annualized_return(log_returns),
        "sharpe_ratio": sharpe_ratio(log_returns),
        "max_drawdown": max_drawdown(log_returns),
    }
