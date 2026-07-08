"""Unit tests for the financial performance metrics."""

import numpy as np

from rl_trading import metrics


def test_total_return_matches_compounded_growth():
    log_returns = np.log([1.10, 0.95, 1.05])  # +10%, -5%, +5%
    expected = 1.10 * 0.95 * 1.05 - 1.0
    assert metrics.total_return(log_returns) == np.float64(expected).item() or abs(
        metrics.total_return(log_returns) - expected
    ) < 1e-9


def test_equity_curve_is_monotone_for_positive_returns():
    log_returns = np.full(10, np.log(1.01))
    curve = metrics.equity_curve(log_returns)
    assert np.all(np.diff(curve) > 0)
    assert curve[-1] > 1.0


def test_sharpe_ratio_of_constant_returns_is_infinite_guarded():
    # Zero variance -> guarded to 0.0 rather than division by zero.
    assert metrics.sharpe_ratio(np.zeros(50)) == 0.0


def test_sharpe_ratio_positive_for_positive_drift():
    rng = np.random.default_rng(0)
    log_returns = 0.001 + 0.005 * rng.standard_normal(2520)
    assert metrics.sharpe_ratio(log_returns) > 0


def test_max_drawdown_is_non_positive():
    rng = np.random.default_rng(1)
    log_returns = 0.01 * rng.standard_normal(500)
    assert metrics.max_drawdown(log_returns) <= 0.0


def test_max_drawdown_known_case():
    # Up 20% then down 50%: peak-to-trough drawdown is exactly -50%.
    log_returns = np.log([1.20, 0.50])
    assert abs(metrics.max_drawdown(log_returns) - (-0.5)) < 1e-9


def test_summarize_returns_all_keys():
    result = metrics.summarize(np.log([1.01, 0.99, 1.02, 1.0]))
    assert set(result) == {"total_return", "annualized_return", "sharpe_ratio", "max_drawdown"}
