"""Market data loading and synthetic price generation."""

from __future__ import annotations

import numpy as np


def generate_synthetic_prices(
    n_days: int,
    seed: int | None = None,
    mu: float = 0.05,
    sigma: float = 0.2,
    start_price: float = 100.0,
) -> np.ndarray:
    """Generate a synthetic daily price series via geometric Brownian motion.

    The series embeds mild momentum so that a well-trained agent can extract a
    signal, while remaining noisy enough to be non-trivial.

    Args:
        n_days: Number of daily closing prices to generate.
        seed: Optional seed for reproducibility.
        mu: Annualized drift.
        sigma: Annualized volatility.
        start_price: Initial price level.

    Returns:
        A 1-D array of closing prices of length ``n_days``.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0

    shocks = rng.normal(0.0, 1.0, size=n_days)
    # Inject a small autocorrelation to create exploitable momentum.
    momentum = np.zeros(n_days)
    for t in range(1, n_days):
        momentum[t] = 0.3 * momentum[t - 1] + shocks[t]

    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * momentum
    prices = start_price * np.exp(np.cumsum(log_returns))
    return prices.astype(np.float32)


def load_prices_from_csv(path: str, column: str = "Close") -> np.ndarray:
    """Load a price series from a CSV file (e.g. exported from Yahoo Finance).

    Args:
        path: Path to a CSV file containing a header row.
        column: Name of the column holding the closing prices.

    Returns:
        A 1-D array of closing prices.
    """
    import csv

    prices: list[float] = []
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or column not in reader.fieldnames:
            raise ValueError(f"Column {column!r} not found in {path!r}.")
        for row in reader:
            value = row[column]
            if value:
                prices.append(float(value))
    return np.asarray(prices, dtype=np.float32)


def train_test_split(prices: np.ndarray, train_ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """Chronologically split a price series into train and test segments."""
    split = int(len(prices) * train_ratio)
    return prices[:split], prices[split:]
