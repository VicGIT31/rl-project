"""Generate a self-contained HTML performance dashboard from a backtest.

The dashboard embeds its charts as inline SVG, so the resulting file has no
external dependencies and can be opened directly in any browser or served by
GitHub Pages.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from rl_trading import metrics

# Brand-neutral, colour-blind-safe palette.
_C_STRATEGY = "#4f7cff"
_C_BENCHMARK = "#9aa4b2"
_C_DRAWDOWN = "#ff5c7a"
_C_GRID = "rgba(128,128,128,0.18)"


def _polyline(values: np.ndarray, width: float, height: float, pad: float,
              vmin: float, vmax: float) -> str:
    """Map a series to an SVG polyline ``points`` string."""
    n = len(values)
    span = max(vmax - vmin, 1e-9)
    xs = np.linspace(pad, width - pad, n)
    ys = height - pad - (values - vmin) / span * (height - 2 * pad)
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))


def _area_path(values: np.ndarray, width: float, height: float, pad: float,
               vmin: float, vmax: float) -> str:
    """Build a filled area path for a series (used by the drawdown chart)."""
    n = len(values)
    span = max(vmax - vmin, 1e-9)
    xs = np.linspace(pad, width - pad, n)
    ys = height - pad - (values - vmin) / span * (height - 2 * pad)
    baseline = height - pad - (0.0 - vmin) / span * (height - 2 * pad)
    pts = " ".join(f"L{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    return f"M{xs[0]:.1f},{baseline:.1f} {pts} L{xs[-1]:.1f},{baseline:.1f} Z"


def _line_chart(series: dict[str, tuple[np.ndarray, str]], height: float = 260.0,
                width: float = 720.0) -> str:
    """Render multiple series as an overlaid SVG line chart."""
    pad = 24.0
    all_values = np.concatenate([v for v, _ in series.values()])
    vmin, vmax = float(all_values.min()), float(all_values.max())
    margin = (vmax - vmin) * 0.08 or 1.0
    vmin, vmax = vmin - margin, vmax + margin

    gridlines = []
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad + frac * (height - 2 * pad)
        gridlines.append(
            f'<line x1="{pad}" y1="{y:.1f}" x2="{width - pad}" y2="{y:.1f}" '
            f'stroke="{_C_GRID}" stroke-width="1" />'
        )

    polylines = []
    for label, (values, colour) in series.items():
        pts = _polyline(values, width, height, pad, vmin, vmax)
        polylines.append(
            f'<polyline fill="none" stroke="{colour}" stroke-width="2.2" '
            f'stroke-linejoin="round" points="{pts}" />'
        )

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'preserveAspectRatio="none" role="img">'
        + "".join(gridlines) + "".join(polylines) + "</svg>"
    )


def _drawdown_chart(equity: np.ndarray, height: float = 180.0, width: float = 720.0) -> str:
    """Render the underwater (drawdown) curve as a filled SVG area."""
    pad = 24.0
    running_max = np.maximum.accumulate(equity)
    dd = equity / running_max - 1.0
    vmin, vmax = float(dd.min()), 0.0
    margin = (vmax - vmin) * 0.08 or 0.01
    path = _area_path(dd, width, height, pad, vmin - margin, vmax + margin)
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'preserveAspectRatio="none" role="img">'
        f'<path d="{path}" fill="{_C_DRAWDOWN}" fill-opacity="0.18" '
        f'stroke="{_C_DRAWDOWN}" stroke-width="1.6" /></svg>'
    )


def _metric_card(label: str, value: str, positive: bool | None = None) -> str:
    tone = "" if positive is None else (" pos" if positive else " neg")
    return (
        f'<div class="card"><div class="card-label">{label}</div>'
        f'<div class="card-value{tone}">{value}</div></div>'
    )


def build_dashboard_html(result: dict, title: str = "PPO Trading Agent") -> str:
    """Assemble the full HTML dashboard document from a backtest result."""
    strat = result["strategy_returns"]
    bench = result["buy_hold_returns"]
    s = result["strategy_metrics"]
    b = result["buy_hold_metrics"]

    equity_strat = metrics.equity_curve(strat, initial_balance=1.0)
    equity_bench = metrics.equity_curve(bench, initial_balance=1.0)

    chart = _line_chart({
        "Strategy": (equity_strat, _C_STRATEGY),
        "Buy & Hold": (equity_bench, _C_BENCHMARK),
    })
    drawdown = _drawdown_chart(equity_strat)

    cards = "".join([
        _metric_card("Total return", f"{s['total_return']:.1%}", s["total_return"] > 0),
        _metric_card("Annualized", f"{s['annualized_return']:.1%}", s["annualized_return"] > 0),
        _metric_card("Sharpe ratio", f"{s['sharpe_ratio']:.2f}", s["sharpe_ratio"] > 1),
        _metric_card("Max drawdown", f"{s['max_drawdown']:.1%}", s["max_drawdown"] > -0.2),
        _metric_card("vs Buy & Hold", f"{s['total_return'] - b['total_return']:+.1%}",
                     s["total_return"] > b["total_return"]),
    ])

    return _HTML_TEMPLATE.format(
        title=title,
        cards=cards,
        chart=chart,
        drawdown=drawdown,
        c_strategy=_C_STRATEGY,
        c_benchmark=_C_BENCHMARK,
    )


def demo_result(seed: int = 42, n_days: int = 400) -> dict:
    """Produce a backtest-shaped result from a momentum baseline (numpy only).

    Used to render the dashboard without a trained PyTorch checkpoint, e.g. in
    CI or documentation builds.
    """
    from rl_trading.data import generate_synthetic_prices

    prices = generate_synthetic_prices(n_days, seed=seed).astype(np.float64)
    log_returns = np.diff(np.log(prices))

    # Simple momentum rule: go long/short based on the sign of a short SMA slope.
    window = 10
    signal = np.zeros_like(log_returns)
    for t in range(window, len(log_returns)):
        signal[t] = np.sign(log_returns[t - window:t].mean())
    cost = 1e-3 * np.abs(np.diff(np.concatenate([[0.0], signal])))
    strategy = signal * log_returns - cost

    return {
        "strategy_returns": strategy,
        "buy_hold_returns": log_returns,
        "strategy_metrics": metrics.summarize(strategy),
        "buy_hold_metrics": metrics.summarize(log_returns),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an HTML performance dashboard.")
    parser.add_argument("--checkpoint", default=None, help="Path to a trained PPO checkpoint.")
    parser.add_argument("--output", default="reports/dashboard.html")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.checkpoint:
        import torch  # noqa: F401  (only needed when loading a real agent)

        from rl_trading.agents import PPOAgent
        from rl_trading.config import Config
        from rl_trading.data import generate_synthetic_prices, train_test_split
        from rl_trading.backtest import run_backtest
        from rl_trading.envs import TradingEnv

        config = Config(seed=args.seed)
        prices = generate_synthetic_prices(config.n_days, seed=config.seed)
        _, test_prices = train_test_split(prices, config.train_split)
        env = TradingEnv(test_prices, config.window_size, config.transaction_cost)
        agent = PPOAgent(int(env.observation_space.shape[0]), int(env.action_space.n), config)
        agent.load(args.checkpoint)
        result = run_backtest(agent, env)
    else:
        result = demo_result(seed=args.seed)

    html = build_dashboard_html(result)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(html)
    print(f"Dashboard written to {args.output}")


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title} — Performance Dashboard</title>
<style>
  :root {{
    --bg: #0d1117; --panel: #161b22; --border: #262c36;
    --text: #e6edf3; --muted: #8b949e; --pos: #3fb950; --neg: #f85149;
  }}
  @media (prefers-color-scheme: light) {{
    :root {{
      --bg: #f6f8fa; --panel: #ffffff; --border: #d0d7de;
      --text: #1f2328; --muted: #656d76; --pos: #1a7f37; --neg: #cf222e;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 32px 20px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.5;
  }}
  .wrap {{ max-width: 820px; margin: 0 auto; }}
  header {{ margin-bottom: 24px; }}
  h1 {{ font-size: 1.5rem; margin: 0 0 4px; }}
  .subtitle {{ color: var(--muted); font-size: 0.9rem; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
            gap: 12px; margin-bottom: 28px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border);
           border-radius: 12px; padding: 14px 16px; }}
  .card-label {{ color: var(--muted); font-size: 0.75rem; text-transform: uppercase;
                 letter-spacing: 0.04em; }}
  .card-value {{ font-size: 1.5rem; font-weight: 650; margin-top: 6px; }}
  .card-value.pos {{ color: var(--pos); }}
  .card-value.neg {{ color: var(--neg); }}
  .panel {{ background: var(--panel); border: 1px solid var(--border);
            border-radius: 14px; padding: 18px 20px; margin-bottom: 20px; }}
  .panel h2 {{ font-size: 0.95rem; margin: 0 0 4px; }}
  .panel p {{ color: var(--muted); font-size: 0.82rem; margin: 0 0 14px; }}
  .legend {{ display: flex; gap: 18px; font-size: 0.82rem; color: var(--muted);
             margin-top: 10px; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%;
          margin-right: 6px; vertical-align: middle; }}
  footer {{ color: var(--muted); font-size: 0.78rem; text-align: center;
            margin-top: 28px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>📈 {title} — Performance Dashboard</h1>
    <div class="subtitle">Out-of-sample backtest · reinforcement learning trading agent</div>
  </header>

  <div class="cards">{cards}</div>

  <div class="panel">
    <h2>Cumulative performance</h2>
    <p>Growth of $1 invested — strategy versus a passive buy &amp; hold benchmark.</p>
    {chart}
    <div class="legend">
      <span><span class="dot" style="background:{c_strategy}"></span>Strategy</span>
      <span><span class="dot" style="background:{c_benchmark}"></span>Buy &amp; Hold</span>
    </div>
  </div>

  <div class="panel">
    <h2>Drawdown</h2>
    <p>Peak-to-trough decline of the strategy equity curve.</p>
    {drawdown}
  </div>

  <footer>Generated by <code>rl_trading.dashboard</code> · charts are inline SVG, no external assets.</footer>
</div>
</body>
</html>
"""


if __name__ == "__main__":
    main()
