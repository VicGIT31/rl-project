<div align="center">

# 📈 RL Trading Agent — Deep Reinforcement Learning for Algorithmic Trading

**A Proximal Policy Optimization (PPO) agent, implemented from scratch in PyTorch, that learns to trade a single asset — with a full backtesting suite and an auto-generated performance dashboard.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29-0081A5)](https://gymnasium.farama.org/)
[![CI](https://github.com/VicGIT31/rl-project/actions/workflows/ci.yml/badge.svg)](https://github.com/VicGIT31/rl-project/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

</div>

---

## ✨ Highlights

- 🧠 **PPO from scratch** — clipped surrogate objective, Generalized Advantage Estimation (GAE), an actor-critic network, and mini-batch updates. No black-box RL library.
- 🏦 **Custom trading environment** following the **Gymnasium** API (short / flat / long) with realistic transaction costs.
- 📊 **Quant-grade evaluation** — out-of-sample backtest reporting **Sharpe ratio**, **max drawdown**, annualized return and a buy-and-hold benchmark.
- 🖥️ **Zero-dependency HTML dashboard** — equity curve, drawdown and KPI cards rendered as inline SVG (see [`reports/dashboard.html`](reports/dashboard.html)).
- ⚙️ **Reproducible & tested** — deterministic seeding, unit tests, and GitHub Actions CI.

## 📊 Sample results *(synthetic market, out-of-sample)*

| Metric            | Strategy | Buy & Hold |
| ----------------- | :------: | :--------: |
| Total return      |  +14.9%  |   +0.7%    |
| Annualized return |  +9.1%   |   +0.5%    |
| **Sharpe ratio**  | **0.44** |    0.02    |
| Max drawdown      |  −20.3%  |   −29.3%   |

> Numbers are produced by `rl_trading.dashboard` on a reproducible synthetic series (`--seed 42`). Plug in your own price data to evaluate on real markets.

## 🚀 Quickstart

```bash
# 1. Clone
git clone https://github.com/VicGIT31/rl-project.git
cd rl-project

# 2. Install
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

# 3. Train the agent (synthetic market)
python -m rl_trading.train --steps 200000

# 4. Generate the performance dashboard
python -m rl_trading.dashboard --output reports/dashboard.html
# open reports/dashboard.html in your browser
```

## 🗂️ Project structure

```
rl-project/
├── src/rl_trading/
│   ├── agents/ppo.py        # PPO agent: rollout buffer, GAE, clipped update
│   ├── envs/trading_env.py  # Gymnasium single-asset trading environment
│   ├── networks.py          # Actor-critic network
│   ├── data.py              # Synthetic GBM prices + CSV loader
│   ├── metrics.py           # Sharpe, drawdown, returns
│   ├── backtest.py          # Out-of-sample evaluation
│   ├── dashboard.py         # Self-contained HTML/SVG dashboard
│   ├── train.py             # Training loop + CLI
│   └── config.py            # Typed hyperparameters
├── tests/                   # Unit tests
├── reports/dashboard.html   # Generated performance dashboard
├── .github/workflows/       # CI + automated daily dashboard refresh
├── pyproject.toml
└── requirements.txt
```

## 🧩 How it works

The agent observes a rolling window of recent log-returns plus its current position, and
outputs a target position (**short −1**, **flat 0**, **long +1**). Its reward is the realized
change in log portfolio value, net of transaction costs:

$$ r_t = \text{position}_t \cdot \log\frac{P_{t+1}}{P_t} \;-\; c \cdot |\text{position}_t - \text{position}_{t-1}| $$

**PPO** optimizes the policy with a clipped surrogate objective, keeping each update close to the
previous policy for stability, while **GAE** provides low-variance advantage estimates:

$$ L^{\text{CLIP}}(\theta) = \mathbb{E}_t\Big[\min\big(\rho_t A_t,\; \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon) A_t\big)\Big], \quad \rho_t = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_\text{old}}(a_t|s_t)} $$

## 🛣️ Roadmap

- [ ] Multi-asset portfolio allocation
- [ ] Real market data ingestion (Yahoo Finance / CSV)
- [ ] Continuous position sizing (SAC / DDPG)
- [ ] Risk-adjusted reward shaping (differential Sharpe)
- [ ] GitHub Pages deployment of the live dashboard

## ⚠️ Disclaimer

This project is for **research and educational purposes only**. It is trained on synthetic data
and is **not** financial advice. Past (or simulated) performance does not guarantee future results.

## 📜 License

Distributed under the MIT License. See [`LICENSE`](LICENSE).
