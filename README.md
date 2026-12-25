# Monte Carlo Portfolio Risk & Stress-Testing Engine

An institutional-grade quantitative portfolio risk, stress-testing, backtesting, and optimization platform built in Python with NumPy, SciPy, Pandas, PyArrow, Plotly, and Streamlit.

## Capabilities (v2.0.0)

- **Market Data Ingestion & Presets (`src/data_loader.py`):**
  - Fetches adjusted close prices via `yfinance` with one-click institutional portfolio presets (`Default Growth & Hedge`, `Classic 60/40`, `All-Weather Parity`, `AI & Tech Concentration`, `Defensive Income`) or custom ticker/weight allocations.
  - Validates positive prices, strips timezones, removes duplicate dates, drops tickers with excessive missing observations, aligns trading calendars, performs atomic local Parquet/CSV caching with TTL, and falls back deterministically to calibrated synthetic data when offline or rate-limited.
- **Vectorized Simulation Engine (`src/monte_carlo.py`):**
  - Daily log-return parameter estimation with selectable **Sample Covariance** or **analytical Ledoit-Wolf Shrinkage Covariance**.
  - Correlated **Geometric Brownian Motion (GBM)** via Cholesky decomposition ($LL^T = \Sigma$) with eigenvalue-clipped PSD fallback for singular or zero-volatility matrices.
  - Covariance-normalized **Multivariate Student-t** fat-tail simulation with configurable degrees of freedom ($\nu$).
  - **Antithetic variates** variance reduction (`z` paired with `-z`), **Monte Carlo Standard Error (MCSE)** estimation for empirical VaR, and selectable **Buy & Hold** vs. **Daily Rebalanced** portfolio aggregation across 1,000 to 50,000 paths and 10 to 252 trading days.
- **Risk Analytics, Backtesting & Stress Lab (`src/risk_metrics.py`):**
  - Unified 4-methodology comparison across **Parametric (Variance-Covariance)**, **Historical Simulation**, **Normal Monte Carlo**, and **Student-t Monte Carlo** VaR and CVaR at 95% and 99% confidence levels.
  - **Rolling 1-day out-of-sample Parametric VaR Backtest** with **Kupiec Proportion of Failures (POF)** likelihood-ratio test, p-value, and Basel III traffic-light zone (`Green`, `Yellow`, `Red`).
  - Portfolio diagnostics: expected annualized return, historical CAGR, annualized volatility, Sharpe, Sortino, Calmar, diversification ratio, skewness, excess kurtosis, benchmark beta, and simulated max drawdown distributions.
  - Exact additive **Euler Component VaR & Component CVaR** decomposition.
  - **Multi-Scenario Crisis Stress Matrix** comparing Baseline against five built-in regimes (`2008 Credit Crisis`, `Volatility Spike (2x)`, `Correlation Breakdown`, `Prolonged Bear Market`, `Stagflation Shock`) plus interactive custom stress controls.
  - One-click **CSV VaR Report** and **JSON Risk Snapshot** exports.
- **Portfolio Optimization (`src/optimization.py`):**
  - Long-only SLSQP optimizers for **Global Minimum Variance (GMVP)**, **Maximum Sharpe Ratio (Tangency)**, and **Equal Risk Contribution (Risk Parity)**.
  - Traces the **Markowitz Efficient Frontier** curve alongside a 1,200-portfolio Dirichlet feasible cloud.
- **Interactive 6-Tab Dark-Mode Dashboard (`app.py` & `src/visualizations.py`):**
  1. **Simulation & Tail Risk** -- KPI cards with VaR MCSE, 7-metric performance strip, percentile fan chart, terminal wealth/return histogram, simulated max drawdowns, and CSV/JSON downloads.
  2. **VaR Comparison & Backtest** -- 4-methodology table and chart, Normal vs. Student-t tail overlay, Kupiec POF backtest with breach markers, historical underwater curve, and rolling annualized volatility.
  3. **Stress-Testing Lab** -- Multi-scenario crisis comparison chart and full matrix table.
  4. **Correlations & Diversification** -- Baseline/stressed correlation heatmaps, Euler Component VaR & CVaR breakdown, weight vs. risk share chart, and normalized historical performance.
  5. **Portfolio Optimization** -- Efficient frontier visualization, allocation metrics comparison, and optimal asset weights table.
  6. **Methodology & Math** -- Complete LaTeX specification covering shrinkage, Cholesky, antithetic variates, Student-t scaling, Kupiec POF, stress transforms, optimization objectives, and model limitations.

## Architecture

```mermaid
flowchart LR
    A["yfinance / Atomic Cache / Fallback"] --> B["src/data_loader.py\nPresets & Validation"]
    B --> C["src/monte_carlo.py\nLedoit-Wolf, Cholesky, Antithetic\nGBM & Student-t"]
    S["STRESS_PRESETS /\nCustom StressConfig"] --> C
    C --> D["src/risk_metrics.py\nVaR/CVaR, Backtest, Stress Matrix,\nEuler Component VaR/CVaR"]
    B --> D
    C --> O["src/optimization.py\nGMVP, Max Sharpe, Risk Parity,\nEfficient Frontier"]
    D --> E["src/visualizations.py\n13 Dark-Mode Plotly Builders"]
    O --> E
    E --> F["app.py\n6-Tab Streamlit Dashboard"]
```

## Quantitative Methodology

### 1. Log Returns & Ledoit-Wolf Shrinkage Covariance

$$r_{i,t} = \ln\!\left(\frac{P_{i,t}}{P_{i,t-1}}\right), \qquad \hat{\mu}_i = 252\left(\bar{r}_{i,d} + \frac{1}{2}s_{i,d}^2\right), \qquad \Sigma_{\text{LW}} = (1-\delta)S + \delta\left(\frac{\operatorname{tr}(S)}{p}\right)I_p$$

### 2. Correlated GBM, Antithetic Variates & Student-t

$$r_{i,t+\Delta t} = \left(\mu_i - \frac{1}{2}\sigma_i^2\right)\Delta t + (L\mathbf{z}_t)_i, \qquad L L^T = \Sigma_d$$

$$\tilde{\mathbf{t}} = \sqrt{\frac{\nu - 2}{u}}\,\mathbf{z}, \qquad u \sim \chi^2_\nu, \quad \mathbb{E}\!\left[\frac{\nu - 2}{u}\right] = 1$$

### 3. VaR, CVaR, Component VaR/CVaR & Kupiec POF Test

$$\text{VaR}_\alpha^{\text{param}} = -\mu_p + z_\alpha \sigma_p, \qquad \text{CVaR}_\alpha^{\text{param}} = -\mu_p + \sigma_p \frac{\phi(z_\alpha)}{1 - \alpha}$$

$$\text{LR}_{\text{POF}} = -2 \ln\!\left[\frac{(1-p)^{n-x}p^x}{(1-\hat{p})^{n-x}\hat{p}^x}\right] \sim \chi^2_1$$

### 4. Portfolio Optimization Objectives

$$\min_w \; w^T \Sigma w \;\text{ (GMVP)}, \qquad \max_w \; \frac{w^T\mu - r_f}{\sqrt{w^T\Sigma w}} \;\text{ (Tangency)}, \qquad \min_w \sum_{i=1}^n \left(\frac{w_i(\Sigma w)_i}{w^T\Sigma w} - \frac{1}{n}\right)^2 \;\text{ (Risk Parity)}$$

## Repository Structure

```text
MonteCarlo_PortfolioRisk/
├── .github/workflows/ci.yml    # GitHub Actions CI (Python 3.11-3.13, Ruff, pytest)
├── .streamlit/config.toml      # Dark theme & minimal viewer toolbar
├── app.py                      # 6-tab Streamlit UI entry point
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # yfinance ingestion, presets, validation, atomic cache
│   ├── monte_carlo.py          # Vectorized GBM, Student-t, Ledoit-Wolf, antithetic
│   ├── optimization.py         # GMVP, Max Sharpe, Risk Parity, Efficient Frontier
│   ├── risk_metrics.py         # VaR/CVaR, Kupiec backtest, stress matrix, JSON export
│   └── visualizations.py       # 13 reusable dark-mode Plotly figure builders
├── tests/
│   ├── __init__.py
│   ├── test_app_smoke.py       # Headless Streamlit AppTest smoke checks
│   ├── test_data_loader.py     # Validation, atomic cache, presets, fallback tests
│   ├── test_integration.py     # Full pipeline & all 13 chart builder tests
│   ├── test_monte_carlo.py     # Cholesky, Student-t, Ledoit-Wolf, antithetic, rebalance
│   ├── test_optimization.py    # GMVP, Max Sharpe, Risk Parity, frontier invariants
│   └── test_risk_metrics.py    # VaR/CVaR invariants, Euler sum, Kupiec, stress matrix
├── Dockerfile                  # Lightweight container for deployment
├── pyproject.toml              # Pytest & Ruff configuration
├── requirements.txt            # Pinned runtime dependencies
├── version.md                  # Semantic version tracker (2.0.0)
├── changelog.md                # Release changelog
└── README.md                   # Documentation
```

## Quick Start

### Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens at `http://localhost:8501`.

### Docker Deployment

```bash
docker build -t monte-carlo-portfolio-risk .
docker run --rm -p 8501:8501 monte-carlo-portfolio-risk
```

### Testing and Linting

```bash
pytest
ruff check src tests app.py
```

## License

MIT License
