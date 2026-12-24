# Monte Carlo Portfolio Risk & Stress-Testing Engine

An end-to-end quantitative portfolio risk analytics application built in Python with NumPy, SciPy, Pandas, Plotly, and Streamlit. The engine simulates correlated multi-asset portfolio trajectories under both **Normal Geometric Brownian Motion (GBM)** and **Multivariate Student-t fat-tail dynamics**, compares four Value-at-Risk (VaR) methodologies, decomposes portfolio risk via Euler Component VaR, and supports interactive crisis stress testing.

## Features

- **Market Data Ingestion & Validation (`src/data_loader.py`):** Fetches adjusted close prices via `yfinance` for any user-selected ticker basket (default: `SPY` 30%, `QQQ` 25%, `TLT` 20%, `GLD` 10%, `NVDA` 15%). Validates positive prices, strips timezone offsets, removes duplicate timestamps, drops series with excessive missing observations, aligns trading calendars, caches validated datasets locally in Parquet (or CSV fallback), and provides deterministic calibrated synthetic fallback data for offline or rate-limited environments.
- **Vectorized Simulation Engine (`src/monte_carlo.py`):** Estimates daily log returns, annualized drift ($\mu$), annualized covariance ($\Sigma$), and correlation matrix ($R$). Runs vectorized correlated GBM via Cholesky decomposition ($LL^T = \Sigma$) with eigenvalue-clipped fallback for singular/zero-volatility matrices. Supports optional Multivariate Student-t innovations with configurable degrees of freedom ($\nu$) scaled to match GBM covariance while capturing leptokurtic tail crashes. Scales cleanly from 1,000 to 50,000 paths across 10 to 252 trading days with reproducible random seeds.
- **Risk, Performance & Stress Analytics (`src/risk_metrics.py`):** Calculates VaR and Expected Shortfall (CVaR) across four methodologies (Parametric Variance-Covariance, Historical Simulation, Normal Monte Carlo, and Student-t Monte Carlo) at 95% and 99% confidence levels. Computes expected annualized return, historical CAGR, annualized volatility, Sharpe ratio, Sortino ratio, diversification ratio, simulated maximum drawdown distributions, and exact additive Euler Component VaR. Includes crisis stress testing (volatility shock multiplier, correlation spike toward +1.0, annualized drift shock, and immediate market gap drawdown shock).
- **Interactive Dashboard (`app.py` & `src/visualizations.py`):** Dark-mode-first Streamlit and Plotly web interface organized across four analytical tabs:
  1. **Simulation & Tail Risk** -- KPI cards, percentile fan chart (5th/25th/50th/75th/95th) with sample paths, terminal wealth/return histogram with VaR/CVaR markers, and simulated max drawdown distribution.
  2. **VaR Methodology Comparison** -- Side-by-side table and grouped bar chart across Parametric, Historical, Normal MC, and Student-t MC VaR/CVaR, plus Normal vs. Student-t tail density overlay.
  3. **Asset Correlations & Diversification** -- Annotated baseline and stressed correlation heatmaps, Component VaR breakdown table, Capital Weight vs. Risk Contribution chart, and normalized historical performance plot.
  4. **Methodology & Math** -- Full mathematical formulation, Cholesky derivation, Student-t scaling, stress transformations, and model limitations comparison.

## Architecture

```mermaid
flowchart LR
    A["yfinance / Cache / Fallback"] --> B["src/data_loader.py\nValidation & Alignment"]
    B --> C["src/monte_carlo.py\nLog Returns, Cholesky, GBM & Student-t"]
    S["StressConfig\nVol / Corr / Drift / Gap"] --> C
    C --> D["src/risk_metrics.py\nVaR, CVaR, Drawdowns, Component VaR"]
    B --> D
    C --> E["src/visualizations.py\nDark-Mode Plotly Builders"]
    D --> E
    E --> F["app.py\nStreamlit Dashboard"]
```

## Quantitative Methodology

### 1. Daily Log Returns and Parameter Estimation

Given aligned adjusted close prices $P_{i,t}$, daily logarithmic returns are:

$$r_{i,t} = \ln\!\left(\frac{P_{i,t}}{P_{i,t-1}}\right)$$

With $\Delta t = 1 / 252$ trading years:

$$\hat{\mu}_i = 252\left(\bar{r}_{i,d} + \frac{1}{2}s_{i,d}^2\right), \qquad \Sigma = 252\,\Sigma_d$$

### 2. Correlated Geometric Brownian Motion

Each asset follows the coupled stochastic differential equation:

$$dS_{i,t} = \mu_i S_{i,t}\,dt + \sigma_i S_{i,t}\,dW_{i,t}$$

Factorizing daily covariance as $LL^T = \Sigma_d$, correlated discrete log-return steps are:

$$r_{i,t+\Delta t} = \left(\mu_i - \frac{1}{2}\sigma_i^2\right)\Delta t + (L\mathbf{z}_t)_i, \qquad \mathbf{z}_t \sim \mathcal{N}(\mathbf{0}, I_d)$$

Buy-and-hold portfolio wealth along every path is tracked exactly as:

$$V_t = V_0 \sum_{i=1}^{d} w_i \exp\!\left(\sum_{s=1}^{t} r_{i,s}\right)$$

### 3. Multivariate Student-t Fat-Tail Mode

To inject extreme tail risk while preserving the exact covariance structure $\Sigma_d$ for $\nu > 2$:

$$\tilde{\mathbf{t}} = \sqrt{\frac{\nu - 2}{u}}\,\mathbf{z}, \qquad u \sim \chi^2_\nu, \quad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, I_d)$$

The resulting innovation vector $L\tilde{\mathbf{t}}$ matches Normal GBM's covariance matrix identically while exhibiting excess kurtosis $6 / (\nu - 4)$ for $\nu > 4$.

### 4. Value-at-Risk (VaR), CVaR, and Component VaR

Using loss convention $L = -(V_T / V_0 - 1)$:

$$\text{VaR}_\alpha = \inf\{l \in \mathbb{R} : P(L \le l) \ge \alpha\}, \qquad \text{CVaR}_\alpha = \mathbb{E}[L \mid L \ge \text{VaR}_\alpha]$$

Under closed-form Parametric (Variance-Covariance) VaR with $R_p \sim \mathcal{N}(\mu_p, \sigma_p^2)$:

$$\text{VaR}_\alpha^{\text{param}} = -\mu_p + z_\alpha \sigma_p, \qquad \text{CVaR}_\alpha^{\text{param}} = -\mu_p + \sigma_p \frac{\phi(z_\alpha)}{1 - \alpha}$$

Euler risk decomposition allocates portfolio VaR additively across assets:

$$\text{ComponentVaR}_i = w_i \left(-\mu_i T + z_\alpha \frac{(\Sigma w)_i}{\sigma_p}\sqrt{T}\right), \qquad \sum_{i=1}^d \text{ComponentVaR}_i = \text{VaR}_\alpha^{\text{param}}$$

### 5. Stress-Testing Transformations

$$R_{\text{stress}} = (1 - \alpha_c) R + \alpha_c \mathbf{1}\mathbf{1}^T, \qquad \Sigma_{\text{stress}} = (k\,\text{diag}(\sigma))\,R_{\text{stress}}\,(k\,\text{diag}(\sigma))$$

where $k \ge 1$ is the volatility multiplier and $\alpha_c \in [0, 1]$ shifts correlations toward $+1.0$.

## Repository Structure

```text
MonteCarlo_PortfolioRisk/
├── .streamlit/
│   └── config.toml             # Dark-mode Streamlit configuration
├── app.py                      # Streamlit UI entry point
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # yfinance ingestion, validation, caching, offline fallback
│   ├── monte_carlo.py          # Vectorized GBM & Student-t simulation engine
│   ├── risk_metrics.py         # VaR, CVaR, drawdown, performance, Component VaR, stress
│   └── visualizations.py       # Reusable dark-mode Plotly figure builders
├── tests/
│   ├── __init__.py
│   ├── test_app_smoke.py       # Headless Streamlit AppTest smoke checks
│   ├── test_data_loader.py     # Unit tests for validation, caching, fallback
│   ├── test_monte_carlo.py     # Cholesky correlation, seed reproducibility, Student-t tails
│   ├── test_risk_metrics.py    # Mathematical invariants (CVaR >= VaR, zero-vol, Euler sum)
│   └── test_integration.py     # End-to-end pipeline & Plotly chart integration tests
├── Dockerfile                  # Lightweight container for live deployment
├── pyproject.toml              # Pytest and Ruff configuration
├── requirements.txt            # Pinned dependencies
├── version.md                  # Semantic version tracker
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
