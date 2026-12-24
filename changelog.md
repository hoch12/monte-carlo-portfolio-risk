# Changelog

All notable changes to the Monte Carlo Portfolio Risk & Stress-Testing Engine are documented in this file.
Versioning follows [Semantic Versioning](https://semver.org/).

## [1.0.2] - 2026-12-24

### Changed
- Rebuilt local `.venv` with native Apple Silicon (`arm64`) binaries for all C-extension dependencies.
- Set `toolbarMode = "minimal"` under `[client]` in `.streamlit/config.toml` to hide the default Streamlit Deploy button and developer toolbar clutter.

## [1.0.1] - 2026-12-24

### Fixed
- Increased top padding on Streamlit `.block-container` so the dashboard header sits cleanly below the top toolbar.
- Equalized KPI card heights with flexbox layout and concise subtext so all six cards align visually.
- Formatted negative dollar values cleanly as `-$X` and deltas as `+$X` / `-$X` across KPI cards, tables, and info banners.
- Updated Tab 2 Student-t vs. Normal CVaR delta message to explain multi-step Central Limit Theorem convergence accurately when the finite-sample delta is non-positive.
- Adjusted the Tab 1 maximum drawdown chart title and height to align with the terminal histogram and avoid Plotly modebar overlap.
- Switched the Tab 4 model limitations matrix to `st.table` so full cell text wraps without horizontal scrolling.
- Corrected the Student-t covariance normalization prose in Tab 4 Section 3 to state `E[(nu - 2) / u] = 1`.

## [1.0.0] - 2026-12-24

### Added
- Data ingestion module (`src/data_loader.py`) with `yfinance` download, price validation, duplicate/non-positive handling, trading-calendar alignment, local Parquet/CSV caching, and calibrated synthetic fallback data.
- Vectorized simulation engine (`src/monte_carlo.py`) supporting correlated Geometric Brownian Motion (Cholesky decomposition with PSD fallback) and Multivariate Student-t fat-tail simulation with variance normalization.
- Risk and performance analytics (`src/risk_metrics.py`) computing Parametric, Historical Simulation, Normal Monte Carlo, and Student-t Monte Carlo VaR/CVaR, Sharpe ratio, Sortino ratio, diversification ratio, simulated maximum drawdown distributions, Euler Component VaR, and crisis stress transformations.
- Reusable dark-mode Plotly visualization builders (`src/visualizations.py`) for fan charts, terminal return/wealth histograms, drawdown distributions, VaR comparison bars, Student-t tail overlays, correlation heatmaps, weight vs. risk contribution charts, and normalized historical price plots.
- Interactive four-tab Streamlit dashboard (`app.py`) with portfolio weight allocation, simulation controls, stress-test presets, and full LaTeX methodology documentation.
- Unit, integration, and headless Streamlit smoke test suite (`tests/test_data_loader.py`, `tests/test_monte_carlo.py`, `tests/test_risk_metrics.py`, `tests/test_integration.py`, `tests/test_app_smoke.py`).
- Deployment and project configuration files (`Dockerfile`, `.streamlit/config.toml`, `pyproject.toml`, `requirements.txt`, `README.md`, `version.md`, `changelog.md`).
