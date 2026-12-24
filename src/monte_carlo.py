"""Vectorized Monte Carlo simulation engine supporting GBM and Multivariate Student-t."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from src.data_loader import TRADING_DAYS_PER_YEAR, normalize_weights

DistributionType = Literal["normal", "student_t"]


@dataclass(frozen=True)
class ReturnStatistics:
    """Historical or stressed return parameters estimated from daily log returns."""

    tickers: list[str]
    log_returns: pd.DataFrame
    mean_daily_log: np.ndarray
    cov_daily: np.ndarray
    annualized_drift: np.ndarray
    cov_annualized: np.ndarray
    volatility_annualized: np.ndarray
    correlation_matrix: np.ndarray
    n_observations: int


@dataclass(frozen=True)
class StressConfig:
    """Parameters defining a hypothetical portfolio stress scenario."""

    enabled: bool = False
    name: str = "Baseline"
    volatility_multiplier: float = 1.0
    correlation_shift: float = 0.0  # 0.0 = unchanged, 1.0 = all correlations pushed to +1.0
    annual_drift_shock: float = 0.0  # Additive shift to annualized drift mu (e.g., -0.15)
    initial_drawdown_shock: float = 0.0  # Immediate market gap shock (e.g., -0.10 = -10%)

    def validate(self) -> None:
        """Validate stress scenario parameter bounds."""
        if self.volatility_multiplier < 0.0:
            raise ValueError("volatility_multiplier must be non-negative.")
        if not (0.0 <= self.correlation_shift <= 1.0):
            raise ValueError("correlation_shift must lie in [0.0, 1.0].")
        if not (-0.95 < self.initial_drawdown_shock <= 0.50):
            raise ValueError("initial_drawdown_shock must lie in (-0.95, 0.50].")


@dataclass(frozen=True)
class SimulationResult:
    """Output bundle from a portfolio Monte Carlo simulation run."""

    portfolio_paths: np.ndarray  # shape: (n_paths, horizon_days + 1)
    portfolio_terminal_returns: np.ndarray  # shape: (n_paths,)
    asset_terminal_returns: np.ndarray  # shape: (n_paths, n_assets)
    initial_investment: float
    horizon_days: int
    n_paths: int
    distribution: DistributionType
    degrees_of_freedom: float | None
    weights: np.ndarray
    tickers: list[str]
    seed: int | None
    applied_drift: np.ndarray
    applied_cov_annualized: np.ndarray
    cholesky_factor: np.ndarray
    stress_config: StressConfig
    asset_log_returns: np.ndarray | None = None  # shape: (n_paths, horizon_days, n_assets)


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily logarithmic returns ln(P_t / P_{t-1}) from price history."""
    if prices is None or prices.empty:
        raise ValueError("Price DataFrame must not be empty.")
    numeric = prices.astype(float)
    if (numeric <= 0.0).any().any():
        raise ValueError("All prices must be strictly positive to compute log returns.")
    log_rets = np.log(numeric / numeric.shift(1)).dropna(how="any")
    if log_rets.empty:
        raise ValueError("At least two aligned price observations are required.")
    return log_rets


def cov_to_corr(cov_matrix: np.ndarray) -> np.ndarray:
    """Convert a covariance matrix to a correlation matrix safely handling zero-vol assets."""
    cov = np.asarray(cov_matrix, dtype=float)
    std = np.sqrt(np.maximum(np.diag(cov), 0.0))
    n = cov.shape[0]
    corr = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                corr[i, j] = 1.0 if std[i] > 0.0 else 0.0
            elif std[i] > 0.0 and std[j] > 0.0:
                corr[i, j] = np.clip(cov[i, j] / (std[i] * std[j]), -1.0, 1.0)
            else:
                corr[i, j] = 0.0
    return corr


def estimate_return_statistics(prices: pd.DataFrame) -> ReturnStatistics:
    """Estimate daily and annualized return, drift, covariance, and correlation parameters.

    For geometric Brownian motion dS = mu S dt + sigma S dW, the daily log return has mean
    (mu - 0.5 * sigma^2) * dt and variance sigma^2 * dt. Therefore:
        mu_annualized = (mean(r_d) + 0.5 * var(r_d)) * 252
    """
    log_returns = compute_log_returns(prices)
    tickers = list(log_returns.columns)

    mean_daily_log = log_returns.mean(axis=0).to_numpy(dtype=float)
    cov_daily = log_returns.cov(ddof=1).to_numpy(dtype=float)
    if cov_daily.ndim == 0:
        cov_daily = np.array([[float(cov_daily)]], dtype=float)

    # Symmetrize to guard against floating-point asymmetry.
    cov_daily = 0.5 * (cov_daily + cov_daily.T)
    cov_annualized = cov_daily * TRADING_DAYS_PER_YEAR
    var_daily = np.maximum(np.diag(cov_daily), 0.0)
    annualized_drift = (mean_daily_log + 0.5 * var_daily) * TRADING_DAYS_PER_YEAR
    volatility_annualized = np.sqrt(np.maximum(np.diag(cov_annualized), 0.0))
    correlation_matrix = cov_to_corr(cov_annualized)

    return ReturnStatistics(
        tickers=tickers,
        log_returns=log_returns,
        mean_daily_log=mean_daily_log,
        cov_daily=cov_daily,
        annualized_drift=annualized_drift,
        cov_annualized=cov_annualized,
        volatility_annualized=volatility_annualized,
        correlation_matrix=correlation_matrix,
        n_observations=len(log_returns),
    )


def robust_cholesky(cov_matrix: np.ndarray, jitter: float = 1e-12) -> np.ndarray:
    """Compute a lower-triangular factor L satisfying L @ L.T ~= cov_matrix.

    Uses exact Cholesky decomposition for positive-definite inputs and falls back
    gracefully to eigenvalue-clipped PSD factorization for singular or zero-variance
    matrices (e.g., cash proxies or correlation shifted to 1.0).
    """
    cov = np.asarray(cov_matrix, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("cov_matrix must be a square 2D array.")
    cov_sym = 0.5 * (cov + cov.T)

    if np.allclose(cov_sym, 0.0, atol=1e-15):
        return np.zeros_like(cov_sym)

    try:
        return np.linalg.cholesky(cov_sym)
    except np.linalg.LinAlgError:
        pass

    # Retry with minimal diagonal jitter for numerically borderline PD matrices.
    eye = np.eye(cov_sym.shape[0], dtype=float)
    try:
        scale = max(float(np.max(np.diag(cov_sym))), 1.0)
        return np.linalg.cholesky(cov_sym + jitter * scale * eye)
    except np.linalg.LinAlgError:
        pass

    # Eigenvalue clipping fallback handles exact rank deficiency and zero-vol columns.
    eigvals, eigvecs = np.linalg.eigh(cov_sym)
    eigvals_clipped = np.maximum(eigvals, 0.0)
    return eigvecs * np.sqrt(eigvals_clipped)


def apply_stress_scenario(
    stats: ReturnStatistics, stress_config: StressConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform baseline annualized drift, covariance, and correlation under stress.

    Returns:
        Tuple of (stressed_drift, stressed_cov_annualized, stressed_corr_matrix).
    """
    stress_config.validate()
    if not stress_config.enabled:
        return (
            stats.annualized_drift.copy(),
            stats.cov_annualized.copy(),
            stats.correlation_matrix.copy(),
        )

    base_vol = stats.volatility_annualized.copy()
    stressed_vol = base_vol * stress_config.volatility_multiplier

    n = len(stats.tickers)
    base_corr = stats.correlation_matrix.copy()
    alpha = stress_config.correlation_shift
    target_ones = np.ones((n, n), dtype=float)

    # Blend correlations toward +1.0 while keeping zero-vol assets uncorrelated.
    stressed_corr = (1.0 - alpha) * base_corr + alpha * target_ones
    np.fill_diagonal(stressed_corr, 1.0)
    zero_vol_mask = stressed_vol <= 0.0
    if np.any(zero_vol_mask):
        stressed_corr[zero_vol_mask, :] = 0.0
        stressed_corr[:, zero_vol_mask] = 0.0

    stressed_cov = np.outer(stressed_vol, stressed_vol) * stressed_corr
    stressed_cov = 0.5 * (stressed_cov + stressed_cov.T)
    stressed_drift = stats.annualized_drift + stress_config.annual_drift_shock
    return stressed_drift, stressed_cov, stressed_corr


def sample_correlated_innovations(
    n_samples: int,
    cholesky_factor: np.ndarray,
    distribution: DistributionType = "normal",
    degrees_of_freedom: float = 5.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw correlated random vectors with zero mean and covariance L @ L.T.

    For Multivariate Student-t with nu > 2, raw Student-t draws are scaled by
    sqrt((nu - 2) / nu) so the covariance matches Normal GBM identically while
    introducing fat tails (excess kurtosis 6 / (nu - 4) for nu > 4).
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be strictly positive.")
    generator = rng if rng is not None else np.random.default_rng()
    n_assets = cholesky_factor.shape[0]

    z = generator.standard_normal(size=(n_samples, n_assets))
    if distribution == "normal":
        return z @ cholesky_factor.T

    if distribution == "student_t":
        if degrees_of_freedom <= 2.0:
            raise ValueError(
                "degrees_of_freedom must be strictly greater than 2 for finite variance."
            )
        chi2 = generator.chisquare(df=degrees_of_freedom, size=(n_samples, 1))
        # Normalize Student-t vector to unit covariance matrix before applying L.
        t_scale = np.sqrt((degrees_of_freedom - 2.0) / chi2)
        return (z * t_scale) @ cholesky_factor.T

    raise ValueError(f"Unsupported distribution '{distribution}'. Use 'normal' or 'student_t'.")


def run_monte_carlo_simulation(
    stats: ReturnStatistics,
    weights: np.ndarray | list[float],
    initial_investment: float = 100_000.0,
    horizon_days: int = 252,
    n_paths: int = 10_000,
    distribution: DistributionType = "normal",
    degrees_of_freedom: float = 5.0,
    stress_config: StressConfig | None = None,
    seed: int | None = 42,
    store_asset_log_returns: bool = False,
) -> SimulationResult:
    """Run vectorized correlated portfolio trajectory simulation.

    Uses exact buy-and-hold portfolio aggregation:
        V_t = V_0 * sum_i w_i * exp(cumulative_log_return_{i, t})

    Memory scales as O(n_paths * horizon_days) instead of O(n_paths * horizon_days * n_assets)
    unless store_asset_log_returns is explicitly enabled.
    """
    if initial_investment <= 0.0:
        raise ValueError("initial_investment must be strictly positive.")
    if not (1 <= horizon_days <= 2520):
        raise ValueError("horizon_days must be between 1 and 2520 trading days.")
    if not (100 <= n_paths <= 200_000):
        raise ValueError("n_paths must be between 100 and 200,000.")
    if distribution == "student_t" and degrees_of_freedom <= 2.0:
        raise ValueError("degrees_of_freedom must be strictly greater than 2.")

    w = normalize_weights(weights)
    if len(w) != len(stats.tickers):
        raise ValueError(
            f"Weight count ({len(w)}) does not match ticker count ({len(stats.tickers)})."
        )

    active_stress = stress_config if stress_config is not None else StressConfig()
    drift_ann, cov_ann, _ = apply_stress_scenario(stats, active_stress)

    dt = 1.0 / TRADING_DAYS_PER_YEAR
    vol_ann_sq = np.maximum(np.diag(cov_ann), 0.0)
    drift_step = (drift_ann - 0.5 * vol_ann_sq) * dt
    chol_daily = robust_cholesky(cov_ann * dt)

    rng = np.random.default_rng(seed)
    n_assets = len(stats.tickers)

    portfolio_paths = np.empty((n_paths, horizon_days + 1), dtype=float)
    portfolio_paths[:, 0] = initial_investment

    cum_log_returns = np.zeros((n_paths, n_assets), dtype=float)
    if active_stress.enabled and active_stress.initial_drawdown_shock != 0.0:
        gap_log_return = float(np.log(1.0 + active_stress.initial_drawdown_shock))
        cum_log_returns += gap_log_return

    asset_log_cube: np.ndarray | None = None
    if store_asset_log_returns:
        asset_log_cube = np.empty((n_paths, horizon_days, n_assets), dtype=float)

    for step in range(1, horizon_days + 1):
        innovations = sample_correlated_innovations(
            n_samples=n_paths,
            cholesky_factor=chol_daily,
            distribution=distribution,
            degrees_of_freedom=degrees_of_freedom,
            rng=rng,
        )
        step_log_rets = drift_step + innovations
        # Guard against rare numerical overflow for very low df Student-t extremes.
        step_log_rets = np.clip(step_log_rets, -10.0, 10.0)
        cum_log_returns += step_log_rets

        if asset_log_cube is not None:
            asset_log_cube[:, step - 1, :] = step_log_rets

        # Clip cumulative log returns strictly within float64 exp stability bounds.
        growth_factors = np.exp(np.clip(cum_log_returns, -50.0, 50.0))
        portfolio_paths[:, step] = initial_investment * (growth_factors @ w)

    final_growth_factors = np.exp(np.clip(cum_log_returns, -50.0, 50.0))
    asset_terminal_returns = final_growth_factors - 1.0
    portfolio_terminal_returns = (portfolio_paths[:, -1] / initial_investment) - 1.0

    return SimulationResult(
        portfolio_paths=portfolio_paths,
        portfolio_terminal_returns=portfolio_terminal_returns,
        asset_terminal_returns=asset_terminal_returns,
        initial_investment=float(initial_investment),
        horizon_days=int(horizon_days),
        n_paths=int(n_paths),
        distribution=distribution,
        degrees_of_freedom=float(degrees_of_freedom) if distribution == "student_t" else None,
        weights=w,
        tickers=list(stats.tickers),
        seed=seed,
        applied_drift=drift_ann,
        applied_cov_annualized=cov_ann,
        cholesky_factor=chol_daily,
        stress_config=active_stress,
        asset_log_returns=asset_log_cube,
    )
