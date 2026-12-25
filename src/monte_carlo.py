"""Vectorized Monte Carlo simulation engine supporting GBM and Multivariate Student-t."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from src.data_loader import TRADING_DAYS_PER_YEAR, normalize_weights

DistributionType = Literal["normal", "student_t"]
CovarianceMethod = Literal["sample", "ledoit_wolf"]
RebalanceMode = Literal["buy_and_hold", "daily"]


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
    cov_method: CovarianceMethod = "sample"
    shrinkage_intensity: float = 0.0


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


# Centralized library of institutional stress-test presets shared by UI, matrix, and tests.
STRESS_PRESETS: dict[str, StressConfig] = {
    "2008 Credit Crisis": StressConfig(
        enabled=True,
        name="2008 Credit Crisis",
        volatility_multiplier=2.4,
        correlation_shift=0.75,
        annual_drift_shock=-0.25,
        initial_drawdown_shock=-0.15,
    ),
    "Volatility Spike (2x)": StressConfig(
        enabled=True,
        name="Volatility Spike (2x)",
        volatility_multiplier=2.0,
        correlation_shift=0.30,
        annual_drift_shock=0.0,
        initial_drawdown_shock=-0.05,
    ),
    "Correlation Breakdown": StressConfig(
        enabled=True,
        name="Correlation Breakdown",
        volatility_multiplier=1.4,
        correlation_shift=0.90,
        annual_drift_shock=-0.05,
        initial_drawdown_shock=0.0,
    ),
    "Prolonged Bear Market": StressConfig(
        enabled=True,
        name="Prolonged Bear Market",
        volatility_multiplier=1.6,
        correlation_shift=0.45,
        annual_drift_shock=-0.30,
        initial_drawdown_shock=-0.10,
    ),
    "Stagflation Shock": StressConfig(
        enabled=True,
        name="Stagflation Shock",
        volatility_multiplier=1.5,
        correlation_shift=0.60,
        annual_drift_shock=-0.18,
        initial_drawdown_shock=-0.08,
    ),
}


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
    use_antithetic: bool = False
    rebalance: RebalanceMode = "buy_and_hold"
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


def ledoit_wolf_covariance(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute analytical Ledoit-Wolf shrinkage covariance toward a scaled identity target.

    Shrinks the sample covariance matrix S toward F = mu_hat * I where
    mu_hat = trace(S) / p, minimizing expected Frobenius loss.

    Returns:
        Tuple of (shrunk_covariance, shrinkage_intensity_delta in [0, 1]).
    """
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("returns must be a 2D array with at least 2 observations.")
    n_samples, n_assets = x.shape
    xc = x - np.mean(x, axis=0, keepdims=True)
    # Use MLE covariance (1/n) for standard Ledoit-Wolf derivation.
    sample_cov = (xc.T @ xc) / n_samples
    sample_cov = 0.5 * (sample_cov + sample_cov.T)

    if n_assets == 1 or np.allclose(sample_cov, 0.0, atol=1e-18):
        return sample_cov, 0.0

    mu_target = float(np.trace(sample_cov) / n_assets)
    target = mu_target * np.eye(n_assets, dtype=float)

    diff = sample_cov - target
    delta_sq = float(np.sum(diff * diff))
    if delta_sq <= 1e-24:
        return sample_cov, 1.0

    # Estimate beta^2 = E[||x_t x_t^T - S||_F^2] / n^2
    row_norms_sq = np.sum(xc * xc, axis=1)
    # (1/n) * sum_t ||x_t x_t^T - S||_F^2 = (1/n) * sum_t ||x_t||^4 - ||S||_F^2
    s_norm_sq = float(np.sum(sample_cov * sample_cov))
    beta_sq = float(np.mean(row_norms_sq * row_norms_sq) - s_norm_sq) / n_samples
    beta_sq = float(min(max(beta_sq, 0.0), delta_sq))

    shrinkage = float(np.clip(beta_sq / delta_sq, 0.0, 1.0))
    shrunk = (1.0 - shrinkage) * sample_cov + shrinkage * target
    shrunk = 0.5 * (shrunk + shrunk.T)
    return shrunk, shrinkage


def estimate_return_statistics(
    prices: pd.DataFrame,
    cov_method: CovarianceMethod = "sample",
) -> ReturnStatistics:
    """Estimate daily and annualized return, drift, covariance, and correlation parameters.

    For geometric Brownian motion dS = mu S dt + sigma S dW, the daily log return has mean
    (mu - 0.5 * sigma^2) * dt and variance sigma^2 * dt. Therefore:
        mu_annualized = (mean(r_d) + 0.5 * var(r_d)) * 252
    """
    if cov_method not in ("sample", "ledoit_wolf"):
        raise ValueError(f"Unsupported cov_method '{cov_method}'. Use 'sample' or 'ledoit_wolf'.")

    log_returns = compute_log_returns(prices)
    tickers = list(log_returns.columns)

    mean_daily_log = log_returns.mean(axis=0).to_numpy(dtype=float)
    if cov_method == "ledoit_wolf":
        cov_daily, shrinkage = ledoit_wolf_covariance(log_returns.to_numpy(dtype=float))
    else:
        cov_daily = log_returns.cov(ddof=1).to_numpy(dtype=float)
        if cov_daily.ndim == 0:
            cov_daily = np.array([[float(cov_daily)]], dtype=float)
        shrinkage = 0.0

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
        cov_method=cov_method,
        shrinkage_intensity=shrinkage,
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

    eye = np.eye(cov_sym.shape[0], dtype=float)
    try:
        scale = max(float(np.max(np.diag(cov_sym))), 1.0)
        return np.linalg.cholesky(cov_sym + jitter * scale * eye)
    except np.linalg.LinAlgError:
        pass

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
    use_antithetic: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw correlated random vectors with zero mean and covariance L @ L.T.

    Supports optional antithetic variates (pairing z with -z) to reduce Monte Carlo
    sampling variance for symmetric distributions.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be strictly positive.")
    generator = rng if rng is not None else np.random.default_rng()
    n_assets = cholesky_factor.shape[0]

    if use_antithetic and n_samples >= 2:
        half = n_samples // 2
        z_half = generator.standard_normal(size=(half, n_assets))
        z = np.vstack([z_half, -z_half])
        if n_samples % 2 == 1:
            z = np.vstack([z, generator.standard_normal(size=(1, n_assets))])
    else:
        z = generator.standard_normal(size=(n_samples, n_assets))

    if distribution == "normal":
        return z @ cholesky_factor.T

    if distribution == "student_t":
        if degrees_of_freedom <= 2.0:
            raise ValueError(
                "degrees_of_freedom must be strictly greater than 2 for finite variance."
            )
        if use_antithetic and n_samples >= 2:
            half = n_samples // 2
            chi2_half = generator.chisquare(df=degrees_of_freedom, size=(half, 1))
            chi2 = np.vstack([chi2_half, chi2_half])
            if n_samples % 2 == 1:
                chi2 = np.vstack(
                    [chi2, generator.chisquare(df=degrees_of_freedom, size=(1, 1))]
                )
        else:
            chi2 = generator.chisquare(df=degrees_of_freedom, size=(n_samples, 1))
        t_scale = np.sqrt((degrees_of_freedom - 2.0) / chi2)
        return (z * t_scale) @ cholesky_factor.T

    raise ValueError(f"Unsupported distribution '{distribution}'. Use 'normal' or 'student_t'.")


def compute_var_mcse(
    terminal_returns: np.ndarray,
    confidence_level: float = 0.95,
) -> float:
    """Estimate the Monte Carlo standard error (MCSE) of empirical VaR.

    Uses the asymptotic quantile variance approximation:
        SE(q_alpha) = sqrt(alpha * (1 - alpha) / n) / f(q_alpha)
    where density f(q_alpha) is estimated via a local Gaussian kernel.
    """
    losses = -np.asarray(terminal_returns, dtype=float)
    losses = losses[np.isfinite(losses)]
    n = losses.size
    if n < 20:
        return 0.0
    std = float(np.std(losses, ddof=1))
    if std <= 1e-12:
        return 0.0
    q = float(np.quantile(losses, confidence_level))
    # Silverman bandwidth for density estimate at VaR quantile.
    bw = 1.06 * std * (n ** (-0.2))
    z = (losses - q) / bw
    density = float(np.mean(np.exp(-0.5 * z * z)) / (bw * np.sqrt(2.0 * np.pi)))
    if density <= 1e-12:
        return 0.0
    return float(np.sqrt(confidence_level * (1.0 - confidence_level) / n) / density)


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
    use_antithetic: bool = False,
    rebalance: RebalanceMode = "buy_and_hold",
    store_asset_log_returns: bool = False,
) -> SimulationResult:
    """Run vectorized correlated portfolio trajectory simulation.

    Supports two portfolio aggregation modes:
        - 'buy_and_hold': exact share-constant aggregation
              V_t = V_0 * sum_i w_i * exp(sum_{s<=t} r_{i,s})
        - 'daily': constant-mix daily rebalanced portfolio
              V_t = V_{t-1} * sum_i w_i * exp(r_{i,t})
    """
    if initial_investment <= 0.0:
        raise ValueError("initial_investment must be strictly positive.")
    if not (1 <= horizon_days <= 2520):
        raise ValueError("horizon_days must be between 1 and 2520 trading days.")
    if not (100 <= n_paths <= 200_000):
        raise ValueError("n_paths must be between 100 and 200,000.")
    if distribution == "student_t" and degrees_of_freedom <= 2.0:
        raise ValueError("degrees_of_freedom must be strictly greater than 2.")
    if rebalance not in ("buy_and_hold", "daily"):
        raise ValueError(f"Unsupported rebalance mode '{rebalance}'.")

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
    gap_multiplier = 1.0
    if active_stress.enabled and active_stress.initial_drawdown_shock != 0.0:
        gap_log_return = float(np.log(1.0 + active_stress.initial_drawdown_shock))
        cum_log_returns += gap_log_return
        gap_multiplier = 1.0 + active_stress.initial_drawdown_shock

    asset_log_cube: np.ndarray | None = None
    if store_asset_log_returns:
        asset_log_cube = np.empty((n_paths, horizon_days, n_assets), dtype=float)

    current_values = np.full(n_paths, initial_investment * gap_multiplier, dtype=float)

    for step in range(1, horizon_days + 1):
        innovations = sample_correlated_innovations(
            n_samples=n_paths,
            cholesky_factor=chol_daily,
            distribution=distribution,
            degrees_of_freedom=degrees_of_freedom,
            use_antithetic=use_antithetic,
            rng=rng,
        )
        step_log_rets = np.clip(drift_step + innovations, -10.0, 10.0)
        cum_log_returns += step_log_rets

        if asset_log_cube is not None:
            asset_log_cube[:, step - 1, :] = step_log_rets

        if rebalance == "buy_and_hold":
            growth_factors = np.exp(np.clip(cum_log_returns, -50.0, 50.0))
            portfolio_paths[:, step] = initial_investment * (growth_factors @ w)
        else:
            step_simple_growth = np.exp(np.clip(step_log_rets, -50.0, 50.0))
            current_values = current_values * (step_simple_growth @ w)
            portfolio_paths[:, step] = current_values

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
        use_antithetic=use_antithetic,
        rebalance=rebalance,
        asset_log_returns=asset_log_cube,
    )
