"""Value-at-Risk, CVaR, drawdown, performance, Component VaR, and stress analytics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.data_loader import TRADING_DAYS_PER_YEAR, normalize_weights
from src.monte_carlo import ReturnStatistics, SimulationResult, StressConfig, apply_stress_scenario


@dataclass(frozen=True)
class VaRResult:
    """Loss-convention VaR and Expected Shortfall (CVaR) estimate.

    Positive values represent losses (e.g., var_pct = 0.08 indicates an 8% loss).
    Negative values indicate that even the tail threshold lies in positive-return territory.
    """

    method: str
    confidence_level: float
    horizon_days: int
    var_pct: float
    cvar_pct: float
    var_dollar: float
    cvar_dollar: float
    note: str = ""


@dataclass(frozen=True)
class DrawdownSummary:
    """Distribution summary of maximum drawdowns across simulated paths."""

    max_drawdowns: np.ndarray
    mean_max_drawdown: float
    median_max_drawdown: float
    p95_max_drawdown: float
    worst_max_drawdown: float


@dataclass(frozen=True)
class PerformanceSummary:
    """Portfolio risk-adjusted return and simulated terminal wealth metrics."""

    expected_annual_return: float
    historical_cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    diversification_ratio: float
    expected_terminal_value: float
    median_terminal_value: float
    terminal_value_std: float
    probability_of_loss: float
    drawdowns: DrawdownSummary


def compute_empirical_var_cvar(
    terminal_returns: np.ndarray,
    initial_investment: float,
    confidence_level: float = 0.95,
    horizon_days: int = 252,
    method: str = "Monte Carlo",
    note: str = "",
) -> VaRResult:
    """Compute empirical VaR and CVaR from simulated or historical simple returns.

    Using signed loss L = -R ensures the fundamental coherence invariant
    CVaR_alpha >= VaR_alpha holds for every non-empty sample, including zero-variance
    and strictly positive return distributions.
    """
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must lie strictly between 0 and 1.")
    rets = np.asarray(terminal_returns, dtype=float)
    rets = rets[np.isfinite(rets)]
    if rets.size == 0:
        raise ValueError("terminal_returns must contain at least one finite observation.")

    losses = -rets
    var_pct = float(np.quantile(losses, confidence_level))
    tail_losses = losses[losses >= var_pct - 1e-15]
    cvar_pct = float(np.mean(tail_losses)) if tail_losses.size > 0 else var_pct
    # Enforce numerical guard against floating-point rounding below var_pct.
    cvar_pct = max(cvar_pct, var_pct)

    return VaRResult(
        method=method,
        confidence_level=float(confidence_level),
        horizon_days=int(horizon_days),
        var_pct=var_pct,
        cvar_pct=cvar_pct,
        var_dollar=var_pct * initial_investment,
        cvar_dollar=cvar_pct * initial_investment,
        note=note,
    )


def compute_parametric_var_cvar(
    stats: ReturnStatistics,
    weights: Sequence[float] | np.ndarray,
    initial_investment: float,
    confidence_level: float = 0.95,
    horizon_days: int = 252,
    stress_config: StressConfig | None = None,
    method: str = "Parametric (Var-Cov)",
) -> VaRResult:
    """Compute closed-form normal Variance-Covariance VaR and CVaR.

    Under horizon return R_p ~ N(mu_p, sigma_p^2):
        VaR_alpha  = -mu_p + z_alpha * sigma_p
        CVaR_alpha = -mu_p + sigma_p * phi(z_alpha) / (1 - alpha)
    """
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must lie strictly between 0 and 1.")
    w = normalize_weights(weights)

    if stress_config is not None and stress_config.enabled:
        drift_ann, cov_ann, _ = apply_stress_scenario(stats, stress_config)
        gap_shock = stress_config.initial_drawdown_shock
        note = f"Stressed ({stress_config.name})"
    else:
        drift_ann = stats.annualized_drift
        cov_ann = stats.cov_annualized
        gap_shock = 0.0
        note = "Closed-form normal approximation"

    t_years = horizon_days / TRADING_DAYS_PER_YEAR
    mu_p = float(w @ drift_ann) * t_years
    var_p = float(w @ cov_ann @ w) * t_years
    sigma_p = float(np.sqrt(max(var_p, 0.0)))

    z_alpha = float(norm.ppf(confidence_level))
    es_multiplier = float(norm.pdf(z_alpha) / (1.0 - confidence_level))

    var_pct = -mu_p + z_alpha * sigma_p - gap_shock
    cvar_pct = -mu_p + es_multiplier * sigma_p - gap_shock
    cvar_pct = max(cvar_pct, var_pct)

    return VaRResult(
        method=method,
        confidence_level=float(confidence_level),
        horizon_days=int(horizon_days),
        var_pct=var_pct,
        cvar_pct=cvar_pct,
        var_dollar=var_pct * initial_investment,
        cvar_dollar=cvar_pct * initial_investment,
        note=note,
    )


def compute_historical_var_cvar(
    prices: pd.DataFrame,
    weights: Sequence[float] | np.ndarray,
    initial_investment: float,
    confidence_level: float = 0.95,
    horizon_days: int = 252,
    min_rolling_samples: int = 30,
    method: str = "Historical Simulation",
) -> VaRResult:
    """Compute Historical Simulation VaR and CVaR from aligned price history.

    Uses rolling horizon_days buy-and-hold portfolio returns when sufficient history
    is available; otherwise falls back to square-root-of-time scaled daily returns.
    """
    if prices is None or prices.empty:
        raise ValueError("prices DataFrame must not be empty.")
    w = normalize_weights(weights)
    if len(w) != prices.shape[1]:
        raise ValueError("Weight length must match number of price columns.")

    numeric_prices = prices.astype(float)
    if len(numeric_prices) > horizon_days + min_rolling_samples:
        rolling_asset_growth = numeric_prices / numeric_prices.shift(horizon_days)
        rolling_asset_returns = (rolling_asset_growth - 1.0).dropna(how="any")
        rolling_portfolio_returns = rolling_asset_returns.to_numpy(dtype=float) @ w
        note = f"Rolling {horizon_days}-day empirical windows (n={len(rolling_portfolio_returns)})"
        return compute_empirical_var_cvar(
            terminal_returns=rolling_portfolio_returns,
            initial_investment=initial_investment,
            confidence_level=confidence_level,
            horizon_days=horizon_days,
            method=method,
            note=note,
        )

    daily_returns = numeric_prices.pct_change().dropna(how="any").to_numpy(dtype=float) @ w
    daily_res = compute_empirical_var_cvar(
        terminal_returns=daily_returns,
        initial_investment=initial_investment,
        confidence_level=confidence_level,
        horizon_days=1,
        method=method,
    )
    scale = float(np.sqrt(horizon_days))
    var_pct = daily_res.var_pct * scale
    cvar_pct = max(daily_res.cvar_pct * scale, var_pct)
    note = f"sqrt(T)-scaled daily history (n={len(daily_returns)})"
    return VaRResult(
        method=method,
        confidence_level=float(confidence_level),
        horizon_days=int(horizon_days),
        var_pct=var_pct,
        cvar_pct=cvar_pct,
        var_dollar=var_pct * initial_investment,
        cvar_dollar=cvar_pct * initial_investment,
        note=note,
    )


def compute_max_drawdowns(portfolio_paths: np.ndarray) -> DrawdownSummary:
    """Compute maximum peak-to-trough drawdown across every simulated trajectory."""
    paths = np.asarray(portfolio_paths, dtype=float)
    if paths.ndim != 2 or paths.shape[0] == 0 or paths.shape[1] < 2:
        raise ValueError("portfolio_paths must be a 2D array with shape (n_paths, n_steps >= 2).")

    running_max = np.maximum.accumulate(paths, axis=1)
    safe_running_max = np.where(running_max > 0.0, running_max, 1.0)
    drawdowns = (running_max - paths) / safe_running_max
    drawdowns = np.clip(drawdowns, 0.0, 1.0)
    max_dd = np.max(drawdowns, axis=1)

    return DrawdownSummary(
        max_drawdowns=max_dd,
        mean_max_drawdown=float(np.mean(max_dd)),
        median_max_drawdown=float(np.median(max_dd)),
        p95_max_drawdown=float(np.quantile(max_dd, 0.95)),
        worst_max_drawdown=float(np.max(max_dd)),
    )


def compute_performance_summary(
    stats: ReturnStatistics,
    prices: pd.DataFrame,
    simulation: SimulationResult,
    risk_free_rate: float = 0.04,
) -> PerformanceSummary:
    """Compute portfolio annualized return, volatility, Sharpe, Sortino, and drawdowns."""
    w = simulation.weights
    drift_ann = simulation.applied_drift
    cov_ann = simulation.applied_cov_annualized

    expected_annual_return = float(w @ drift_ann)
    port_var = float(w @ cov_ann @ w)
    annualized_volatility = float(np.sqrt(max(port_var, 0.0)))

    # Historical buy-and-hold portfolio series for CAGR and Sortino downside deviation.
    norm_prices = prices.astype(float) / prices.astype(float).iloc[0]
    hist_port_values = norm_prices.to_numpy(dtype=float) @ w
    hist_daily_rets = np.diff(hist_port_values) / hist_port_values[:-1]
    n_days = max(len(hist_daily_rets), 1)
    years_elapsed = n_days / TRADING_DAYS_PER_YEAR
    historical_cagr = float((hist_port_values[-1]) ** (1.0 / years_elapsed) - 1.0)

    if annualized_volatility > 1e-12:
        sharpe_ratio = float((expected_annual_return - risk_free_rate) / annualized_volatility)
    else:
        sharpe_ratio = 0.0

    daily_mar = risk_free_rate / TRADING_DAYS_PER_YEAR
    downside_diff = np.minimum(hist_daily_rets - daily_mar, 0.0)
    downside_dev_ann = float(np.sqrt(np.mean(downside_diff**2)) * np.sqrt(TRADING_DAYS_PER_YEAR))
    if downside_dev_ann > 1e-12:
        sortino_ratio = float((expected_annual_return - risk_free_rate) / downside_dev_ann)
    else:
        sortino_ratio = 0.0

    asset_vols = np.sqrt(np.maximum(np.diag(cov_ann), 0.0))
    weighted_avg_vol = float(w @ asset_vols)
    if annualized_volatility > 1e-12:
        diversification_ratio = float(weighted_avg_vol / annualized_volatility)
    else:
        diversification_ratio = 1.0

    terminal_values = simulation.portfolio_paths[:, -1]
    drawdowns = compute_max_drawdowns(simulation.portfolio_paths)

    return PerformanceSummary(
        expected_annual_return=expected_annual_return,
        historical_cagr=historical_cagr,
        annualized_volatility=annualized_volatility,
        sharpe_ratio=sharpe_ratio,
        sortino_ratio=sortino_ratio,
        diversification_ratio=diversification_ratio,
        expected_terminal_value=float(np.mean(terminal_values)),
        median_terminal_value=float(np.median(terminal_values)),
        terminal_value_std=float(np.std(terminal_values, ddof=1)),
        probability_of_loss=float(np.mean(simulation.portfolio_terminal_returns < 0.0)),
        drawdowns=drawdowns,
    )


def compute_component_var(
    stats: ReturnStatistics,
    weights: Sequence[float] | np.ndarray,
    initial_investment: float,
    confidence_level: float = 0.95,
    horizon_days: int = 252,
    stress_config: StressConfig | None = None,
) -> pd.DataFrame:
    """Compute Euler decomposition of portfolio volatility and Parametric VaR.

    Guarantees:
        sum(component_vol) == portfolio_vol
        sum(component_var_pct) == parametric_var_pct (excluding instantaneous gap shock)
    """
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must lie strictly between 0 and 1.")
    w = normalize_weights(weights)
    if len(w) != len(stats.tickers):
        raise ValueError("Weight length must match number of tickers.")

    if stress_config is not None and stress_config.enabled:
        drift_ann, cov_ann, _ = apply_stress_scenario(stats, stress_config)
    else:
        drift_ann = stats.annualized_drift
        cov_ann = stats.cov_annualized

    t_years = horizon_days / TRADING_DAYS_PER_YEAR
    sqrt_t = float(np.sqrt(t_years))
    z_alpha = float(norm.ppf(confidence_level))

    asset_vols = np.sqrt(np.maximum(np.diag(cov_ann), 0.0))
    cov_w = cov_ann @ w
    port_vol = float(np.sqrt(max(float(w @ cov_w), 0.0)))

    if port_vol > 1e-12:
        marginal_vol = cov_w / port_vol
        component_vol = w * marginal_vol
        pct_risk_contrib = component_vol / port_vol
    else:
        marginal_vol = np.zeros_like(w)
        component_vol = np.zeros_like(w)
        pct_risk_contrib = np.zeros_like(w)

    component_var_pct = w * (-drift_ann * t_years + z_alpha * marginal_vol * sqrt_t)
    component_var_dollar = component_var_pct * initial_investment
    standalone_var_pct = -drift_ann * t_years + z_alpha * asset_vols * sqrt_t

    return pd.DataFrame(
        {
            "Ticker": stats.tickers,
            "Weight": w,
            "Annual Volatility": asset_vols,
            "Annual Drift": drift_ann,
            "Marginal Vol Contrib": marginal_vol,
            "Component Vol": component_vol,
            "Risk Contribution %": pct_risk_contrib,
            "Standalone VaR %": standalone_var_pct,
            "Component VaR %": component_var_pct,
            "Component VaR ($)": component_var_dollar,
        }
    )


def build_var_comparison_table(
    prices: pd.DataFrame,
    stats: ReturnStatistics,
    weights: Sequence[float] | np.ndarray,
    initial_investment: float,
    horizon_days: int,
    normal_sim: SimulationResult,
    student_t_sim: SimulationResult,
    confidence_levels: Sequence[float] = (0.95, 0.99),
    stress_config: StressConfig | None = None,
) -> pd.DataFrame:
    """Build unified side-by-side comparison table across all four VaR methodologies."""
    rows: list[dict[str, object]] = []
    df_label = (
        f"{student_t_sim.degrees_of_freedom:.0f}"
        if student_t_sim.degrees_of_freedom is not None
        else "5"
    )

    for alpha in confidence_levels:
        conf_label = f"{alpha * 100:.0f}%"
        param = compute_parametric_var_cvar(
            stats=stats,
            weights=weights,
            initial_investment=initial_investment,
            confidence_level=alpha,
            horizon_days=horizon_days,
            stress_config=stress_config,
        )
        hist = compute_historical_var_cvar(
            prices=prices,
            weights=weights,
            initial_investment=initial_investment,
            confidence_level=alpha,
            horizon_days=horizon_days,
        )
        mc_norm = compute_empirical_var_cvar(
            terminal_returns=normal_sim.portfolio_terminal_returns,
            initial_investment=initial_investment,
            confidence_level=alpha,
            horizon_days=horizon_days,
            method="Monte Carlo (Normal GBM)",
            note=f"{normal_sim.n_paths:,} correlated GBM paths",
        )
        mc_t = compute_empirical_var_cvar(
            terminal_returns=student_t_sim.portfolio_terminal_returns,
            initial_investment=initial_investment,
            confidence_level=alpha,
            horizon_days=horizon_days,
            method=f"Monte Carlo (Student-t, df={df_label})",
            note=f"{student_t_sim.n_paths:,} fat-tail paths (df={df_label})",
        )

        for res in (param, hist, mc_norm, mc_t):
            rows.append(
                {
                    "Confidence": conf_label,
                    "ConfidenceValue": alpha,
                    "Methodology": res.method,
                    "VaR (%)": res.var_pct,
                    "CVaR (%)": res.cvar_pct,
                    "VaR ($)": res.var_dollar,
                    "CVaR ($)": res.cvar_dollar,
                    "Notes": res.note,
                }
            )

    return pd.DataFrame(rows)
