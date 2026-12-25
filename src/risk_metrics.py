"""Value-at-Risk, CVaR, drawdown, backtesting, Component VaR, and stress analytics."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2, kurtosis, norm, skew

from src.data_loader import TRADING_DAYS_PER_YEAR, normalize_weights
from src.monte_carlo import (
    STRESS_PRESETS,
    ReturnStatistics,
    SimulationResult,
    StressConfig,
    apply_stress_scenario,
    compute_var_mcse,
    run_monte_carlo_simulation,
)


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
    var_mcse_pct: float = 0.0


@dataclass(frozen=True)
class DrawdownSummary:
    """Distribution summary of maximum drawdowns across simulated paths."""

    max_drawdowns: np.ndarray
    mean_max_drawdown: float
    median_max_drawdown: float
    p95_max_drawdown: float
    worst_max_drawdown: float


@dataclass(frozen=True)
class HistoricalBacktestResult:
    """Rolling 1-day VaR backtest summary with Kupiec Proportion of Failures (POF) test."""

    dates: pd.DatetimeIndex
    daily_returns: np.ndarray
    var_thresholds: np.ndarray  # positive loss numbers
    breaches: np.ndarray  # boolean mask where -daily_return > var_threshold
    confidence_level: float
    window_days: int
    n_observations: int
    n_breaches: int
    expected_breaches: float
    breach_rate: float
    expected_rate: float
    kupiec_lr_stat: float
    kupiec_p_value: float
    basel_zone: str  # "Green" | "Yellow" | "Red"


@dataclass(frozen=True)
class PerformanceSummary:
    """Portfolio risk-adjusted return, tail diagnostics, and simulated wealth metrics."""

    expected_annual_return: float
    historical_cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    diversification_ratio: float
    expected_terminal_value: float
    median_terminal_value: float
    terminal_value_std: float
    probability_of_loss: float
    historical_max_drawdown: float
    historical_skewness: float
    historical_excess_kurtosis: float
    benchmark_beta: float | None
    benchmark_ticker: str | None
    drawdowns: DrawdownSummary


def compute_empirical_var_cvar(
    terminal_returns: np.ndarray,
    initial_investment: float,
    confidence_level: float = 0.95,
    horizon_days: int = 252,
    method: str = "Monte Carlo",
    note: str = "",
) -> VaRResult:
    """Compute empirical VaR, CVaR, and MCSE from simulated or historical simple returns.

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
    cvar_pct = max(cvar_pct, var_pct)
    mcse = compute_var_mcse(rets, confidence_level=confidence_level)

    return VaRResult(
        method=method,
        confidence_level=float(confidence_level),
        horizon_days=int(horizon_days),
        var_pct=var_pct,
        cvar_pct=cvar_pct,
        var_dollar=var_pct * initial_investment,
        cvar_dollar=cvar_pct * initial_investment,
        note=note,
        var_mcse_pct=mcse,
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
    """Compute closed-form normal Variance-Covariance VaR and CVaR."""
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
    """Compute Historical Simulation VaR and CVaR from aligned price history."""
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


def compute_historical_drawdown_series(
    prices: pd.DataFrame, weights: Sequence[float] | np.ndarray
) -> pd.Series:
    """Compute historical buy-and-hold portfolio drawdown time series (values in [-1, 0])."""
    w = normalize_weights(weights)
    norm_prices = prices.astype(float) / prices.astype(float).iloc[0]
    port_values = pd.Series(
        norm_prices.to_numpy(dtype=float) @ w, index=prices.index, name="Portfolio"
    )
    running_max = port_values.cummax()
    dd = (port_values - running_max) / running_max
    dd.name = "Drawdown"
    return dd


def compute_rolling_volatility(
    prices: pd.DataFrame,
    weights: Sequence[float] | np.ndarray,
    windows: Sequence[int] = (30, 60),
) -> pd.DataFrame:
    """Compute annualized rolling portfolio volatility across specified day windows."""
    w = normalize_weights(weights)
    norm_prices = prices.astype(float) / prices.astype(float).iloc[0]
    port_values = pd.Series(norm_prices.to_numpy(dtype=float) @ w, index=prices.index)
    daily_rets = port_values.pct_change().dropna()
    out: dict[str, pd.Series] = {}
    for win in windows:
        if len(daily_rets) >= win:
            out[f"{win}d Volatility"] = daily_rets.rolling(win).std() * np.sqrt(
                TRADING_DAYS_PER_YEAR
            )
    return pd.DataFrame(out).dropna(how="all")


def run_var_backtest(
    prices: pd.DataFrame,
    weights: Sequence[float] | np.ndarray,
    confidence_level: float = 0.95,
    window_days: int = 126,
) -> HistoricalBacktestResult:
    """Perform rolling 1-day out-of-sample Parametric VaR backtest with Kupiec POF test.

    On each day t >= window_days, forecasts 1-day VaR using the trailing window mean and
    std dev (no look-ahead bias) and checks whether the realized loss exceeded VaR.
    """
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must lie strictly between 0 and 1.")
    w = normalize_weights(weights)
    norm_prices = prices.astype(float) / prices.astype(float).iloc[0]
    port_values = pd.Series(norm_prices.to_numpy(dtype=float) @ w, index=prices.index)
    daily_rets = port_values.pct_change().dropna()

    n_total = len(daily_rets)
    eff_window = min(window_days, max(n_total // 3, 20))
    if n_total <= eff_window + 5:
        raise ValueError("Insufficient historical observations for rolling VaR backtest.")

    rolling_mean = daily_rets.rolling(eff_window).mean().shift(1)
    rolling_std = daily_rets.rolling(eff_window).std(ddof=1).shift(1)
    z_alpha = float(norm.ppf(confidence_level))
    var_series = (-rolling_mean + z_alpha * rolling_std).dropna()

    aligned_rets = daily_rets.loc[var_series.index]
    ret_arr = aligned_rets.to_numpy(dtype=float)
    var_arr = var_series.to_numpy(dtype=float)
    breaches = (-ret_arr) > var_arr

    n_obs = len(ret_arr)
    n_breaches = int(np.sum(breaches))
    p_expected = 1.0 - confidence_level
    p_hat = n_breaches / n_obs
    expected_breaches = n_obs * p_expected

    # Kupiec Proportion of Failures likelihood ratio statistic ~ chi2(df=1)
    eps = 1e-12
    p_hat_safe = float(np.clip(p_hat, eps, 1.0 - eps))
    if n_breaches == 0:
        ll_unrestricted = n_obs * np.log(1.0)
        ll_null = n_obs * np.log(1.0 - p_expected)
    elif n_breaches == n_obs:
        ll_unrestricted = n_obs * np.log(1.0)
        ll_null = n_obs * np.log(p_expected)
    else:
        ll_unrestricted = n_breaches * np.log(p_hat_safe) + (n_obs - n_breaches) * np.log(
            1.0 - p_hat_safe
        )
        ll_null = n_breaches * np.log(p_expected) + (n_obs - n_breaches) * np.log(
            1.0 - p_expected
        )
    lr_stat = float(max(0.0, -2.0 * (ll_null - ll_unrestricted)))
    p_value = float(1.0 - chi2.cdf(lr_stat, df=1))

    # Traffic-light zone inspired by Basel III thresholds.
    if p_value >= 0.05 and n_breaches <= expected_breaches * 1.6 + 1:
        zone = "Green"
    elif p_value >= 0.01:
        zone = "Yellow"
    else:
        zone = "Red"

    return HistoricalBacktestResult(
        dates=aligned_rets.index,
        daily_returns=ret_arr,
        var_thresholds=var_arr,
        breaches=breaches,
        confidence_level=float(confidence_level),
        window_days=int(eff_window),
        n_observations=n_obs,
        n_breaches=n_breaches,
        expected_breaches=float(expected_breaches),
        breach_rate=float(p_hat),
        expected_rate=float(p_expected),
        kupiec_lr_stat=lr_stat,
        kupiec_p_value=p_value,
        basel_zone=zone,
    )


def compute_performance_summary(
    stats: ReturnStatistics,
    prices: pd.DataFrame,
    simulation: SimulationResult,
    risk_free_rate: float = 0.04,
    benchmark_ticker: str | None = None,
) -> PerformanceSummary:
    """Compute portfolio return, volatility, ratios, tail diagnostics, and drawdowns."""
    w = simulation.weights
    drift_ann = simulation.applied_drift
    cov_ann = simulation.applied_cov_annualized

    expected_annual_return = float(w @ drift_ann)
    port_var = float(w @ cov_ann @ w)
    annualized_volatility = float(np.sqrt(max(port_var, 0.0)))

    norm_prices = prices.astype(float) / prices.astype(float).iloc[0]
    hist_port_values = norm_prices.to_numpy(dtype=float) @ w
    hist_daily_rets = np.diff(hist_port_values) / hist_port_values[:-1]
    n_days = max(len(hist_daily_rets), 1)
    years_elapsed = n_days / TRADING_DAYS_PER_YEAR
    historical_cagr = float((hist_port_values[-1]) ** (1.0 / years_elapsed) - 1.0)

    dd_series = compute_historical_drawdown_series(prices, w)
    hist_max_dd = float(abs(dd_series.min()))

    sharpe_ratio = (
        float((expected_annual_return - risk_free_rate) / annualized_volatility)
        if annualized_volatility > 1e-12
        else 0.0
    )

    daily_mar = risk_free_rate / TRADING_DAYS_PER_YEAR
    downside_diff = np.minimum(hist_daily_rets - daily_mar, 0.0)
    downside_dev_ann = float(np.sqrt(np.mean(downside_diff**2)) * np.sqrt(TRADING_DAYS_PER_YEAR))
    sortino_ratio = (
        float((expected_annual_return - risk_free_rate) / downside_dev_ann)
        if downside_dev_ann > 1e-12
        else 0.0
    )

    calmar_ratio = float(historical_cagr / hist_max_dd) if hist_max_dd > 1e-12 else 0.0

    asset_vols = np.sqrt(np.maximum(np.diag(cov_ann), 0.0))
    weighted_avg_vol = float(w @ asset_vols)
    diversification_ratio = (
        float(weighted_avg_vol / annualized_volatility) if annualized_volatility > 1e-12 else 1.0
    )

    hist_skew = float(skew(hist_daily_rets)) if len(hist_daily_rets) > 3 else 0.0
    hist_kurt = float(kurtosis(hist_daily_rets, fisher=True)) if len(hist_daily_rets) > 3 else 0.0
    if not np.isfinite(hist_skew):
        hist_skew = 0.0
    if not np.isfinite(hist_kurt):
        hist_kurt = 0.0

    resolved_bench = benchmark_ticker
    if resolved_bench is None and "SPY" in prices.columns:
        resolved_bench = "SPY"
    bench_beta: float | None = None
    if resolved_bench is not None and resolved_bench in prices.columns:
        bench_rets = prices[resolved_bench].astype(float).pct_change().dropna().to_numpy()
        if len(bench_rets) == len(hist_daily_rets):
            bench_var = float(np.var(bench_rets, ddof=1))
            if bench_var > 1e-14:
                bench_cov = float(np.cov(hist_daily_rets, bench_rets, ddof=1)[0, 1])
                bench_beta = float(bench_cov / bench_var)

    terminal_values = simulation.portfolio_paths[:, -1]
    drawdowns = compute_max_drawdowns(simulation.portfolio_paths)

    return PerformanceSummary(
        expected_annual_return=expected_annual_return,
        historical_cagr=historical_cagr,
        annualized_volatility=annualized_volatility,
        sharpe_ratio=sharpe_ratio,
        sortino_ratio=sortino_ratio,
        calmar_ratio=calmar_ratio,
        diversification_ratio=diversification_ratio,
        expected_terminal_value=float(np.mean(terminal_values)),
        median_terminal_value=float(np.median(terminal_values)),
        terminal_value_std=float(np.std(terminal_values, ddof=1)),
        probability_of_loss=float(np.mean(simulation.portfolio_terminal_returns < 0.0)),
        historical_max_drawdown=hist_max_dd,
        historical_skewness=hist_skew,
        historical_excess_kurtosis=hist_kurt,
        benchmark_beta=bench_beta,
        benchmark_ticker=resolved_bench if bench_beta is not None else None,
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
    """Compute Euler decomposition of portfolio volatility, VaR, and CVaR.

    Guarantees:
        sum(component_vol) == portfolio_vol
        sum(component_var_pct) == parametric_var_pct (excluding instantaneous gap shock)
        sum(component_cvar_pct) == parametric_cvar_pct (excluding instantaneous gap shock)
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
    es_multiplier = float(norm.pdf(z_alpha) / (1.0 - confidence_level))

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
    component_cvar_pct = w * (-drift_ann * t_years + es_multiplier * marginal_vol * sqrt_t)
    component_var_dollar = component_var_pct * initial_investment
    component_cvar_dollar = component_cvar_pct * initial_investment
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
            "Component CVaR %": component_cvar_pct,
            "Component CVaR ($)": component_cvar_dollar,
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
        norm_mcse = compute_var_mcse(normal_sim.portfolio_terminal_returns, alpha)
        mc_norm = compute_empirical_var_cvar(
            terminal_returns=normal_sim.portfolio_terminal_returns,
            initial_investment=initial_investment,
            confidence_level=alpha,
            horizon_days=horizon_days,
            method="Monte Carlo (Normal GBM)",
            note=f"{normal_sim.n_paths:,} correlated GBM paths (MCSE {norm_mcse * 100:.2f}%)",
        )
        t_mcse = compute_var_mcse(student_t_sim.portfolio_terminal_returns, alpha)
        mc_t = compute_empirical_var_cvar(
            terminal_returns=student_t_sim.portfolio_terminal_returns,
            initial_investment=initial_investment,
            confidence_level=alpha,
            horizon_days=horizon_days,
            method=f"Monte Carlo (Student-t, df={df_label})",
            note=(
                f"{student_t_sim.n_paths:,} fat-tail paths "
                f"(df={df_label}, MCSE {t_mcse * 100:.2f}%)"
            ),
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


def run_stress_matrix(
    stats: ReturnStatistics,
    weights: Sequence[float] | np.ndarray,
    initial_investment: float = 100_000.0,
    horizon_days: int = 252,
    n_paths: int = 3_000,
    confidence_level: float = 0.95,
    distribution: str = "normal",
    degrees_of_freedom: float = 5.0,
    use_antithetic: bool = True,
    seed: int = 42,
    scenarios: dict[str, StressConfig] | None = None,
) -> pd.DataFrame:
    """Evaluate Baseline and multiple crisis scenarios side-by-side."""
    scenario_map: dict[str, StressConfig] = {
        "Baseline": StressConfig(enabled=False, name="Baseline")
    }
    scenario_map.update(scenarios if scenarios is not None else STRESS_PRESETS)

    rows: list[dict[str, object]] = []
    for label, cfg in scenario_map.items():
        sim = run_monte_carlo_simulation(
            stats=stats,
            weights=weights,
            initial_investment=initial_investment,
            horizon_days=horizon_days,
            n_paths=n_paths,
            distribution=distribution,  # type: ignore[arg-type]
            degrees_of_freedom=degrees_of_freedom,
            stress_config=cfg,
            seed=seed,
            use_antithetic=use_antithetic,
        )
        var_res = compute_empirical_var_cvar(
            sim.portfolio_terminal_returns,
            initial_investment=initial_investment,
            confidence_level=confidence_level,
            horizon_days=horizon_days,
            method=label,
        )
        dd = compute_max_drawdowns(sim.portfolio_paths)
        port_var = float(sim.weights @ sim.applied_cov_annualized @ sim.weights)
        port_vol = float(np.sqrt(max(port_var, 0.0)))
        rows.append(
            {
                "Scenario": label,
                "Vol Mult": f"{cfg.volatility_multiplier:.1f}x" if cfg.enabled else "1.0x",
                "Corr Shift": f"+{cfg.correlation_shift:.2f}" if cfg.enabled else "0.00",
                "Drift Shock": (
                    f"{cfg.annual_drift_shock * 100:+.0f}%"
                    if cfg.enabled and cfg.annual_drift_shock != 0.0
                    else "0%"
                ),
                "Gap Shock": (
                    f"{cfg.initial_drawdown_shock * 100:+.0f}%"
                    if cfg.enabled and cfg.initial_drawdown_shock != 0.0
                    else "0%"
                ),
                "Expected Value ($)": float(np.mean(sim.portfolio_paths[:, -1])),
                "Annual Volatility": port_vol,
                "VaR (%)": var_res.var_pct,
                "CVaR (%)": var_res.cvar_pct,
                "VaR ($)": var_res.var_dollar,
                "CVaR ($)": var_res.cvar_dollar,
                "Median Max DD": dd.median_max_drawdown,
                "Prob. of Loss": float(np.mean(sim.portfolio_terminal_returns < 0.0)),
            }
        )
    return pd.DataFrame(rows)


def build_json_report(
    tickers: list[str],
    weights: np.ndarray,
    data_source: str,
    initial_investment: float,
    horizon_days: int,
    n_paths: int,
    distribution: str,
    cov_method: str,
    rebalance: str,
    use_antithetic: bool,
    perf: PerformanceSummary,
    comparison_df: pd.DataFrame,
    stress_config: StressConfig,
) -> str:
    """Serialize a structured JSON risk report for download or downstream automation."""
    payload = {
        "portfolio": {
            "tickers": tickers,
            "weights": {t: round(float(w), 6) for t, w in zip(tickers, weights, strict=True)},
            "initial_investment": initial_investment,
            "data_source": data_source,
        },
        "simulation": {
            "horizon_days": horizon_days,
            "n_paths": n_paths,
            "distribution": distribution,
            "cov_method": cov_method,
            "rebalance": rebalance,
            "use_antithetic": use_antithetic,
            "stress_enabled": stress_config.enabled,
            "stress_name": stress_config.name,
        },
        "performance": {
            "expected_terminal_value": round(perf.expected_terminal_value, 2),
            "expected_annual_return": round(perf.expected_annual_return, 6),
            "historical_cagr": round(perf.historical_cagr, 6),
            "annualized_volatility": round(perf.annualized_volatility, 6),
            "sharpe_ratio": round(perf.sharpe_ratio, 4),
            "sortino_ratio": round(perf.sortino_ratio, 4),
            "calmar_ratio": round(perf.calmar_ratio, 4),
            "diversification_ratio": round(perf.diversification_ratio, 4),
            "probability_of_loss": round(perf.probability_of_loss, 6),
            "median_max_drawdown": round(perf.drawdowns.median_max_drawdown, 6),
            "historical_max_drawdown": round(perf.historical_max_drawdown, 6),
            "historical_skewness": round(perf.historical_skewness, 4),
            "historical_excess_kurtosis": round(perf.historical_excess_kurtosis, 4),
            "benchmark_beta": round(perf.benchmark_beta, 4)
            if perf.benchmark_beta is not None
            else None,
        },
        "var_comparison": comparison_df.to_dict(orient="records"),
    }
    return json.dumps(payload, indent=2)
