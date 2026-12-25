"""End-to-end integration tests for data ingestion, simulation, risk metrics, and charts."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

from src.data_loader import DEFAULT_TICKERS, DEFAULT_WEIGHTS, load_price_data
from src.monte_carlo import StressConfig, estimate_return_statistics, run_monte_carlo_simulation
from src.optimization import compute_efficient_frontier
from src.risk_metrics import (
    build_json_report,
    build_var_comparison_table,
    compute_component_var,
    compute_empirical_var_cvar,
    compute_historical_drawdown_series,
    compute_performance_summary,
    compute_rolling_volatility,
    run_stress_matrix,
    run_var_backtest,
)
from src.visualizations import (
    build_backtest_chart,
    build_correlation_heatmap,
    build_drawdown_distribution_chart,
    build_efficient_frontier_chart,
    build_fan_chart,
    build_historical_prices_chart,
    build_risk_contribution_chart,
    build_rolling_volatility_chart,
    build_stress_matrix_chart,
    build_tail_overlay_chart,
    build_terminal_distribution_chart,
    build_underwater_chart,
    build_var_comparison_chart,
)


def test_end_to_end_pipeline_and_all_visualizations(tmp_path: Path) -> None:
    """Run full v2.0.0 pipeline from offline ingestion through every Plotly builder."""

    def offline_fetcher(tickers: list[str], start: date, end: date):
        raise ConnectionError("Offline test mode")

    data_res = load_price_data(
        tickers=list(DEFAULT_TICKERS),
        start_date=date(2022, 1, 1),
        end_date=date(2025, 1, 1),
        cache_dir=tmp_path,
        allow_fallback=True,
        fetcher=offline_fetcher,
    )
    assert data_res.source == "fallback"

    weights = [DEFAULT_WEIGHTS[t] for t in data_res.prices.columns]
    stats = estimate_return_statistics(data_res.prices, cov_method="ledoit_wolf")
    assert 0.0 <= stats.shrinkage_intensity <= 1.0

    baseline_stress = StressConfig(enabled=False)
    normal_sim = run_monte_carlo_simulation(
        stats=stats,
        weights=weights,
        initial_investment=100_000.0,
        horizon_days=252,
        n_paths=2_500,
        distribution="normal",
        stress_config=baseline_stress,
        use_antithetic=True,
        rebalance="buy_and_hold",
        seed=42,
    )
    t_sim = run_monte_carlo_simulation(
        stats=stats,
        weights=weights,
        initial_investment=100_000.0,
        horizon_days=252,
        n_paths=2_500,
        distribution="student_t",
        degrees_of_freedom=5.0,
        stress_config=baseline_stress,
        use_antithetic=True,
        rebalance="daily",
        seed=142,
    )

    perf = compute_performance_summary(
        stats, data_res.prices, normal_sim, risk_free_rate=0.04, benchmark_ticker="SPY"
    )
    assert perf.annualized_volatility > 0.0
    assert perf.diversification_ratio >= 1.0 - 1e-6
    assert perf.benchmark_beta is not None

    var_95 = compute_empirical_var_cvar(normal_sim.portfolio_terminal_returns, 100_000.0, 0.95)
    var_99 = compute_empirical_var_cvar(normal_sim.portfolio_terminal_returns, 100_000.0, 0.99)
    assert var_95.cvar_pct >= var_95.var_pct
    assert var_99.cvar_pct >= var_99.var_pct

    comparison = build_var_comparison_table(
        prices=data_res.prices,
        stats=stats,
        weights=weights,
        initial_investment=100_000.0,
        horizon_days=252,
        normal_sim=normal_sim,
        student_t_sim=t_sim,
        confidence_levels=(0.95, 0.99),
        stress_config=baseline_stress,
    )
    assert len(comparison) == 8
    assert (comparison["CVaR (%)"] >= comparison["VaR (%)"] - 1e-12).all()

    comp_var = compute_component_var(
        stats, weights, 100_000.0, confidence_level=0.95, horizon_days=252
    )
    assert np.isclose(comp_var["Risk Contribution %"].sum(), 1.0, atol=1e-10)

    backtest = run_var_backtest(data_res.prices, weights, confidence_level=0.95, window_days=126)
    dd_series = compute_historical_drawdown_series(data_res.prices, weights)
    rvol_df = compute_rolling_volatility(data_res.prices, weights, windows=(30, 60))
    stress_df = run_stress_matrix(
        stats, weights, horizon_days=126, n_paths=1_000, confidence_level=0.95, seed=7
    )
    frontier = compute_efficient_frontier(
        stats, current_weights=weights, risk_free_rate=0.04, n_frontier_points=20
    )

    json_str = build_json_report(
        tickers=list(data_res.prices.columns),
        weights=np.asarray(weights),
        data_source=data_res.source,
        initial_investment=100_000.0,
        horizon_days=252,
        n_paths=2_500,
        distribution="normal",
        cov_method="ledoit_wolf",
        rebalance="buy_and_hold",
        use_antithetic=True,
        perf=perf,
        comparison_df=comparison,
        stress_config=baseline_stress,
    )
    parsed = json.loads(json_str)
    assert parsed["portfolio"]["tickers"] == list(DEFAULT_TICKERS)
    assert len(parsed["var_comparison"]) == 8

    # Confirm all 13 Plotly chart builders produce non-empty figures.
    figs = [
        build_fan_chart(normal_sim.portfolio_paths, 100_000.0),
        build_terminal_distribution_chart(
            normal_sim.portfolio_terminal_returns,
            100_000.0,
            var_95.var_pct,
            var_95.cvar_pct,
            var_99.var_pct,
            var_99.cvar_pct,
        ),
        build_drawdown_distribution_chart(perf.drawdowns.max_drawdowns),
        build_var_comparison_chart(comparison, confidence_level=0.95, unit="dollars"),
        build_tail_overlay_chart(
            normal_sim.portfolio_terminal_returns, t_sim.portfolio_terminal_returns, 5.0
        ),
        build_backtest_chart(backtest),
        build_underwater_chart(dd_series),
        build_rolling_volatility_chart(rvol_df),
        build_stress_matrix_chart(stress_df, confidence_level=0.95),
        build_correlation_heatmap(stats.correlation_matrix, list(data_res.prices.columns)),
        build_risk_contribution_chart(comp_var),
        build_historical_prices_chart(data_res.prices),
        build_efficient_frontier_chart(frontier),
    ]
    for fig in figs:
        assert len(fig.data) > 0


def test_stress_scenario_increases_portfolio_tail_loss(tmp_path: Path) -> None:
    """Verify crisis stress testing materially increases VaR and CVaR over baseline."""

    def offline_fetcher(tickers: list[str], start: date, end: date):
        raise ConnectionError("Offline test mode")

    data_res = load_price_data(
        tickers=list(DEFAULT_TICKERS),
        start_date=date(2022, 1, 1),
        end_date=date(2025, 1, 1),
        cache_dir=tmp_path,
        allow_fallback=True,
        fetcher=offline_fetcher,
    )
    weights = [DEFAULT_WEIGHTS[t] for t in data_res.prices.columns]
    stats = estimate_return_statistics(data_res.prices)

    base_sim = run_monte_carlo_simulation(
        stats, weights, initial_investment=100_000.0, horizon_days=126, n_paths=3_000, seed=77
    )
    crisis_sim = run_monte_carlo_simulation(
        stats,
        weights,
        initial_investment=100_000.0,
        horizon_days=126,
        n_paths=3_000,
        stress_config=StressConfig(
            enabled=True,
            name="2008 Credit Crisis",
            volatility_multiplier=2.2,
            correlation_shift=0.75,
            annual_drift_shock=-0.20,
            initial_drawdown_shock=-0.10,
        ),
        seed=77,
    )
    base_var = compute_empirical_var_cvar(base_sim.portfolio_terminal_returns, 100_000.0, 0.95)
    crisis_var = compute_empirical_var_cvar(crisis_sim.portfolio_terminal_returns, 100_000.0, 0.95)
    assert crisis_var.var_pct > base_var.var_pct
    assert crisis_var.cvar_pct > base_var.cvar_pct
