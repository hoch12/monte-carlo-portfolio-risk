"""Unit tests for long-only portfolio optimization and efficient frontier."""

from __future__ import annotations

from datetime import date

import numpy as np

from src.data_loader import DEFAULT_TICKERS, DEFAULT_WEIGHTS, generate_fallback_prices
from src.monte_carlo import estimate_return_statistics
from src.optimization import (
    build_optimal_metrics_table,
    build_optimal_weights_table,
    compute_efficient_frontier,
    optimize_max_sharpe,
    optimize_min_variance,
    optimize_risk_parity,
)


def _sample_stats():
    prices = generate_fallback_prices(
        DEFAULT_TICKERS, date(2022, 1, 1), date(2025, 1, 1), seed=31
    )
    return estimate_return_statistics(prices)


def test_min_variance_achieves_lowest_volatility() -> None:
    stats = _sample_stats()
    gmvp = optimize_min_variance(stats.annualized_drift, stats.cov_annualized, 0.04)
    assert np.isclose(gmvp.weights.sum(), 1.0, atol=1e-6)
    assert np.all(gmvp.weights >= -1e-9)

    rng = np.random.default_rng(1)
    rand_w = rng.dirichlet(np.ones(len(stats.tickers)), size=500)
    rand_vols = np.sqrt(np.einsum("ij,jk,ik->i", rand_w, stats.cov_annualized, rand_w))
    assert gmvp.volatility <= float(np.min(rand_vols)) + 1e-6


def test_max_sharpe_beats_equal_weight_and_gmvp() -> None:
    stats = _sample_stats()
    rf = 0.04
    gmvp = optimize_min_variance(stats.annualized_drift, stats.cov_annualized, rf)
    tangency = optimize_max_sharpe(stats.annualized_drift, stats.cov_annualized, rf)
    eq_w = np.full(len(stats.tickers), 1.0 / len(stats.tickers))
    eq_ret = float(eq_w @ stats.annualized_drift)
    eq_vol = float(np.sqrt(eq_w @ stats.cov_annualized @ eq_w))
    eq_sharpe = (eq_ret - rf) / eq_vol

    assert np.isclose(tangency.weights.sum(), 1.0, atol=1e-6)
    assert tangency.sharpe_ratio >= gmvp.sharpe_ratio - 1e-5
    assert tangency.sharpe_ratio >= eq_sharpe - 1e-5


def test_risk_parity_equalizes_risk_contributions() -> None:
    stats = _sample_stats()
    rp = optimize_risk_parity(stats.annualized_drift, stats.cov_annualized, 0.04)
    target = 1.0 / len(stats.tickers)
    assert np.isclose(rp.weights.sum(), 1.0, atol=1e-6)
    assert np.allclose(rp.risk_contributions, target, atol=0.03)


def test_efficient_frontier_and_tables() -> None:
    stats = _sample_stats()
    weights = [DEFAULT_WEIGHTS[t] for t in stats.tickers]
    frontier = compute_efficient_frontier(
        stats, current_weights=weights, risk_free_rate=0.04, n_frontier_points=25
    )
    assert len(frontier.frontier_returns) >= 10
    assert len(frontier.cloud_returns) == 1_200

    weights_df = build_optimal_weights_table(frontier)
    assert list(weights_df["Ticker"]) == stats.tickers
    for col in weights_df.columns:
        if col != "Ticker":
            assert np.isclose(weights_df[col].sum(), 1.0, atol=1e-5)

    metrics_df = build_optimal_metrics_table(frontier)
    assert len(metrics_df) == 4
