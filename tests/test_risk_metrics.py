"""Unit tests verifying VaR, CVaR, drawdown, performance, and Component VaR invariants."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.data_loader import TRADING_DAYS_PER_YEAR, generate_fallback_prices
from src.monte_carlo import ReturnStatistics, StressConfig, estimate_return_statistics
from src.risk_metrics import (
    compute_component_var,
    compute_empirical_var_cvar,
    compute_historical_var_cvar,
    compute_max_drawdowns,
    compute_parametric_var_cvar,
)


def _zero_vol_stats(drift: float = 0.04) -> ReturnStatistics:
    return ReturnStatistics(
        tickers=["CASH"],
        log_returns=pd.DataFrame({"CASH": np.full(50, drift / TRADING_DAYS_PER_YEAR)}),
        mean_daily_log=np.array([drift / TRADING_DAYS_PER_YEAR]),
        cov_daily=np.array([[0.0]]),
        annualized_drift=np.array([drift]),
        cov_annualized=np.array([[0.0]]),
        volatility_annualized=np.array([0.0]),
        correlation_matrix=np.array([[0.0]]),
        n_observations=50,
    )


class TestVaRAndCVaRInvariants:
    @pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99])
    def test_cvar_geq_var_empirical_and_parametric(self, confidence: float) -> None:
        prices = generate_fallback_prices(
            ["SPY", "QQQ", "TLT", "GLD", "NVDA"], date(2022, 1, 1), date(2025, 1, 1), seed=11
        )
        stats = estimate_return_statistics(prices)
        weights = [0.30, 0.25, 0.20, 0.10, 0.15]

        param = compute_parametric_var_cvar(
            stats,
            weights,
            initial_investment=100_000.0,
            confidence_level=confidence,
            horizon_days=252,
        )
        assert param.cvar_pct >= param.var_pct
        assert param.cvar_dollar >= param.var_dollar

        hist = compute_historical_var_cvar(
            prices,
            weights,
            initial_investment=100_000.0,
            confidence_level=confidence,
            horizon_days=252,
        )
        assert hist.cvar_pct >= hist.var_pct
        assert hist.cvar_dollar >= hist.var_dollar

        rng = np.random.default_rng(123)
        sample_rets = rng.standard_t(df=4, size=10_000) * 0.08
        emp = compute_empirical_var_cvar(
            sample_rets, initial_investment=100_000.0, confidence_level=confidence, horizon_days=252
        )
        assert emp.cvar_pct >= emp.var_pct
        assert emp.cvar_dollar >= emp.var_dollar

    def test_var_monotonic_in_confidence_level(self) -> None:
        rng = np.random.default_rng(5)
        rets = rng.normal(0.0, 0.15, size=20_000)
        var_95 = compute_empirical_var_cvar(rets, 100_000.0, confidence_level=0.95)
        var_99 = compute_empirical_var_cvar(rets, 100_000.0, confidence_level=0.99)
        assert var_99.var_pct > var_95.var_pct
        assert var_99.cvar_pct > var_95.cvar_pct

    def test_zero_volatility_edge_case(self) -> None:
        stats = _zero_vol_stats(drift=0.05)
        param = compute_parametric_var_cvar(
            stats, [1.0], initial_investment=100_000.0, confidence_level=0.95, horizon_days=252
        )
        assert np.isclose(param.var_pct, -0.05, atol=1e-12)
        assert np.isclose(param.cvar_pct, param.var_pct, atol=1e-12)

        const_rets = np.full(1_000, 0.05)
        emp = compute_empirical_var_cvar(const_rets, 100_000.0, confidence_level=0.99)
        assert np.isclose(emp.var_pct, -0.05, atol=1e-12)
        assert np.isclose(emp.cvar_pct, -0.05, atol=1e-12)

        comp = compute_component_var(
            stats, [1.0], 100_000.0, confidence_level=0.95, horizon_days=252
        )
        assert np.allclose(comp["Component Vol"], 0.0)
        assert np.allclose(comp["Risk Contribution %"], 0.0)

    def test_historical_var_sqrt_t_fallback_on_short_history(self) -> None:
        short_prices = generate_fallback_prices(["SPY", "TLT"], date(2024, 1, 1), date(2024, 6, 1))
        res = compute_historical_var_cvar(
            short_prices,
            [0.6, 0.4],
            initial_investment=50_000.0,
            confidence_level=0.95,
            horizon_days=252,
        )
        assert "sqrt(T)" in res.note
        assert res.cvar_pct >= res.var_pct


class TestComponentVaRAndDrawdowns:
    def test_euler_component_var_sums_exactly_to_parametric_var(self) -> None:
        prices = generate_fallback_prices(
            ["SPY", "QQQ", "TLT", "GLD", "NVDA"], date(2022, 1, 1), date(2025, 1, 1), seed=21
        )
        stats = estimate_return_statistics(prices)
        weights = [0.30, 0.25, 0.20, 0.10, 0.15]
        stress = StressConfig(
            enabled=True, name="Stress", volatility_multiplier=1.5, correlation_shift=0.3
        )

        for cfg in (None, stress):
            comp = compute_component_var(
                stats,
                weights,
                initial_investment=100_000.0,
                confidence_level=0.95,
                horizon_days=126,
                stress_config=cfg,
            )
            param = compute_parametric_var_cvar(
                stats,
                weights,
                initial_investment=100_000.0,
                confidence_level=0.95,
                horizon_days=126,
                stress_config=cfg,
            )
            assert np.isclose(comp["Risk Contribution %"].sum(), 1.0, atol=1e-12)
            assert np.isclose(comp["Component VaR %"].sum(), param.var_pct, atol=1e-10)
            assert np.isclose(comp["Component VaR ($)"].sum(), param.var_dollar, atol=1e-6)

    def test_max_drawdown_exact_calculation_and_bounds(self) -> None:
        paths = np.array(
            [
                [100.0, 120.0, 90.0, 110.0],  # Peak 120 -> Trough 90 => 25% drawdown
                [100.0, 105.0, 110.0, 125.0],  # Strictly increasing => 0% drawdown
                [100.0, 50.0, 60.0, 40.0],  # Peak 100 -> Trough 40 => 60% drawdown
            ]
        )
        summary = compute_max_drawdowns(paths)
        assert np.allclose(summary.max_drawdowns, [0.25, 0.0, 0.60])
        assert np.isclose(summary.median_max_drawdown, 0.25)
        assert np.isclose(summary.worst_max_drawdown, 0.60)
        assert 0.0 <= summary.mean_max_drawdown <= 1.0
