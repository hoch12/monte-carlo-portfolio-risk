"""Unit tests for Monte Carlo GBM and Multivariate Student-t simulation engine."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kurtosis

from src.data_loader import TRADING_DAYS_PER_YEAR, generate_fallback_prices
from src.monte_carlo import (
    ReturnStatistics,
    StressConfig,
    apply_stress_scenario,
    cov_to_corr,
    estimate_return_statistics,
    robust_cholesky,
    run_monte_carlo_simulation,
    sample_correlated_innovations,
)


def _synthetic_stats(
    vols: np.ndarray,
    corr: np.ndarray,
    drifts: np.ndarray | None = None,
) -> ReturnStatistics:
    """Construct ReturnStatistics directly from target annualized parameters."""
    n = len(vols)
    tickers = [f"A{i}" for i in range(n)]
    drift_ann = np.zeros(n) if drifts is None else np.asarray(drifts, dtype=float)
    cov_ann = np.outer(vols, vols) * corr
    cov_daily = cov_ann / TRADING_DAYS_PER_YEAR
    mean_daily_log = (drift_ann - 0.5 * vols**2) / TRADING_DAYS_PER_YEAR
    dummy_rets = pd.DataFrame(np.zeros((10, n)), columns=tickers)
    return ReturnStatistics(
        tickers=tickers,
        log_returns=dummy_rets,
        mean_daily_log=mean_daily_log,
        cov_daily=cov_daily,
        annualized_drift=drift_ann,
        cov_annualized=cov_ann,
        volatility_annualized=np.asarray(vols, dtype=float),
        correlation_matrix=np.asarray(corr, dtype=float),
        n_observations=252,
    )


class TestCholeskyAndCorrelation:
    def test_robust_cholesky_reconstructs_covariance(self) -> None:
        corr = np.array([[1.0, 0.75, -0.35], [0.75, 1.0, -0.10], [-0.35, -0.10, 1.0]])
        vols = np.array([0.18, 0.28, 0.14])
        cov = np.outer(vols, vols) * corr
        chol = robust_cholesky(cov)
        assert np.allclose(chol @ chol.T, cov, atol=1e-12)
        assert np.allclose(np.triu(chol, k=1), 0.0)

    def test_robust_cholesky_handles_singular_and_zero_matrix(self) -> None:
        zero_cov = np.zeros((3, 3))
        assert np.allclose(robust_cholesky(zero_cov), 0.0)

        rank_one_cov = np.ones((3, 3)) * 0.04
        chol = robust_cholesky(rank_one_cov)
        assert np.allclose(chol @ chol.T, rank_one_cov, atol=1e-10)

    def test_normal_simulation_preserves_target_correlation(self) -> None:
        target_corr = np.array([[1.0, 0.80, -0.45], [0.80, 1.0, -0.30], [-0.45, -0.30, 1.0]])
        vols = np.array([0.16, 0.24, 0.15])
        stats = _synthetic_stats(vols, target_corr, drifts=np.array([0.08, 0.12, 0.03]))

        sim = run_monte_carlo_simulation(
            stats=stats,
            weights=[0.4, 0.4, 0.2],
            initial_investment=100_000.0,
            horizon_days=20,
            n_paths=5_000,
            distribution="normal",
            seed=123,
            store_asset_log_returns=True,
        )
        assert sim.asset_log_returns is not None
        flat_rets = sim.asset_log_returns.reshape(-1, 3)  # 100,000 daily observations
        empirical_corr = np.corrcoef(flat_rets, rowvar=False)
        assert np.allclose(empirical_corr, target_corr, atol=0.02)

        empirical_cov_ann = np.cov(flat_rets, rowvar=False) * TRADING_DAYS_PER_YEAR
        assert np.allclose(empirical_cov_ann, stats.cov_annualized, rtol=0.05, atol=1e-3)

    def test_student_t_preserves_correlation_and_exhibits_fat_tails(self) -> None:
        target_corr = np.array([[1.0, 0.65], [0.65, 1.0]])
        vols = np.array([0.20, 0.30])
        cov = np.outer(vols, vols) * target_corr
        chol = robust_cholesky(cov)

        rng_n = np.random.default_rng(7)
        rng_t = np.random.default_rng(7)
        norm_draws = sample_correlated_innovations(120_000, chol, distribution="normal", rng=rng_n)
        t_draws = sample_correlated_innovations(
            120_000, chol, distribution="student_t", degrees_of_freedom=5.0, rng=rng_t
        )

        # Correlation and covariance match Normal GBM.
        assert np.allclose(np.corrcoef(t_draws, rowvar=False), target_corr, atol=0.02)
        assert np.allclose(np.cov(t_draws, rowvar=False), cov, rtol=0.08, atol=1e-3)

        # Student-t(df=5) has theoretical excess kurtosis = 6 / (5 - 4) = 6 >> 0.
        norm_kurt = float(kurtosis(norm_draws[:, 0], fisher=True))
        t_kurt = float(kurtosis(t_draws[:, 0], fisher=True))
        assert abs(norm_kurt) < 0.15
        assert t_kurt > 2.5


class TestReproducibilityAndStress:
    def test_same_seed_produces_identical_paths(self) -> None:
        prices = generate_fallback_prices(["SPY", "QQQ", "TLT"], date(2023, 1, 1), date(2024, 6, 1))
        stats = estimate_return_statistics(prices)

        sim_a = run_monte_carlo_simulation(
            stats, [0.4, 0.4, 0.2], horizon_days=60, n_paths=1_500, seed=42
        )
        sim_b = run_monte_carlo_simulation(
            stats, [0.4, 0.4, 0.2], horizon_days=60, n_paths=1_500, seed=42
        )
        sim_c = run_monte_carlo_simulation(
            stats, [0.4, 0.4, 0.2], horizon_days=60, n_paths=1_500, seed=43
        )

        np.testing.assert_array_equal(sim_a.portfolio_paths, sim_b.portfolio_paths)
        assert not np.allclose(sim_a.portfolio_paths[:, -1], sim_c.portfolio_paths[:, -1])

    def test_stress_scenario_increases_volatility_and_correlation(self) -> None:
        corr = np.array([[1.0, -0.3], [-0.3, 1.0]])
        vols = np.array([0.15, 0.20])
        stats = _synthetic_stats(vols, corr, drifts=np.array([0.08, 0.05]))
        stress = StressConfig(
            enabled=True,
            name="Crisis",
            volatility_multiplier=2.0,
            correlation_shift=0.8,
            annual_drift_shock=-0.15,
            initial_drawdown_shock=-0.10,
        )

        s_drift, s_cov, s_corr = apply_stress_scenario(stats, stress)
        assert np.allclose(np.sqrt(np.diag(s_cov)), vols * 2.0)
        assert s_corr[0, 1] > corr[0, 1]
        assert np.isclose(s_corr[0, 1], 0.2 * (-0.3) + 0.8 * 1.0)
        assert np.allclose(s_drift, stats.annualized_drift - 0.15)

        sim = run_monte_carlo_simulation(
            stats, [0.5, 0.5], initial_investment=100_000.0, horizon_days=30,
            n_paths=1_000, stress_config=stress, seed=10,
        )
        assert np.all(sim.portfolio_paths[:, 0] == 100_000.0)
        # Immediate -10% drawdown shock depresses day-1 average meaningfully below 95k.
        assert float(np.mean(sim.portfolio_paths[:, 1])) < 92_000.0

    def test_zero_volatility_simulation_is_deterministic(self) -> None:
        stats = _synthetic_stats(
            vols=np.array([0.0, 0.0]),
            corr=np.eye(2),
            drifts=np.array([0.05, 0.05]),
        )
        sim = run_monte_carlo_simulation(
            stats, [0.5, 0.5], initial_investment=10_000.0, horizon_days=252, n_paths=200, seed=1
        )
        expected_terminal = 10_000.0 * np.exp(0.05)
        assert np.allclose(sim.portfolio_paths[:, -1], expected_terminal, rtol=1e-12)
        assert np.isclose(np.std(sim.portfolio_paths[:, -1]), 0.0, atol=1e-10)

    def test_invalid_simulation_arguments_raise(self) -> None:
        stats = _synthetic_stats(np.array([0.2]), np.array([[1.0]]))
        with pytest.raises(ValueError, match="greater than 2"):
            run_monte_carlo_simulation(
                stats, [1.0], distribution="student_t", degrees_of_freedom=2.0
            )
        with pytest.raises(ValueError, match="initial_investment"):
            run_monte_carlo_simulation(stats, [1.0], initial_investment=0.0)
        with pytest.raises(ValueError, match="Weight count"):
            run_monte_carlo_simulation(stats, [0.5, 0.5])

    def test_cov_to_corr_handles_zero_vol_asset(self) -> None:
        cov = np.array([[0.04, 0.0], [0.0, 0.0]])
        corr = cov_to_corr(cov)
        assert corr[0, 0] == 1.0
        assert corr[1, 1] == 0.0
        assert corr[0, 1] == 0.0

    def test_ledoit_wolf_shrinkage_bounds_and_psd(self) -> None:
        prices = generate_fallback_prices(
            ["SPY", "QQQ", "TLT", "GLD", "NVDA"], date(2024, 1, 1), date(2024, 8, 1), seed=5
        )
        stats_lw = estimate_return_statistics(prices, cov_method="ledoit_wolf")
        assert stats_lw.cov_method == "ledoit_wolf"
        assert 0.0 <= stats_lw.shrinkage_intensity <= 1.0
        eigvals = np.linalg.eigvalsh(stats_lw.cov_annualized)
        assert np.all(eigvals >= -1e-12)
        assert np.allclose(stats_lw.cov_annualized, stats_lw.cov_annualized.T)

    def test_antithetic_variates_symmetry_and_reproducibility(self) -> None:
        corr = np.array([[1.0, 0.5], [0.5, 1.0]])
        chol = robust_cholesky(corr * 0.04)
        draws = sample_correlated_innovations(
            2_000, chol, distribution="normal", use_antithetic=True, rng=np.random.default_rng(7)
        )
        # First half and second half are exact negatives -> zero empirical mean.
        assert np.allclose(np.mean(draws, axis=0), 0.0, atol=1e-14)
        assert np.allclose(draws[:1_000], -draws[1_000:], atol=1e-14)

    def test_daily_rebalanced_mode_runs_and_preserves_initial_value(self) -> None:
        prices = generate_fallback_prices(["SPY", "QQQ", "TLT"], date(2023, 1, 1), date(2024, 6, 1))
        stats = estimate_return_statistics(prices)
        sim_bh = run_monte_carlo_simulation(
            stats, [0.4, 0.4, 0.2], horizon_days=60, n_paths=1_000, rebalance="buy_and_hold", seed=9
        )
        sim_daily = run_monte_carlo_simulation(
            stats, [0.4, 0.4, 0.2], horizon_days=60, n_paths=1_000, rebalance="daily", seed=9
        )
        assert sim_daily.rebalance == "daily"
        assert np.all(sim_daily.portfolio_paths[:, 0] == 100_000.0)
        assert np.all(sim_daily.portfolio_paths > 0.0)
        assert not np.allclose(sim_bh.portfolio_paths[:, -1], sim_daily.portfolio_paths[:, -1])

    def test_var_mcse_positive_and_shrinks_with_sample_size(self) -> None:
        from src.monte_carlo import compute_var_mcse

        rng = np.random.default_rng(1)
        small = rng.normal(0.05, 0.18, size=1_000)
        large = rng.normal(0.05, 0.18, size=20_000)
        se_small = compute_var_mcse(small, confidence_level=0.95)
        se_large = compute_var_mcse(large, confidence_level=0.95)
        assert se_small > 0.0
        assert se_large > 0.0
        assert se_large < se_small
