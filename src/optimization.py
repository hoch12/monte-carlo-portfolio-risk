"""Long-only portfolio optimization and efficient frontier computation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.monte_carlo import ReturnStatistics


@dataclass(frozen=True)
class OptimalPortfolio:
    """Summary of an optimized long-only portfolio allocation."""

    name: str
    weights: np.ndarray
    expected_return: float
    volatility: float
    sharpe_ratio: float
    risk_contributions: np.ndarray


@dataclass(frozen=True)
class EfficientFrontierResult:
    """Bundle of optimal portfolios, frontier curve, and random feasible portfolio cloud."""

    tickers: list[str]
    current: OptimalPortfolio
    min_variance: OptimalPortfolio
    max_sharpe: OptimalPortfolio
    risk_parity: OptimalPortfolio
    frontier_returns: np.ndarray
    frontier_volatilities: np.ndarray
    frontier_sharpes: np.ndarray
    cloud_returns: np.ndarray
    cloud_volatilities: np.ndarray
    cloud_sharpes: np.ndarray
    risk_free_rate: float


def _portfolio_stats(
    weights: np.ndarray,
    drift: np.ndarray,
    cov: np.ndarray,
    risk_free_rate: float,
) -> tuple[float, float, float, np.ndarray]:
    """Compute (expected_return, volatility, sharpe_ratio, pct_risk_contributions)."""
    w = np.asarray(weights, dtype=float)
    exp_ret = float(w @ drift)
    cov_w = cov @ w
    vol = float(np.sqrt(max(float(w @ cov_w), 0.0)))
    sharpe = float((exp_ret - risk_free_rate) / vol) if vol > 1e-12 else 0.0
    risk_contrib = (w * cov_w) / (vol * vol) if vol > 1e-12 else np.zeros_like(w)
    return exp_ret, vol, sharpe, risk_contrib


def _build_optimal_portfolio(
    name: str,
    weights: np.ndarray,
    drift: np.ndarray,
    cov: np.ndarray,
    risk_free_rate: float,
) -> OptimalPortfolio:
    w = np.maximum(np.asarray(weights, dtype=float), 0.0)
    w_sum = float(w.sum())
    w = w / w_sum if w_sum > 0.0 else np.full_like(w, 1.0 / len(w))
    exp_ret, vol, sharpe, rc = _portfolio_stats(w, drift, cov, risk_free_rate)
    return OptimalPortfolio(
        name=name,
        weights=w,
        expected_return=exp_ret,
        volatility=vol,
        sharpe_ratio=sharpe,
        risk_contributions=rc,
    )


def optimize_min_variance(
    drift: np.ndarray, cov: np.ndarray, risk_free_rate: float = 0.04
) -> OptimalPortfolio:
    """Solve for the long-only Global Minimum Variance Portfolio (GMVP)."""
    n = len(drift)
    x0 = np.full(n, 1.0 / n)
    if n == 1:
        return _build_optimal_portfolio("Min Variance", x0, drift, cov, risk_free_rate)

    res = minimize(
        lambda w: float(w @ cov @ w),
        x0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 400},
    )
    w_opt = res.x if res.success else x0
    return _build_optimal_portfolio("Min Variance", w_opt, drift, cov, risk_free_rate)


def optimize_max_sharpe(
    drift: np.ndarray, cov: np.ndarray, risk_free_rate: float = 0.04
) -> OptimalPortfolio:
    """Solve for the long-only Maximum Sharpe Ratio (Tangency) Portfolio."""
    n = len(drift)
    x0 = np.full(n, 1.0 / n)
    if n == 1:
        return _build_optimal_portfolio("Max Sharpe", x0, drift, cov, risk_free_rate)

    def neg_sharpe(w: np.ndarray) -> float:
        vol = float(np.sqrt(max(float(w @ cov @ w), 0.0)))
        if vol <= 1e-12:
            return 0.0
        return -float((w @ drift - risk_free_rate) / vol)

    res = minimize(
        neg_sharpe,
        x0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 400},
    )
    w_opt = res.x if res.success else x0
    return _build_optimal_portfolio("Max Sharpe", w_opt, drift, cov, risk_free_rate)


def optimize_risk_parity(
    drift: np.ndarray, cov: np.ndarray, risk_free_rate: float = 0.04
) -> OptimalPortfolio:
    """Solve for the long-only Equal Risk Contribution (Risk Parity) Portfolio."""
    n = len(drift)
    x0 = np.full(n, 1.0 / n)
    if n == 1:
        return _build_optimal_portfolio("Risk Parity", x0, drift, cov, risk_free_rate)

    vols = np.sqrt(np.maximum(np.diag(cov), 0.0))
    if np.all(vols <= 1e-12):
        return _build_optimal_portfolio("Risk Parity", x0, drift, cov, risk_free_rate)

    # Inverse-volatility initialization provides fast, stable convergence.
    inv_vol = np.where(vols > 1e-12, 1.0 / np.maximum(vols, 1e-12), 0.0)
    init = inv_vol / inv_vol.sum() if inv_vol.sum() > 0 else x0
    target_rc = 1.0 / n

    def objective(w: np.ndarray) -> float:
        cov_w = cov @ w
        port_var = float(w @ cov_w)
        if port_var <= 1e-18:
            return 0.0
        rc = (w * cov_w) / port_var
        return float(np.sum((rc - target_rc) ** 2))

    res = minimize(
        objective,
        init,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w_opt = res.x if res.success else init
    return _build_optimal_portfolio("Risk Parity", w_opt, drift, cov, risk_free_rate)


def compute_efficient_frontier(
    stats: ReturnStatistics,
    current_weights: np.ndarray | list[float],
    risk_free_rate: float = 0.04,
    n_frontier_points: int = 35,
    n_random_portfolios: int = 1_200,
    seed: int = 42,
) -> EfficientFrontierResult:
    """Compute optimal allocations, efficient frontier curve, and random feasible cloud."""
    drift = stats.annualized_drift
    cov = stats.cov_annualized
    n = len(stats.tickers)

    current = _build_optimal_portfolio(
        "Current Portfolio", np.asarray(current_weights, dtype=float), drift, cov, risk_free_rate
    )
    min_var = optimize_min_variance(drift, cov, risk_free_rate)
    max_sharpe = optimize_max_sharpe(drift, cov, risk_free_rate)
    risk_parity = optimize_risk_parity(drift, cov, risk_free_rate)

    # Trace upper (efficient) frontier from GMVP return up to max single-asset drift.
    r_min = min_var.expected_return
    r_max = float(np.max(drift))
    if n == 1 or abs(r_max - r_min) < 1e-6:
        f_rets = np.array([min_var.expected_return])
        f_vols = np.array([min_var.volatility])
        f_sharpes = np.array([min_var.sharpe_ratio])
    else:
        targets = np.linspace(r_min, r_max, n_frontier_points)
        f_ret_list: list[float] = []
        f_vol_list: list[float] = []
        f_sharpe_list: list[float] = []
        prev_w = min_var.weights.copy()

        for target_r in targets:
            res = minimize(
                lambda w: float(w @ cov @ w),
                prev_w,
                method="SLSQP",
                bounds=[(0.0, 1.0)] * n,
                constraints=[
                    {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
                    {"type": "eq", "fun": lambda w, tr=target_r: float(w @ drift - tr)},
                ],
                options={"ftol": 1e-11, "maxiter": 300},
            )
            if res.success:
                prev_w = res.x
                er, vol, sr, _ = _portfolio_stats(res.x, drift, cov, risk_free_rate)
                f_ret_list.append(er)
                f_vol_list.append(vol)
                f_sharpe_list.append(sr)

        if not f_ret_list:
            f_ret_list = [min_var.expected_return, max_sharpe.expected_return]
            f_vol_list = [min_var.volatility, max_sharpe.volatility]
            f_sharpe_list = [min_var.sharpe_ratio, max_sharpe.sharpe_ratio]

        f_rets = np.asarray(f_ret_list, dtype=float)
        f_vols = np.asarray(f_vol_list, dtype=float)
        f_sharpes = np.asarray(f_sharpe_list, dtype=float)

    # Sample feasible long-only portfolios with Dirichlet distribution for visual context.
    rng = np.random.default_rng(seed)
    rand_weights = rng.dirichlet(alpha=np.ones(n), size=n_random_portfolios)
    cloud_rets = rand_weights @ drift
    cloud_vars = np.einsum("ij,jk,ik->i", rand_weights, cov, rand_weights)
    cloud_vols = np.sqrt(np.maximum(cloud_vars, 0.0))
    cloud_sharpes = np.where(
        cloud_vols > 1e-12, (cloud_rets - risk_free_rate) / np.maximum(cloud_vols, 1e-12), 0.0
    )

    return EfficientFrontierResult(
        tickers=list(stats.tickers),
        current=current,
        min_variance=min_var,
        max_sharpe=max_sharpe,
        risk_parity=risk_parity,
        frontier_returns=f_rets,
        frontier_volatilities=f_vols,
        frontier_sharpes=f_sharpes,
        cloud_returns=cloud_rets,
        cloud_volatilities=cloud_vols,
        cloud_sharpes=cloud_sharpes,
        risk_free_rate=risk_free_rate,
    )


def build_optimal_weights_table(result: EfficientFrontierResult) -> pd.DataFrame:
    """Build side-by-side comparison table of Current vs. Optimal asset allocations."""
    portfolios = [result.current, result.min_variance, result.max_sharpe, result.risk_parity]
    data: dict[str, object] = {"Ticker": result.tickers}
    for port in portfolios:
        data[port.name] = port.weights
    return pd.DataFrame(data)


def build_optimal_metrics_table(result: EfficientFrontierResult) -> pd.DataFrame:
    """Build summary risk/return metrics table across Current and Optimal portfolios."""
    rows = []
    for port in (result.current, result.min_variance, result.max_sharpe, result.risk_parity):
        rows.append(
            {
                "Portfolio": port.name,
                "Expected Return": port.expected_return,
                "Annual Volatility": port.volatility,
                "Sharpe Ratio": port.sharpe_ratio,
                "Max Weight": float(np.max(port.weights)),
            }
        )
    return pd.DataFrame(rows)
