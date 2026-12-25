"""Interactive Streamlit Dashboard for Monte Carlo Portfolio Risk & Stress-Testing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import (
    DEFAULT_TICKERS,
    PORTFOLIO_PRESETS,
    DataValidationError,
    load_price_data,
    normalize_tickers,
    normalize_weights,
)
from src.monte_carlo import (
    STRESS_PRESETS,
    StressConfig,
    apply_stress_scenario,
    estimate_return_statistics,
    run_monte_carlo_simulation,
)
from src.optimization import (
    build_optimal_metrics_table,
    build_optimal_weights_table,
    compute_efficient_frontier,
)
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

st.set_page_config(
    page_title="Monte Carlo Portfolio Risk Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 2.5rem;
        max-width: 1460px;
    }
    .engine-header {
        border-bottom: 1px solid #1F2937;
        padding-bottom: 0.75rem;
        margin-bottom: 1rem;
    }
    .engine-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #F9FAFB;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .engine-subtitle {
        font-size: 0.92rem;
        color: #9CA3AF;
        margin-top: 0.25rem;
    }
    .kpi-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 0.5rem;
        min-height: 108px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .kpi-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #9CA3AF;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.36rem;
        font-weight: 700;
        color: #F9FAFB;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #22D3EE;
        margin-top: 0.2rem;
    }
    .kpi-sub-risk {
        font-size: 0.78rem;
        color: #FB7185;
        margin-top: 0.2rem;
    }
    .status-pill {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        margin-right: 0.45rem;
        margin-bottom: 0.35rem;
    }
    .pill-live {
        background: rgba(52, 211, 153, 0.14);
        color: #34D399;
        border: 1px solid rgba(52, 211, 153, 0.35);
    }
    .pill-cache {
        background: rgba(34, 211, 238, 0.14);
        color: #22D3EE;
        border: 1px solid rgba(34, 211, 238, 0.35);
    }
    .pill-fallback {
        background: rgba(251, 191, 36, 0.14);
        color: #FBBF24;
        border: 1px solid rgba(251, 191, 36, 0.35);
    }
    .pill-stress {
        background: rgba(251, 113, 133, 0.16);
        color: #FB7185;
        border: 1px solid rgba(251, 113, 133, 0.45);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _format_currency(value: float) -> str:
    """Format dollar values with the sign before the currency symbol (e.g., -$1,087)."""
    if value < 0:
        return f"-${abs(value):,.0f}"
    return f"${value:,.0f}"


def _format_signed_currency(value: float) -> str:
    """Format dollar deltas with explicit leading sign before the symbol."""
    if value < 0:
        return f"-${abs(value):,.0f}"
    return f"+${value:,.0f}"


def _render_kpi_card(label: str, value: str, subtext: str = "", risk: bool = False) -> str:
    sub_cls = "kpi-sub-risk" if risk else "kpi-sub"
    sub_html = f'<div class="{sub_cls}">{subtext}</div>' if subtext else ""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"{sub_html}"
        f"</div>"
    )


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_fetch_prices(
    tickers_tuple: tuple[str, ...],
    lookback_years: int,
    force_refresh: bool,
):
    return load_price_data(
        tickers=list(tickers_tuple),
        lookback_years=lookback_years,
        force_refresh=force_refresh,
        allow_fallback=True,
    )


def main() -> None:
    st.markdown(
        """
        <div class="engine-header">
            <div class="engine-title">Monte Carlo Portfolio Risk &amp; Stress-Testing Engine</div>
            <div class="engine-subtitle">
                Correlated GBM &amp; Multivariate Student-t Simulation, VaR Backtesting,
                Multi-Scenario Stress Lab, and Markowitz / Risk-Parity Optimization
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Portfolio Configuration")

        preset_names = ["Custom"] + list(PORTFOLIO_PRESETS.keys())
        selected_preset = st.selectbox(
            "Portfolio Preset",
            options=preset_names,
            index=1,
            help="Select an institutional sample allocation or customize tickers and weights below.",
        )

        preset_weights = (
            PORTFOLIO_PRESETS[selected_preset]
            if selected_preset in PORTFOLIO_PRESETS
            else PORTFOLIO_PRESETS["Default Growth & Hedge"]
        )
        default_ticker_str = (
            ", ".join(preset_weights.keys())
            if selected_preset != "Custom"
            else ", ".join(DEFAULT_TICKERS)
        )

        raw_tickers = st.text_input(
            "Tickers (comma-separated)",
            value=default_ticker_str,
            key=f"tickers_{selected_preset}",
            help="Enter equity, ETF, or bond tickers supported by Yahoo Finance.",
        )

        try:
            tickers = normalize_tickers(raw_tickers)
        except DataValidationError as exc:
            st.error(str(exc))
            st.stop()

        if len(tickers) > 12:
            st.warning("Using first 12 tickers to keep simulation and visuals responsive.")
            tickers = tickers[:12]

        st.subheader("Asset Weights (%)")
        auto_normalize = st.checkbox("Auto-normalize weights to 100%", value=True)

        default_equal = round(100.0 / len(tickers), 1)
        raw_weight_inputs: list[float] = []
        for ticker in tickers:
            default_pct = preset_weights.get(ticker, default_equal / 100.0) * 100.0
            val = st.number_input(
                f"{ticker} weight (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(round(default_pct, 2)),
                step=1.0,
                key=f"weight_{selected_preset}_{ticker}",
            )
            raw_weight_inputs.append(val)

        raw_sum = float(sum(raw_weight_inputs))
        if raw_sum <= 0.0:
            st.error("Total portfolio weight must be greater than 0%.")
            st.stop()
        if not auto_normalize and abs(raw_sum - 100.0) > 0.01:
            st.error(
                f"Weights sum to {raw_sum:.2f}%. Adjust to 100.00% or enable auto-normalization."
            )
            st.stop()

        if abs(raw_sum - 100.0) > 0.01:
            st.caption(f"Raw sum: {raw_sum:.1f}% (auto-normalized to 100.0%)")
        else:
            st.caption(f"Weight sum: {raw_sum:.1f}%")

        weights_requested = normalize_weights(raw_weight_inputs)

        st.divider()
        st.header("Simulation Parameters")
        initial_investment = st.number_input(
            "Initial Investment ($)",
            min_value=1_000.0,
            max_value=100_000_000.0,
            value=100_000.0,
            step=10_000.0,
            format="%.0f",
        )
        lookback_years = st.selectbox(
            "Historical Lookback (Years)",
            options=[1, 2, 3, 5],
            index=2,
        )
        horizon_days = st.slider(
            "Time Horizon (Trading Days)",
            min_value=10,
            max_value=252,
            value=252,
            step=1,
        )
        n_paths = st.select_slider(
            "Number of Simulations",
            options=[1_000, 2_500, 5_000, 10_000, 20_000, 30_000, 50_000],
            value=10_000,
        )
        confidence_pct = st.selectbox(
            "Primary Confidence Level",
            options=[95, 99],
            index=0,
            format_func=lambda x: f"{x}%",
        )
        confidence_level = confidence_pct / 100.0

        dist_label = st.radio(
            "Return Distribution Model",
            options=["Normal GBM", "Multivariate Student-t"],
            index=0,
        )
        primary_distribution = "normal" if dist_label == "Normal GBM" else "student_t"
        student_t_df = st.slider(
            "Student-t Degrees of Freedom (nu)",
            min_value=3,
            max_value=30,
            value=5,
            step=1,
            help="Lower nu produces heavier crash tails. Covariance is normalized to match GBM.",
        )
        if student_t_df <= 4:
            st.caption("Note: For nu <= 4, theoretical kurtosis is infinite (extreme tail risk).")

        cov_label = st.selectbox(
            "Covariance Estimator",
            options=["Sample Covariance", "Ledoit-Wolf Shrinkage"],
            index=0,
            help="Shrinkage reduces estimation noise on shorter lookback windows.",
        )
        cov_method = "ledoit_wolf" if cov_label == "Ledoit-Wolf Shrinkage" else "sample"

        rebal_label = st.radio(
            "Portfolio Rebalancing",
            options=["Buy & Hold", "Daily Rebalanced"],
            index=0,
            horizontal=True,
        )
        rebalance_mode = "buy_and_hold" if rebal_label == "Buy & Hold" else "daily"

        use_antithetic = st.checkbox(
            "Antithetic variates (variance reduction)",
            value=True,
            help="Pairs each draw z with -z to reduce Monte Carlo sampling noise.",
        )

        risk_free_rate_pct = st.number_input(
            "Risk-Free Rate (% annualized)",
            min_value=0.0,
            max_value=15.0,
            value=4.0,
            step=0.25,
        )
        seed = st.number_input(
            "Random Seed",
            min_value=0,
            max_value=999_999,
            value=42,
            step=1,
        )

        st.divider()
        st.header("Custom Stress Scenario")
        stress_enabled = st.toggle("Enable Stress Scenario", value=False)
        preset_options = ["Custom"] + list(STRESS_PRESETS.keys())
        stress_preset_name = st.selectbox(
            "Scenario Preset",
            options=preset_options,
            index=1,
            disabled=not stress_enabled,
        )
        if stress_preset_name in STRESS_PRESETS:
            base_cfg = STRESS_PRESETS[stress_preset_name]
        else:
            base_cfg = StressConfig(
                enabled=True,
                name="Custom",
                volatility_multiplier=1.5,
                correlation_shift=0.40,
                annual_drift_shock=-0.10,
                initial_drawdown_shock=-0.05,
            )

        vol_mult = st.slider(
            "Volatility Shock Multiplier",
            min_value=1.0,
            max_value=3.0,
            value=float(base_cfg.volatility_multiplier) if stress_enabled else 1.0,
            step=0.1,
            disabled=not stress_enabled,
        )
        corr_shift = st.slider(
            "Correlation Spike Toward +1.0",
            min_value=0.0,
            max_value=1.0,
            value=float(base_cfg.correlation_shift) if stress_enabled else 0.0,
            step=0.05,
            disabled=not stress_enabled,
        )
        drift_shock_pct = st.slider(
            "Annualized Drift Shock (%)",
            min_value=-40,
            max_value=20,
            value=int(round(base_cfg.annual_drift_shock * 100)) if stress_enabled else 0,
            step=5,
            disabled=not stress_enabled,
        )
        gap_shock_pct = st.slider(
            "Immediate Market Drawdown Shock (%)",
            min_value=-50,
            max_value=0,
            value=int(round(base_cfg.initial_drawdown_shock * 100)) if stress_enabled else 0,
            step=5,
            disabled=not stress_enabled,
        )

        st.divider()
        force_refresh = st.button("Refresh Market Data", use_container_width=True)

    # Fetch and validate market data
    with st.spinner("Loading and validating market data..."):
        load_result = _cached_fetch_prices(
            tuple(tickers),
            lookback_years=int(lookback_years),
            force_refresh=bool(force_refresh),
        )

    prices = load_result.prices
    active_tickers = list(prices.columns)

    if active_tickers != tickers:
        weight_map = dict(zip(tickers, weights_requested, strict=True))
        weights = normalize_weights([weight_map[t] for t in active_tickers])
    else:
        weights = weights_requested

    stats = estimate_return_statistics(prices, cov_method=cov_method)  # type: ignore[arg-type]

    # Status pills bar
    source_pill_map = {
        "yfinance": ("pill-live", "DATA: LIVE YFINANCE"),
        "cache": ("pill-cache", "DATA: LOCAL CACHE"),
        "fallback": ("pill-fallback", "DATA: SYNTHETIC FALLBACK"),
    }
    pill_cls, pill_text = source_pill_map.get(load_result.source, ("pill-cache", "DATA: LOADED"))
    pills_html = f'<span class="status-pill {pill_cls}">{pill_text}</span>'
    pills_html += (
        f'<span class="status-pill pill-cache">'
        f"{len(prices)} ALIGNED DAYS | {prices.index.min().strftime('%Y-%m-%d')} "
        f"TO {prices.index.max().strftime('%Y-%m-%d')}</span>"
    )
    if cov_method == "ledoit_wolf":
        pills_html += (
            f'<span class="status-pill pill-cache">'
            f"LEDOIT-WOLF SHRINKAGE: {stats.shrinkage_intensity:.3f}</span>"
        )
    if use_antithetic:
        pills_html += '<span class="status-pill pill-cache">ANTITHETIC VARIATES: ON</span>'
    if stress_enabled:
        pills_html += (
            f'<span class="status-pill pill-stress">'
            f"STRESS ACTIVE: {stress_preset_name.upper()} "
            f"({vol_mult:.1f}x VOL | CORR +{corr_shift:.2f})</span>"
        )
    st.markdown(pills_html, unsafe_allow_html=True)

    for msg in load_result.warnings:
        if load_result.source == "fallback":
            st.warning(msg)
        else:
            st.info(msg)

    stress_config = StressConfig(
        enabled=stress_enabled,
        name=stress_preset_name if stress_enabled else "Baseline",
        volatility_multiplier=float(vol_mult),
        correlation_shift=float(corr_shift),
        annual_drift_shock=drift_shock_pct / 100.0,
        initial_drawdown_shock=gap_shock_pct / 100.0,
    )

    risk_free_rate = risk_free_rate_pct / 100.0
    benchmark_ticker = "SPY" if "SPY" in active_tickers else active_tickers[0]

    with st.spinner(f"Running {n_paths:,} correlated simulations across {horizon_days} days..."):
        normal_sim = run_monte_carlo_simulation(
            stats=stats,
            weights=weights,
            initial_investment=initial_investment,
            horizon_days=horizon_days,
            n_paths=int(n_paths),
            distribution="normal",
            stress_config=stress_config,
            seed=int(seed),
            use_antithetic=use_antithetic,
            rebalance=rebalance_mode,  # type: ignore[arg-type]
        )
        student_t_sim = run_monte_carlo_simulation(
            stats=stats,
            weights=weights,
            initial_investment=initial_investment,
            horizon_days=horizon_days,
            n_paths=int(n_paths),
            distribution="student_t",
            degrees_of_freedom=float(student_t_df),
            stress_config=stress_config,
            seed=int(seed) + 10_000,
            use_antithetic=use_antithetic,
            rebalance=rebalance_mode,  # type: ignore[arg-type]
        )

    active_sim = normal_sim if primary_distribution == "normal" else student_t_sim
    perf = compute_performance_summary(
        stats,
        prices,
        active_sim,
        risk_free_rate=risk_free_rate,
        benchmark_ticker=benchmark_ticker,
    )

    mc_var_95 = compute_empirical_var_cvar(
        active_sim.portfolio_terminal_returns,
        initial_investment=initial_investment,
        confidence_level=0.95,
        horizon_days=horizon_days,
        method=dist_label,
    )
    mc_var_99 = compute_empirical_var_cvar(
        active_sim.portfolio_terminal_returns,
        initial_investment=initial_investment,
        confidence_level=0.99,
        horizon_days=horizon_days,
        method=dist_label,
    )

    comparison_df = build_var_comparison_table(
        prices=prices,
        stats=stats,
        weights=weights,
        initial_investment=initial_investment,
        horizon_days=horizon_days,
        normal_sim=normal_sim,
        student_t_sim=student_t_sim,
        confidence_levels=(0.95, 0.99),
        stress_config=stress_config,
    )

    tab_sim, tab_compare, tab_stress, tab_corr, tab_opt, tab_math = st.tabs(
        [
            "Simulation & Tail Risk",
            "VaR Comparison & Backtest",
            "Stress-Testing Lab",
            "Correlations & Diversification",
            "Portfolio Optimization",
            "Methodology & Math",
        ]
    )

    # ---- TAB 1: Simulation & Tail Risk ----
    with tab_sim:
        exp_ret_pct = (perf.expected_terminal_value / initial_investment - 1.0) * 100.0
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        with col1:
            st.markdown(
                _render_kpi_card(
                    "Expected Value",
                    _format_currency(perf.expected_terminal_value),
                    f"{exp_ret_pct:+.1f}% expected",
                ),
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                _render_kpi_card(
                    "95% VaR",
                    _format_currency(mc_var_95.var_dollar),
                    f"{mc_var_95.var_pct * 100:.2f}% (SE {mc_var_95.var_mcse_pct * 100:.2f}%)",
                    risk=True,
                ),
                unsafe_allow_html=True,
            )
        with col3:
            st.markdown(
                _render_kpi_card(
                    "95% CVaR (ES)",
                    _format_currency(mc_var_95.cvar_dollar),
                    f"{mc_var_95.cvar_pct * 100:.2f}% tail mean",
                    risk=True,
                ),
                unsafe_allow_html=True,
            )
        with col4:
            st.markdown(
                _render_kpi_card(
                    "99% VaR",
                    _format_currency(mc_var_99.var_dollar),
                    f"{mc_var_99.var_pct * 100:.2f}% (SE {mc_var_99.var_mcse_pct * 100:.2f}%)",
                    risk=True,
                ),
                unsafe_allow_html=True,
            )
        with col5:
            st.markdown(
                _render_kpi_card(
                    "99% CVaR (ES)",
                    _format_currency(mc_var_99.cvar_dollar),
                    f"{mc_var_99.cvar_pct * 100:.2f}% tail mean",
                    risk=True,
                ),
                unsafe_allow_html=True,
            )
        with col6:
            st.markdown(
                _render_kpi_card(
                    "Median Max DD",
                    f"{perf.drawdowns.median_max_drawdown * 100:.1f}%",
                    f"95th pct: {perf.drawdowns.p95_max_drawdown * 100:.1f}%",
                    risk=True,
                ),
                unsafe_allow_html=True,
            )

        s1, s2, s3, s4, s5, s6, s7 = st.columns(7)
        s1.metric("Annualized Drift", f"{perf.expected_annual_return * 100:.2f}%")
        s2.metric("Annual Volatility", f"{perf.annualized_volatility * 100:.2f}%")
        s3.metric("Sharpe Ratio", f"{perf.sharpe_ratio:.2f}")
        s4.metric("Sortino Ratio", f"{perf.sortino_ratio:.2f}")
        s5.metric("Calmar Ratio", f"{perf.calmar_ratio:.2f}")
        s6.metric("Prob. of Loss", f"{perf.probability_of_loss * 100:.1f}%")
        beta_str = f"{perf.benchmark_beta:.2f}" if perf.benchmark_beta is not None else "N/A"
        s7.metric(f"Beta vs {benchmark_ticker}", beta_str)

        st.plotly_chart(
            build_fan_chart(
                portfolio_paths=active_sim.portfolio_paths,
                initial_investment=initial_investment,
                sample_paths_count=25,
                seed=int(seed),
                title=(
                    f"Simulated Portfolio Trajectories ({dist_label}, {rebal_label}, "
                    f"{n_paths:,} paths, {horizon_days} days)"
                ),
            ),
            use_container_width=True,
        )

        view_col, dl1, dl2 = st.columns([2, 1, 1])
        with view_col:
            hist_mode = st.radio(
                "Terminal Histogram Axis",
                options=["dollars", "returns"],
                format_func=lambda v: "Portfolio Value ($)" if v == "dollars" else "Return (%)",
                horizontal=True,
            )
        with dl1:
            csv_bytes = comparison_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download VaR Report (CSV)",
                data=csv_bytes,
                file_name="portfolio_var_report.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with dl2:
            json_report = build_json_report(
                tickers=active_tickers,
                weights=weights,
                data_source=load_result.source,
                initial_investment=initial_investment,
                horizon_days=horizon_days,
                n_paths=int(n_paths),
                distribution=primary_distribution,
                cov_method=cov_method,
                rebalance=rebalance_mode,
                use_antithetic=use_antithetic,
                perf=perf,
                comparison_df=comparison_df,
                stress_config=stress_config,
            )
            st.download_button(
                "Download Risk Snapshot (JSON)",
                data=json_report,
                file_name="portfolio_risk_snapshot.json",
                mime="application/json",
                use_container_width=True,
            )

        left_chart, right_chart = st.columns(2)
        with left_chart:
            st.plotly_chart(
                build_terminal_distribution_chart(
                    portfolio_terminal_returns=active_sim.portfolio_terminal_returns,
                    initial_investment=initial_investment,
                    var_95_pct=mc_var_95.var_pct,
                    cvar_95_pct=mc_var_95.cvar_pct,
                    var_99_pct=mc_var_99.var_pct,
                    cvar_99_pct=mc_var_99.cvar_pct,
                    view_mode=hist_mode,
                ),
                use_container_width=True,
            )
        with right_chart:
            st.plotly_chart(
                build_drawdown_distribution_chart(perf.drawdowns.max_drawdowns),
                use_container_width=True,
            )

    # ---- TAB 2: VaR Comparison & Backtest ----
    with tab_compare:
        st.subheader("Unified VaR & Expected Shortfall Comparison")
        if stress_enabled:
            st.caption(
                "Stress parameters apply to Parametric, Normal Monte Carlo, and Student-t "
                "Monte Carlo models. Historical Simulation remains anchored to unshocked "
                "empirical price history for baseline contrast."
            )

        display_df = comparison_df[
            ["Confidence", "Methodology", "VaR (%)", "CVaR (%)", "VaR ($)", "CVaR ($)", "Notes"]
        ].copy()
        display_df["VaR (%)"] = display_df["VaR (%)"].map(lambda v: f"{v * 100:.2f}%")
        display_df["CVaR (%)"] = display_df["CVaR (%)"].map(lambda v: f"{v * 100:.2f}%")
        display_df["VaR ($)"] = display_df["VaR ($)"].map(_format_currency)
        display_df["CVaR ($)"] = display_df["CVaR ($)"].map(_format_currency)
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        bar_unit = st.radio(
            "Comparison Unit",
            options=["dollars", "percent"],
            format_func=lambda v: "Dollar Loss ($)" if v == "dollars" else "Percent Loss (%)",
            horizontal=True,
        )
        c_left, c_right = st.columns(2)
        with c_left:
            st.plotly_chart(
                build_var_comparison_chart(
                    comparison_df=comparison_df,
                    confidence_level=confidence_level,
                    unit=bar_unit,
                ),
                use_container_width=True,
            )
        with c_right:
            st.plotly_chart(
                build_tail_overlay_chart(
                    normal_returns=normal_sim.portfolio_terminal_returns,
                    student_t_returns=student_t_sim.portfolio_terminal_returns,
                    degrees_of_freedom=float(student_t_df),
                ),
                use_container_width=True,
            )

        norm_cvar_row = comparison_df[
            (np.isclose(comparison_df["ConfidenceValue"], confidence_level))
            & (comparison_df["Methodology"].str.contains("Normal GBM"))
        ].iloc[0]
        t_cvar_row = comparison_df[
            (np.isclose(comparison_df["ConfidenceValue"], confidence_level))
            & (comparison_df["Methodology"].str.contains("Student-t"))
        ].iloc[0]
        delta_cvar = float(t_cvar_row["CVaR ($)"] - norm_cvar_row["CVaR ($)"])
        if delta_cvar > 0:
            delta_note = (
                f"At {confidence_pct}% confidence over {horizon_days} days, Multivariate Student-t "
                f"(df={student_t_df}) produces a CVaR uplift of {_format_signed_currency(delta_cvar)} "
                f"relative to Normal GBM due to heavier crash tails."
            )
        else:
            delta_note = (
                f"At {confidence_pct}% confidence over {horizon_days} days, Multivariate Student-t "
                f"(df={student_t_df}) differs by {_format_signed_currency(delta_cvar)} in CVaR "
                f"relative to Normal GBM. Over multi-month horizons, daily shock aggregation "
                f"narrows the tail gap via the Central Limit Theorem; try shorter horizons "
                f"(e.g., 10-30 days) or lower df to inspect acute fat-tail divergence."
            )
        st.info(delta_note)

        st.divider()
        st.subheader(f"Historical VaR Backtest & Kupiec POF Test ({confidence_pct}%, 1-Day)")
        backtest = run_var_backtest(
            prices=prices,
            weights=weights,
            confidence_level=confidence_level,
            window_days=126,
        )
        zone_pill_cls = {
            "Green": "pill-live",
            "Yellow": "pill-fallback",
            "Red": "pill-stress",
        }[backtest.basel_zone]
        st.markdown(
            f'<span class="status-pill {zone_pill_cls}">'
            f"BASEL TRAFFIC LIGHT: {backtest.basel_zone.upper()}</span>"
            f'<span class="status-pill pill-cache">'
            f"HISTORICAL SKEW: {perf.historical_skewness:+.2f} | "
            f"EXCESS KURTOSIS: {perf.historical_excess_kurtosis:+.2f}</span>",
            unsafe_allow_html=True,
        )
        b1, b2, b3, b4, b5 = st.columns(5)
        b1.metric("Backtest Days", f"{backtest.n_observations:,}")
        b2.metric("Actual Breaches", f"{backtest.n_breaches}")
        b3.metric("Expected Breaches", f"{backtest.expected_breaches:.1f}")
        b4.metric("Kupiec LR Statistic", f"{backtest.kupiec_lr_stat:.3f}")
        b5.metric("Kupiec p-value", f"{backtest.kupiec_p_value:.3f}")

        st.plotly_chart(build_backtest_chart(backtest), use_container_width=True)

        u_left, u_right = st.columns(2)
        with u_left:
            dd_series = compute_historical_drawdown_series(prices, weights)
            st.plotly_chart(build_underwater_chart(dd_series), use_container_width=True)
        with u_right:
            rolling_vol_df = compute_rolling_volatility(prices, weights, windows=(30, 60))
            st.plotly_chart(build_rolling_volatility_chart(rolling_vol_df), use_container_width=True)

    # ---- TAB 3: Stress-Testing Lab ----
    with tab_stress:
        st.subheader("Multi-Scenario Crisis Stress Matrix")
        st.caption(
            f"Compares Baseline against all built-in institutional crisis regimes under "
            f"{dist_label} dynamics ({horizon_days} days, {confidence_pct}% confidence, "
            f"3,000 antithetic paths per scenario)."
        )
        stress_paths = min(int(n_paths), 4_000)
        stress_df = run_stress_matrix(
            stats=stats,
            weights=weights,
            initial_investment=initial_investment,
            horizon_days=horizon_days,
            n_paths=stress_paths,
            confidence_level=confidence_level,
            distribution=primary_distribution,
            degrees_of_freedom=float(student_t_df),
            use_antithetic=True,
            seed=int(seed),
        )

        st.plotly_chart(
            build_stress_matrix_chart(stress_df, confidence_level=confidence_level),
            use_container_width=True,
        )

        stress_display = stress_df.copy()
        stress_display["Expected Value ($)"] = stress_display["Expected Value ($)"].map(
            _format_currency
        )
        stress_display["Annual Volatility"] = stress_display["Annual Volatility"].map(
            lambda v: f"{v * 100:.2f}%"
        )
        stress_display["VaR (%)"] = stress_display["VaR (%)"].map(lambda v: f"{v * 100:.2f}%")
        stress_display["CVaR (%)"] = stress_display["CVaR (%)"].map(lambda v: f"{v * 100:.2f}%")
        stress_display["VaR ($)"] = stress_display["VaR ($)"].map(_format_currency)
        stress_display["CVaR ($)"] = stress_display["CVaR ($)"].map(_format_currency)
        stress_display["Median Max DD"] = stress_display["Median Max DD"].map(
            lambda v: f"{v * 100:.1f}%"
        )
        stress_display["Prob. of Loss"] = stress_display["Prob. of Loss"].map(
            lambda v: f"{v * 100:.1f}%"
        )
        st.dataframe(stress_display, use_container_width=True, hide_index=True)

    # ---- TAB 4: Correlations & Diversification ----
    with tab_corr:
        _, _, stressed_corr = apply_stress_scenario(stats, stress_config)

        if stress_enabled:
            h1, h2 = st.columns(2)
            with h1:
                st.plotly_chart(
                    build_correlation_heatmap(
                        stats.correlation_matrix,
                        active_tickers,
                        title="Baseline Historical Correlation Matrix",
                    ),
                    use_container_width=True,
                )
            with h2:
                st.plotly_chart(
                    build_correlation_heatmap(
                        stressed_corr,
                        active_tickers,
                        title=f"Stressed Correlation Matrix (shift +{corr_shift:.2f})",
                    ),
                    use_container_width=True,
                )
        else:
            st.plotly_chart(
                build_correlation_heatmap(
                    stats.correlation_matrix,
                    active_tickers,
                    title="Historical Asset Log-Return Correlation Matrix",
                ),
                use_container_width=True,
            )

        component_df = compute_component_var(
            stats=stats,
            weights=weights,
            initial_investment=initial_investment,
            confidence_level=confidence_level,
            horizon_days=horizon_days,
            stress_config=stress_config,
        )

        st.subheader(
            f"Euler Risk Contribution (Component VaR & CVaR, {confidence_pct}%)"
        )
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Diversification Ratio", f"{perf.diversification_ratio:.2f}x")
        d2.metric("Sum of Component VaR", _format_currency(float(component_df["Component VaR ($)"].sum())))
        d3.metric("Sum of Component CVaR", _format_currency(float(component_df["Component CVaR ($)"].sum())))
        d4.metric(
            "Sum of Standalone VaR",
            _format_currency(
                float((component_df["Weight"] * component_df["Standalone VaR %"]).sum() * initial_investment)
            ),
        )

        r_left, r_right = st.columns([0.95, 1.25])
        with r_left:
            st.plotly_chart(
                build_risk_contribution_chart(component_df),
                use_container_width=True,
            )
        with r_right:
            comp_display = component_df[
                [
                    "Ticker",
                    "Weight",
                    "Annual Volatility",
                    "Risk Contribution %",
                    "Component VaR ($)",
                    "Component CVaR ($)",
                ]
            ].copy()
            comp_display["Weight"] = comp_display["Weight"].map(lambda v: f"{v * 100:.1f}%")
            comp_display["Annual Volatility"] = comp_display["Annual Volatility"].map(
                lambda v: f"{v * 100:.1f}%"
            )
            comp_display["Risk Contribution %"] = comp_display["Risk Contribution %"].map(
                lambda v: f"{v * 100:.1f}%"
            )
            comp_display["Component VaR ($)"] = comp_display["Component VaR ($)"].map(
                _format_currency
            )
            comp_display["Component CVaR ($)"] = comp_display["Component CVaR ($)"].map(
                _format_currency
            )
            comp_display = comp_display.rename(
                columns={
                    "Annual Volatility": "Ann. Vol",
                    "Risk Contribution %": "Risk Share",
                    "Component VaR ($)": "Comp. VaR",
                    "Component CVaR ($)": "Comp. CVaR",
                }
            )
            st.dataframe(comp_display, use_container_width=True, hide_index=True)

        st.plotly_chart(
            build_historical_prices_chart(prices),
            use_container_width=True,
        )

    # ---- TAB 5: Portfolio Optimization ----
    with tab_opt:
        st.subheader("Long-Only Portfolio Optimization & Efficient Frontier")
        st.caption(
            f"Computed using {cov_label} annualized parameters and a risk-free rate of "
            f"{risk_free_rate_pct:.2f}% (no short selling, weights sum to 100%)."
        )
        frontier = compute_efficient_frontier(
            stats=stats,
            current_weights=weights,
            risk_free_rate=risk_free_rate,
            n_frontier_points=35,
            n_random_portfolios=1_200,
            seed=int(seed),
        )
        st.plotly_chart(build_efficient_frontier_chart(frontier), use_container_width=True)

        o_left, o_right = st.columns([1.15, 1.0])
        with o_left:
            st.markdown("#### Allocation Metrics Comparison")
            metrics_df = build_optimal_metrics_table(frontier)
            metrics_disp = metrics_df.copy()
            metrics_disp["Expected Return"] = metrics_disp["Expected Return"].map(
                lambda v: f"{v * 100:.2f}%"
            )
            metrics_disp["Annual Volatility"] = metrics_disp["Annual Volatility"].map(
                lambda v: f"{v * 100:.2f}%"
            )
            metrics_disp["Sharpe Ratio"] = metrics_disp["Sharpe Ratio"].map(lambda v: f"{v:.2f}")
            metrics_disp["Max Weight"] = metrics_disp["Max Weight"].map(lambda v: f"{v * 100:.1f}%")
            metrics_disp = metrics_disp.rename(
                columns={
                    "Expected Return": "Exp. Ret",
                    "Annual Volatility": "Ann. Vol",
                    "Sharpe Ratio": "Sharpe",
                    "Max Weight": "Max Wt",
                }
            )
            st.dataframe(metrics_disp, use_container_width=True, hide_index=True)
        with o_right:
            st.markdown("#### Optimal Asset Weights (%)")
            weights_df = build_optimal_weights_table(frontier)
            weights_disp = weights_df.copy()
            for col in weights_disp.columns:
                if col != "Ticker":
                    weights_disp[col] = weights_disp[col].map(lambda v: f"{v * 100:.1f}%")
            st.dataframe(weights_disp, use_container_width=True, hide_index=True)

    # ---- TAB 6: Methodology & Math ----
    with tab_math:
        st.subheader("Quantitative Model Specification")

        st.markdown("### 1. Daily Log Returns & Ledoit-Wolf Shrinkage Covariance")
        st.markdown(
            "Given aligned adjusted close prices $P_{i,t}$, daily logarithmic returns are "
            "$r_{i,t} = \\ln(P_{i,t} / P_{i,t-1})$. Annualized drift and volatility follow "
            "$\\Delta t = 1 / 252$:"
        )
        st.latex(
            r"\hat{\mu}_i = 252 \left(\bar{r}_{i,d} + \frac{1}{2} s_{i,d}^2\right), \qquad "
            r"\Sigma_{\text{LW}} = (1 - \delta) S + \delta \left(\frac{\operatorname{tr}(S)}{p}\right) I_p"
        )
        st.markdown(
            "Optional analytical Ledoit-Wolf shrinkage blends the sample covariance $S$ toward "
            "a scaled identity matrix to stabilize risk estimation and optimization."
        )

        st.markdown("### 2. Correlated GBM, Cholesky Decomposition & Antithetic Variates")
        st.latex(r"dS_{i,t} = \mu_i S_{i,t}\, dt + \sigma_i S_{i,t}\, dW_{i,t}")
        st.latex(
            r"r_{i,t+\Delta t} = \left(\mu_i - \frac{1}{2}\sigma_i^2\right)\Delta t "
            r"+ (L \mathbf{z}_t)_i, \qquad L L^T = \Sigma_d, \quad \mathbf{z}_t \sim \mathcal{N}(\mathbf{0}, I_d)"
        )
        st.markdown(
            "When **Antithetic Variates** are enabled, each Gaussian vector $\\mathbf{z}$ is paired "
            "with $-\\mathbf{z}$ to reduce Monte Carlo sampling variance without introducing bias."
        )

        st.markdown("### 3. Multivariate Student-t Fat-Tail Simulation")
        st.latex(
            r"\tilde{\mathbf{t}} = \sqrt{\frac{\nu - 2}{u}}\,\mathbf{z}, \qquad "
            r"u \sim \chi^2_\nu, \quad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, I_d)"
        )
        st.markdown(
            "Because $\\mathbb{E}[(\\nu - 2)/u] = 1$ for $u \\sim \\chi^2_\\nu$ ($\\nu > 2$), "
            "the scaling factor $\\sqrt{(\\nu - 2)/u}$ normalizes the covariance of "
            "$\\tilde{\\mathbf{t}}$ to $I_d$. Thus $L\\tilde{\\mathbf{t}}$ matches the exact "
            "covariance matrix of Normal GBM while injecting excess kurtosis "
            "$6 / (\\nu - 4)$ for $\\nu > 4$."
        )

        st.markdown("### 4. VaR, CVaR, Component VaR & Kupiec POF Backtest")
        st.latex(
            r"\text{VaR}_\alpha^{\text{param}} = -\mu_p + z_\alpha \sigma_p, \qquad "
            r"\text{CVaR}_\alpha^{\text{param}} = -\mu_p + \sigma_p \frac{\phi(z_\alpha)}{1 - \alpha}"
        )
        st.latex(
            r"\text{ComponentVaR}_i = w_i \left(-\mu_i T + z_\alpha \frac{(\Sigma w)_i}{\sigma_p}\sqrt{T}\right), \qquad "
            r"\text{LR}_{\text{POF}} = -2 \ln\!\left[\frac{(1-p)^{n-x} p^x}{(1-\hat{p})^{n-x} \hat{p}^x}\right] \sim \chi^2_1"
        )

        st.markdown("### 5. Stress-Testing Transformations")
        st.latex(
            r"R_{\text{stress}} = (1 - \alpha_c) R + \alpha_c \mathbf{1}\mathbf{1}^T, \qquad "
            r"\Sigma_{\text{stress}} = (k\,\text{diag}(\sigma))\, R_{\text{stress}}\, (k\,\text{diag}(\sigma))"
        )

        st.markdown("### 6. Portfolio Optimization Formulations")
        st.latex(
            r"\min_{w} \; w^T \Sigma w \;\text{ (GMVP)}, \qquad "
            r"\max_{w} \; \frac{w^T \mu - r_f}{\sqrt{w^T \Sigma w}} \;\text{ (Tangency)}, \qquad "
            r"\min_{w} \sum_{i=1}^n \left(\frac{w_i (\Sigma w)_i}{w^T \Sigma w} - \frac{1}{n}\right)^2 \;\text{ (ERC)}"
        )

        st.markdown("### 7. Model Limitations & Comparison")
        limitations = pd.DataFrame(
            [
                {
                    "Model": "Parametric (Var-Cov)",
                    "Key Assumptions": "Multivariate normality, linear portfolio payoff, stationary mean/cov.",
                    "Strengths": "Closed-form, instantaneous, exact Euler Component VaR/CVaR.",
                    "Limitations": "Underestimates fat tails, skewness, and regime shifts.",
                },
                {
                    "Model": "Historical Simulation",
                    "Key Assumptions": "Future return distribution mirrors observed empirical history.",
                    "Strengths": "Non-parametric; preserves historical skewness and actual shocks.",
                    "Limitations": "Backward-looking; small tail sample size; overlapping rolling windows.",
                },
                {
                    "Model": "Monte Carlo (Normal GBM)",
                    "Key Assumptions": "Constant drift, constant volatility, Gaussian i.i.d. shocks.",
                    "Strengths": "Full path modeling, drawdowns, buy-and-hold vs. daily rebalance.",
                    "Limitations": "Lighter tails than equity crashes; ignores volatility clustering.",
                },
                {
                    "Model": "Monte Carlo (Student-t)",
                    "Key Assumptions": "Symmetric elliptical fat tails, constant df and covariance.",
                    "Strengths": "Captures extreme tail co-movement and crash losses beyond normal bounds.",
                    "Limitations": "No volatility clustering or asymmetric downside skew.",
                },
            ]
        )
        st.table(limitations.set_index("Model"))


if __name__ == "__main__":
    main()
