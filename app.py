"""Interactive Streamlit Dashboard for Monte Carlo Portfolio Risk & Stress-Testing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import (
    DEFAULT_TICKERS,
    DEFAULT_WEIGHTS,
    DataValidationError,
    load_price_data,
    normalize_tickers,
    normalize_weights,
)
from src.monte_carlo import (
    StressConfig,
    apply_stress_scenario,
    estimate_return_statistics,
    run_monte_carlo_simulation,
)
from src.risk_metrics import (
    build_var_comparison_table,
    compute_component_var,
    compute_empirical_var_cvar,
    compute_performance_summary,
)
from src.visualizations import (
    build_correlation_heatmap,
    build_drawdown_distribution_chart,
    build_fan_chart,
    build_historical_prices_chart,
    build_risk_contribution_chart,
    build_tail_overlay_chart,
    build_terminal_distribution_chart,
    build_var_comparison_chart,
)

st.set_page_config(
    page_title="Monte Carlo Portfolio Risk Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom dark institutional CSS (no external icon fonts or emojis)
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 3.6rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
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
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #9CA3AF;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.38rem;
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
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.45rem;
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


STRESS_PRESETS: dict[str, dict[str, float]] = {
    "Custom": {
        "vol_mult": 1.5,
        "corr_shift": 0.40,
        "drift_shock": -0.10,
        "gap_shock": -0.05,
    },
    "2008 Credit Crisis": {
        "vol_mult": 2.4,
        "corr_shift": 0.75,
        "drift_shock": -0.25,
        "gap_shock": -0.15,
    },
    "Volatility Spike (2x)": {
        "vol_mult": 2.0,
        "corr_shift": 0.30,
        "drift_shock": 0.0,
        "gap_shock": -0.05,
    },
    "Correlation Breakdown": {
        "vol_mult": 1.4,
        "corr_shift": 0.90,
        "drift_shock": -0.05,
        "gap_shock": 0.0,
    },
    "Prolonged Bear Market": {
        "vol_mult": 1.6,
        "corr_shift": 0.45,
        "drift_shock": -0.30,
        "gap_shock": -0.10,
    },
}


def main() -> None:
    st.markdown(
        """
        <div class="engine-header">
            <div class="engine-title">Monte Carlo Portfolio Risk &amp; Stress-Testing Engine</div>
            <div class="engine-subtitle">
                Correlated Geometric Brownian Motion, Multivariate Student-t Fat-Tail Simulation,
                and Multi-Methodology Value-at-Risk Analytics
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Portfolio Configuration")
        raw_tickers = st.text_input(
            "Tickers (comma-separated)",
            value=", ".join(DEFAULT_TICKERS),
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
            default_pct = DEFAULT_WEIGHTS.get(ticker, default_equal / 100.0) * 100.0
            val = st.number_input(
                f"{ticker} weight (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(round(default_pct, 2)),
                step=1.0,
                key=f"weight_{ticker}",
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
            st.caption(f"Raw sum: {raw_sum:.1f}% (normalized automatically to 100.0%)")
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
            help="Lower nu produces heavier crash tails. Variance is normalized to match GBM.",
        )
        if student_t_df <= 4:
            st.caption("Note: For nu <= 4, theoretical kurtosis is infinite (extreme tail risk).")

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
        st.header("Stress Testing")
        stress_enabled = st.toggle("Enable Stress Scenario", value=False)
        stress_preset = st.selectbox(
            "Scenario Preset",
            options=list(STRESS_PRESETS.keys()),
            index=1,
            disabled=not stress_enabled,
        )
        preset_vals = STRESS_PRESETS[stress_preset]
        vol_mult = st.slider(
            "Volatility Shock Multiplier",
            min_value=1.0,
            max_value=3.0,
            value=float(preset_vals["vol_mult"]) if stress_enabled else 1.0,
            step=0.1,
            disabled=not stress_enabled,
        )
        corr_shift = st.slider(
            "Correlation Spike Toward +1.0",
            min_value=0.0,
            max_value=1.0,
            value=float(preset_vals["corr_shift"]) if stress_enabled else 0.0,
            step=0.05,
            disabled=not stress_enabled,
        )
        drift_shock_pct = st.slider(
            "Annualized Drift Shock (%)",
            min_value=-40,
            max_value=20,
            value=int(preset_vals["drift_shock"] * 100) if stress_enabled else 0,
            step=5,
            disabled=not stress_enabled,
        )
        gap_shock_pct = st.slider(
            "Immediate Market Drawdown Shock (%)",
            min_value=-50,
            max_value=0,
            value=int(preset_vals["gap_shock"] * 100) if stress_enabled else 0,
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

    # Align weights if any invalid ticker was excluded during validation.
    if active_tickers != tickers:
        weight_map = dict(zip(tickers, weights_requested, strict=True))
        weights = normalize_weights([weight_map[t] for t in active_tickers])
    else:
        weights = weights_requested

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
    if stress_enabled:
        pills_html += (
            f'<span class="status-pill pill-stress">'
            f"STRESS ACTIVE: {stress_preset.upper()} "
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
        name=stress_preset if stress_enabled else "Baseline",
        volatility_multiplier=float(vol_mult),
        correlation_shift=float(corr_shift),
        annual_drift_shock=drift_shock_pct / 100.0,
        initial_drawdown_shock=gap_shock_pct / 100.0,
    )

    stats = estimate_return_statistics(prices)
    risk_free_rate = risk_free_rate_pct / 100.0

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
        )

    active_sim = normal_sim if primary_distribution == "normal" else student_t_sim
    perf = compute_performance_summary(stats, prices, active_sim, risk_free_rate=risk_free_rate)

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

    tab_sim, tab_compare, tab_corr, tab_math = st.tabs(
        [
            "Simulation & Tail Risk",
            "VaR Methodology Comparison",
            "Asset Correlations & Diversification",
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
                    f"{mc_var_95.var_pct * 100:.2f}% loss",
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
                    f"{mc_var_99.var_pct * 100:.2f}% loss",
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

        # Secondary performance strip
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Annualized Drift (Expected)", f"{perf.expected_annual_return * 100:.2f}%")
        s2.metric("Annualized Volatility", f"{perf.annualized_volatility * 100:.2f}%")
        s3.metric("Sharpe Ratio", f"{perf.sharpe_ratio:.2f}")
        s4.metric("Sortino Ratio", f"{perf.sortino_ratio:.2f}")
        s5.metric("Probability of Loss", f"{perf.probability_of_loss * 100:.1f}%")

        st.plotly_chart(
            build_fan_chart(
                portfolio_paths=active_sim.portfolio_paths,
                initial_investment=initial_investment,
                sample_paths_count=25,
                seed=int(seed),
                title=(
                    f"Simulated Portfolio Trajectories ({dist_label}, "
                    f"{n_paths:,} paths, {horizon_days} trading days)"
                ),
            ),
            use_container_width=True,
        )

        view_col, _ = st.columns([1, 3])
        with view_col:
            hist_mode = st.radio(
                "Terminal Histogram Axis",
                options=["dollars", "returns"],
                format_func=lambda v: "Portfolio Value ($)" if v == "dollars" else "Return (%)",
                horizontal=True,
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

    # ---- TAB 2: VaR Methodology Comparison ----
    with tab_compare:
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

        st.subheader("Unified VaR & Expected Shortfall Comparison")
        if stress_enabled:
            st.caption(
                "Stress parameters are applied to Parametric, Normal Monte Carlo, and "
                "Student-t Monte Carlo models. Historical Simulation remains anchored to "
                "unshocked empirical price history for baseline contrast."
            )

        display_df = comparison_df[
            ["Confidence", "Methodology", "VaR (%)", "CVaR (%)", "VaR ($)", "CVaR ($)", "Notes"]
        ].copy()
        display_df["VaR (%)"] = display_df["VaR (%)"].map(lambda v: f"{v * 100:.2f}%")
        display_df["CVaR (%)"] = display_df["CVaR (%)"].map(lambda v: f"{v * 100:.2f}%")
        display_df["VaR ($)"] = display_df["VaR ($)"].map(_format_currency)
        display_df["CVaR ($)"] = display_df["CVaR ($)"].map(_format_currency)
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        c_left, c_right = st.columns([1, 2])
        with c_left:
            bar_unit = st.radio(
                "Comparison Unit",
                options=["dollars", "percent"],
                format_func=lambda v: "Dollar Loss ($)" if v == "dollars" else "Percent Loss (%)",
                horizontal=True,
            )
        st.plotly_chart(
            build_var_comparison_chart(
                comparison_df=comparison_df,
                confidence_level=confidence_level,
                unit=bar_unit,
            ),
            use_container_width=True,
        )

        st.plotly_chart(
            build_tail_overlay_chart(
                normal_returns=normal_sim.portfolio_terminal_returns,
                student_t_returns=student_t_sim.portfolio_terminal_returns,
                degrees_of_freedom=float(student_t_df),
            ),
            use_container_width=True,
        )

        # Quantify Student-t vs Normal tail uplift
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

    # ---- TAB 3: Asset Correlations & Diversification ----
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

        st.subheader(f"Individual Asset Risk Contribution (Component VaR, {confidence_pct}%)")
        d1, d2, d3 = st.columns(3)
        d1.metric("Diversification Ratio", f"{perf.diversification_ratio:.2f}x")
        d2.metric(
            "Sum of Component VaR",
            f"${component_df['Component VaR ($)'].sum():,.0f}",
        )
        d3.metric(
            "Sum of Standalone VaR",
            f"${float((component_df['Weight'] * component_df['Standalone VaR %']).sum() * initial_investment):,.0f}",
        )

        r_left, r_right = st.columns([1.1, 1.0])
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
                    "Standalone VaR %",
                    "Component VaR ($)",
                ]
            ].copy()
            comp_display["Weight"] = comp_display["Weight"].map(lambda v: f"{v * 100:.1f}%")
            comp_display["Annual Volatility"] = comp_display["Annual Volatility"].map(
                lambda v: f"{v * 100:.1f}%"
            )
            comp_display["Risk Contribution %"] = comp_display["Risk Contribution %"].map(
                lambda v: f"{v * 100:.1f}%"
            )
            comp_display["Standalone VaR %"] = comp_display["Standalone VaR %"].map(
                lambda v: f"{v * 100:.2f}%"
            )
            comp_display["Component VaR ($)"] = comp_display["Component VaR ($)"].map(
                _format_currency
            )
            st.dataframe(comp_display, use_container_width=True, hide_index=True)

        st.plotly_chart(
            build_historical_prices_chart(prices),
            use_container_width=True,
        )

    # ---- TAB 4: Methodology & Math ----
    with tab_math:
        st.subheader("Quantitative Model Specification")

        st.markdown("### 1. Daily Log Returns and Parameter Estimation")
        st.markdown(
            "Given aligned adjusted close prices $P_{i,t}$ for asset $i$ on trading day $t$, "
            "daily logarithmic returns are defined as:"
        )
        st.latex(r"r_{i,t} = \ln\!\left(\frac{P_{i,t}}{P_{i,t-1}}\right)")
        st.markdown(
            "Using $\\Delta t = 1/252$ (252 trading days per year), the sample covariance matrix "
            "$\\Sigma_d$ is annualized via $\\Sigma = 252 \\Sigma_d$. Under Geometric Brownian Motion, "
            "the daily log-return expectation equals $(\\mu_i - \\frac{1}{2}\\sigma_i^2)\\Delta t$, "
            "yielding the annualized drift estimate:"
        )
        st.latex(
            r"\hat{\mu}_i = 252 \left(\bar{r}_{i,d} + \frac{1}{2} s_{i,d}^2\right), \qquad "
            r"\hat{\sigma}_i = \sqrt{252\, s_{i,d}^2}"
        )

        st.markdown("### 2. Correlated Geometric Brownian Motion (GBM) & Cholesky Decomposition")
        st.markdown(
            "Asset prices evolve continuously according to the coupled stochastic differential equation:"
        )
        st.latex(r"dS_{i,t} = \mu_i S_{i,t}\, dt + \sigma_i S_{i,t}\, dW_{i,t}")
        st.markdown(
            "To preserve cross-asset correlations, the daily covariance matrix is decomposed via "
            "Cholesky factorization $L L^T = \\Sigma_d$ (with eigenvalue-clipped fallback for "
            "singular matrices such as zero-volatility assets or unit correlation stress):"
        )
        st.latex(
            r"S_{i,t+\Delta t} = S_{i,t} \exp\!\left[\left(\mu_i - \frac{1}{2}\sigma_i^2\right)\Delta t "
            r"+ (L \mathbf{z}_t)_i\right], \qquad \mathbf{z}_t \sim \mathcal{N}(\mathbf{0}, I_d)"
        )
        st.markdown(
            "Portfolio value along each buy-and-hold path is aggregated across asset weights $w_i$ "
            "summing to 1:"
        )
        st.latex(
            r"V_t = V_0 \sum_{i=1}^{d} w_i \frac{S_{i,t}}{S_{i,0}}"
        )

        st.markdown("### 3. Multivariate Student-t Fat-Tail Simulation")
        st.markdown(
            "Financial returns exhibit leptokurtosis (fat tails) and tail co-movement during market "
            "drawdowns. The Multivariate Student-t mode scales independent standard normal vectors by "
            "an inverse chi-square factor with degrees of freedom $\\nu > 2$:"
        )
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

        st.markdown("### 4. Value-at-Risk (VaR), Expected Shortfall (CVaR), and Component VaR")
        st.markdown(
            "Defining horizon loss as $L = -(V_T / V_0 - 1)$, VaR and CVaR at confidence level $\\alpha$ are:"
        )
        st.latex(
            r"\text{VaR}_\alpha = \inf\{l \in \mathbb{R} : P(L \le l) \ge \alpha\}, \qquad "
            r"\text{CVaR}_\alpha = \mathbb{E}[L \mid L \ge \text{VaR}_\alpha]"
        )
        st.markdown(
            "For Parametric (Variance-Covariance) VaR under $R_p \\sim \\mathcal{N}(\\mu_p, \\sigma_p^2)$:"
        )
        st.latex(
            r"\text{VaR}_\alpha^{\text{param}} = -\mu_p + z_\alpha \sigma_p, \qquad "
            r"\text{CVaR}_\alpha^{\text{param}} = -\mu_p + \sigma_p \frac{\phi(z_\alpha)}{1 - \alpha}"
        )
        st.markdown(
            "Euler decomposition assigns exact additive risk contributions summing to Parametric VaR:"
        )
        st.latex(
            r"\text{ComponentVaR}_i = w_i \left(-\mu_i T + z_\alpha \frac{(\Sigma w)_i}{\sigma_p}\sqrt{T}\right)"
        )

        st.markdown("### 5. Stress-Testing Transformations")
        st.latex(
            r"R_{\text{stress}} = (1 - \alpha_c) R + \alpha_c \mathbf{1}\mathbf{1}^T, \qquad "
            r"\Sigma_{\text{stress}} = (k\,\text{diag}(\sigma))\, R_{\text{stress}}\, (k\,\text{diag}(\sigma))"
        )
        st.markdown(
            "where $k \\ge 1$ is the volatility shock multiplier and $\\alpha_c \\in [0, 1]$ shifts "
            "all pairwise correlations toward $+1.0$, modeling diversification breakdown during crises."
        )

        st.markdown("### 6. Model Limitations & Comparison")
        limitations = pd.DataFrame(
            [
                {
                    "Model": "Parametric (Var-Cov)",
                    "Key Assumptions": "Multivariate normality, linear portfolio payoff, stationary mean/cov.",
                    "Strengths": "Closed-form, instantaneous, exact Euler Component VaR.",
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
                    "Strengths": "Full path trajectory modeling, max drawdown distribution, exact buy-and-hold.",
                    "Limitations": "Lighter tails than equity crashes; ignores volatility clustering (GARCH).",
                },
                {
                    "Model": "Monte Carlo (Student-t)",
                    "Key Assumptions": "Symmetric elliptical fat tails, constant df and covariance.",
                    "Strengths": "Captures extreme tail co-movement and crash losses beyond normal bounds.",
                    "Limitations": "No volatility clustering or asymmetric downside skew (leverage effect).",
                },
            ]
        )
        st.table(limitations.set_index("Model"))


if __name__ == "__main__":
    main()
