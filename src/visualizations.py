"""Reusable dark-mode Plotly figure builders for portfolio risk visualization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.optimization import EfficientFrontierResult
from src.risk_metrics import HistoricalBacktestResult

# Consistent dark institutional palette
BG_COLOR = "#0B0F19"
PAPER_COLOR = "#111827"
GRID_COLOR = "#1F2937"
TEXT_COLOR = "#E5E7EB"
MUTED_TEXT = "#9CA3AF"
CYAN = "#22D3EE"
EMERALD = "#34D399"
AMBER = "#FBBF24"
ROSE = "#FB7185"
INDIGO = "#818CF8"

SERIES_COLORS = [CYAN, EMERALD, AMBER, INDIGO, ROSE, "#38BDF8", "#A78BFA", "#F472B6"]


def _apply_dark_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 420,
) -> go.Figure:
    """Apply consistent dark-mode styling across all Plotly charts."""
    fig.update_layout(
        title={"text": title, "font": {"size": 15, "color": TEXT_COLOR}, "x": 0.01},
        paper_bgcolor=PAPER_COLOR,
        plot_bgcolor=BG_COLOR,
        font={"color": TEXT_COLOR, "family": "Inter, system-ui, -apple-system, sans-serif"},
        xaxis={
            "title": xaxis_title,
            "gridcolor": GRID_COLOR,
            "zerolinecolor": GRID_COLOR,
            "tickfont": {"color": MUTED_TEXT},
        },
        yaxis={
            "title": yaxis_title,
            "gridcolor": GRID_COLOR,
            "zerolinecolor": GRID_COLOR,
            "tickfont": {"color": MUTED_TEXT},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "font": {"size": 12, "color": TEXT_COLOR},
            "bgcolor": "rgba(0,0,0,0)",
        },
        margin={"l": 62, "r": 24, "t": 68, "b": 52},
        height=height,
        hovermode="x unified",
    )
    return fig


def build_fan_chart(
    portfolio_paths: np.ndarray,
    initial_investment: float,
    sample_paths_count: int = 25,
    seed: int = 42,
    title: str = "Simulated Portfolio Value Trajectories",
) -> go.Figure:
    """Build percentile fan chart (5th, 25th, 50th, 75th, 95th) with sample paths."""
    days = np.arange(portfolio_paths.shape[1])
    p5, p25, p50, p75, p95 = np.percentile(portfolio_paths, [5, 25, 50, 75, 95], axis=0)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=days, y=p95, mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"
        )
    )
    fig.add_trace(
        go.Scatter(
            x=days,
            y=p5,
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(34, 211, 238, 0.14)",
            name="5th-95th Percentile",
            hovertemplate="Day %{x}<br>5th: $%{y:,.0f}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=days, y=p75, mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"
        )
    )
    fig.add_trace(
        go.Scatter(
            x=days,
            y=p25,
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(34, 211, 238, 0.28)",
            name="25th-75th Percentile",
            hovertemplate="Day %{x}<br>25th: $%{y:,.0f}<extra></extra>",
        )
    )

    rng = np.random.default_rng(seed)
    n_sample = min(sample_paths_count, portfolio_paths.shape[0])
    indices = rng.choice(portfolio_paths.shape[0], size=n_sample, replace=False)
    for idx in indices:
        fig.add_trace(
            go.Scatter(
                x=days,
                y=portfolio_paths[idx],
                mode="lines",
                line={"width": 0.8, "color": "rgba(148, 163, 184, 0.22)"},
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=days,
            y=p95,
            mode="lines",
            line={"width": 1.2, "color": EMERALD, "dash": "dot"},
            name="95th Percentile",
            hovertemplate="$%{y:,.0f}<extra>95th</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=days,
            y=p50,
            mode="lines",
            line={"width": 2.6, "color": CYAN},
            name="Median (50th)",
            hovertemplate="$%{y:,.0f}<extra>Median</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=days,
            y=p5,
            mode="lines",
            line={"width": 1.2, "color": ROSE, "dash": "dot"},
            name="5th Percentile",
            hovertemplate="$%{y:,.0f}<extra>5th</extra>",
        )
    )

    fig.add_hline(
        y=initial_investment,
        line_dash="dash",
        line_color=AMBER,
        line_width=1.2,
        annotation_text=f"Initial: ${initial_investment:,.0f}",
        annotation_font_color=AMBER,
        annotation_position="bottom right",
    )

    _apply_dark_layout(
        fig,
        title=title,
        xaxis_title="Trading Days",
        yaxis_title="Portfolio Value ($)",
        height=440,
    )
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    return fig


def build_terminal_distribution_chart(
    portfolio_terminal_returns: np.ndarray,
    initial_investment: float,
    var_95_pct: float,
    cvar_95_pct: float,
    var_99_pct: float,
    cvar_99_pct: float,
    view_mode: str = "dollars",
    title: str = "Terminal Distribution & Tail Thresholds",
) -> go.Figure:
    """Build histogram of terminal wealth or returns with VaR/CVaR vertical markers."""
    if view_mode == "dollars":
        values = initial_investment * (1.0 + portfolio_terminal_returns)
        x_title = "Terminal Portfolio Value ($)"
        var_95_x = initial_investment * (1.0 - var_95_pct)
        cvar_95_x = initial_investment * (1.0 - cvar_95_pct)
        var_99_x = initial_investment * (1.0 - var_99_pct)
        cvar_99_x = initial_investment * (1.0 - cvar_99_pct)
        ref_x = initial_investment
        fmt = "${:,.0f}"
    else:
        values = portfolio_terminal_returns * 100.0
        x_title = "Terminal Return (%)"
        var_95_x = -var_95_pct * 100.0
        cvar_95_x = -cvar_95_pct * 100.0
        var_99_x = -var_99_pct * 100.0
        cvar_99_x = -cvar_99_pct * 100.0
        ref_x = 0.0
        fmt = "{:+.1f}%"

    q_low, q_high = np.quantile(values, [0.002, 0.998])
    display_low = min(q_low, cvar_99_x)
    display_high = max(q_high, ref_x)
    clipped = values[(values >= display_low) & (values <= display_high)]

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=clipped,
            nbinsx=70,
            name="Simulated Paths",
            marker={"color": "rgba(34, 211, 238, 0.65)", "line": {"color": BG_COLOR, "width": 0.4}},
            hovertemplate="Range: %{x}<br>Paths: %{y}<extra></extra>",
        )
    )

    markers = [
        (var_95_x, AMBER, "dash", f"95% VaR ({fmt.format(var_95_x)})"),
        (cvar_95_x, "#F97316", "solid", f"95% CVaR ({fmt.format(cvar_95_x)})"),
        (var_99_x, ROSE, "dash", f"99% VaR ({fmt.format(var_99_x)})"),
        (cvar_99_x, "#EF4444", "solid", f"99% CVaR ({fmt.format(cvar_99_x)})"),
    ]
    y_positions = [0.98, 0.87, 0.76, 0.65]
    for (x_val, color, dash, label), y_pos in zip(markers, y_positions, strict=True):
        fig.add_vline(x=x_val, line_color=color, line_dash=dash, line_width=2.0)
        fig.add_annotation(
            x=x_val,
            y=y_pos,
            yref="paper",
            text=label,
            showarrow=False,
            xanchor="left",
            xshift=5,
            font={"size": 11, "color": color},
            bgcolor="rgba(17, 24, 39, 0.85)",
        )

    fig.add_vline(x=ref_x, line_color=EMERALD, line_dash="dot", line_width=1.4)

    _apply_dark_layout(fig, title=title, xaxis_title=x_title, yaxis_title="Frequency", height=420)
    fig.update_layout(hovermode="closest")
    if view_mode == "dollars":
        fig.update_xaxes(tickprefix="$", tickformat=",.0f")
    else:
        fig.update_xaxes(ticksuffix="%")
    return fig


def build_drawdown_distribution_chart(max_drawdowns: np.ndarray) -> go.Figure:
    """Build histogram of simulated maximum peak-to-trough drawdowns."""
    dd_pct = max_drawdowns * 100.0
    median_dd = float(np.median(dd_pct))
    p95_dd = float(np.quantile(dd_pct, 0.95))

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=dd_pct,
            nbinsx=55,
            name="Max Drawdown",
            marker={
                "color": "rgba(251, 113, 133, 0.65)",
                "line": {"color": BG_COLOR, "width": 0.4},
            },
            hovertemplate="Drawdown: %{x:.1f}%<br>Paths: %{y}<extra></extra>",
        )
    )
    fig.add_vline(x=median_dd, line_color=AMBER, line_dash="dash", line_width=2.0)
    fig.add_annotation(
        x=median_dd,
        y=0.95,
        yref="paper",
        text=f"Median: {median_dd:.1f}%",
        showarrow=False,
        xshift=6,
        xanchor="left",
        font={"size": 11, "color": AMBER},
        bgcolor="rgba(17, 24, 39, 0.85)",
    )
    fig.add_vline(x=p95_dd, line_color="#EF4444", line_dash="solid", line_width=2.0)
    fig.add_annotation(
        x=p95_dd,
        y=0.82,
        yref="paper",
        text=f"95th Pct: {p95_dd:.1f}%",
        showarrow=False,
        xshift=6,
        xanchor="left",
        font={"size": 11, "color": ROSE},
        bgcolor="rgba(17, 24, 39, 0.85)",
    )

    _apply_dark_layout(
        fig,
        title="Simulated Maximum Drawdowns",
        xaxis_title="Maximum Peak-to-Trough Drawdown (%)",
        yaxis_title="Frequency",
        height=420,
    )
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(ticksuffix="%")
    return fig


def build_var_comparison_chart(
    comparison_df: pd.DataFrame, confidence_level: float = 0.95, unit: str = "dollars"
) -> go.Figure:
    """Build grouped bar chart comparing VaR and CVaR across methodologies."""
    subset = comparison_df[np.isclose(comparison_df["ConfidenceValue"], confidence_level)].copy()
    if unit == "dollars":
        var_vals = subset["VaR ($)"]
        cvar_vals = subset["CVaR ($)"]
        y_title = "Loss ($)"
        hover_fmt = "$%{y:,.0f}"
    else:
        var_vals = subset["VaR (%)"] * 100.0
        cvar_vals = subset["CVaR (%)"] * 100.0
        y_title = "Loss (%)"
        hover_fmt = "%{y:.2f}%"

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=subset["Methodology"],
            y=var_vals,
            name=f"{confidence_level * 100:.0f}% VaR",
            marker_color=CYAN,
            hovertemplate="%{x}<br>VaR: " + hover_fmt + "<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=subset["Methodology"],
            y=cvar_vals,
            name=f"{confidence_level * 100:.0f}% CVaR (ES)",
            marker_color=ROSE,
            hovertemplate="%{x}<br>CVaR: " + hover_fmt + "<extra></extra>",
        )
    )

    _apply_dark_layout(
        fig,
        title=f"VaR vs. CVaR by Methodology ({confidence_level * 100:.0f}% Confidence)",
        xaxis_title="",
        yaxis_title=y_title,
        height=420,
    )
    fig.update_layout(barmode="group", hovermode="x unified")
    if unit == "dollars":
        fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    else:
        fig.update_yaxes(ticksuffix="%")
    return fig


def build_tail_overlay_chart(
    normal_returns: np.ndarray,
    student_t_returns: np.ndarray,
    degrees_of_freedom: float,
) -> go.Figure:
    """Overlay Normal GBM and Student-t terminal return densities to visualize fat tails."""
    norm_pct = normal_returns * 100.0
    t_pct = student_t_returns * 100.0

    low = float(min(np.quantile(norm_pct, 0.003), np.quantile(t_pct, 0.003)))
    high = float(max(np.quantile(norm_pct, 0.997), np.quantile(t_pct, 0.997)))
    norm_clip = norm_pct[(norm_pct >= low) & (norm_pct <= high)]
    t_clip = t_pct[(t_pct >= low) & (t_pct <= high)]

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=norm_clip,
            histnorm="probability density",
            nbinsx=70,
            name="Normal GBM",
            opacity=0.55,
            marker_color=CYAN,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=t_clip,
            histnorm="probability density",
            nbinsx=70,
            name=f"Student-t (df={degrees_of_freedom:.0f})",
            opacity=0.50,
            marker_color=ROSE,
        )
    )

    _apply_dark_layout(
        fig,
        title="Normal GBM vs. Multivariate Student-t Tail Comparison",
        xaxis_title="Terminal Return (%)",
        yaxis_title="Probability Density",
        height=420,
    )
    fig.update_layout(barmode="overlay", hovermode="closest")
    fig.update_xaxes(ticksuffix="%")
    return fig


def build_backtest_chart(backtest: HistoricalBacktestResult) -> go.Figure:
    """Plot realized daily returns vs. rolling 1-day VaR threshold highlighting breaches."""
    rets_pct = backtest.daily_returns * 100.0
    var_line_pct = -backtest.var_thresholds * 100.0
    breach_dates = backtest.dates[backtest.breaches]
    breach_rets = rets_pct[backtest.breaches]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=backtest.dates,
            y=rets_pct,
            mode="lines",
            name="Daily Return (%)",
            line={"color": "rgba(34, 211, 238, 0.72)", "width": 1.1},
            hovertemplate="%{x|%Y-%m-%d}<br>Return: %{y:+.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=backtest.dates,
            y=var_line_pct,
            mode="lines",
            name=f"-{backtest.confidence_level * 100:.0f}% Rolling VaR",
            line={"color": AMBER, "width": 1.8, "dash": "dash"},
            hovertemplate="%{x|%Y-%m-%d}<br>VaR Limit: %{y:.2f}%<extra></extra>",
        )
    )
    if len(breach_dates) > 0:
        fig.add_trace(
            go.Scatter(
                x=breach_dates,
                y=breach_rets,
                mode="markers",
                name=f"Breaches ({backtest.n_breaches})",
                marker={"color": ROSE, "size": 7, "symbol": "circle-open-dot"},
                hovertemplate="%{x|%Y-%m-%d}<br>Breach: %{y:+.2f}%<extra></extra>",
            )
        )

    _apply_dark_layout(
        fig,
        title=(
            f"Rolling 1-Day Parametric VaR Backtest "
            f"({backtest.confidence_level * 100:.0f}%, {backtest.window_days}d window)"
        ),
        xaxis_title="Date",
        yaxis_title="Daily Return (%)",
        height=400,
    )
    fig.update_yaxes(ticksuffix="%")
    return fig


def build_underwater_chart(drawdown_series: pd.Series) -> go.Figure:
    """Plot historical peak-to-trough portfolio underwater drawdown curve."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=drawdown_series.index,
            y=drawdown_series.to_numpy(dtype=float) * 100.0,
            mode="lines",
            name="Historical Drawdown",
            line={"color": ROSE, "width": 1.5},
            fill="tozeroy",
            fillcolor="rgba(251, 113, 133, 0.22)",
            hovertemplate="%{x|%Y-%m-%d}<br>Drawdown: %{y:.2f}%<extra></extra>",
        )
    )
    _apply_dark_layout(
        fig,
        title="Historical Portfolio Drawdown (Underwater Curve)",
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        height=360,
    )
    fig.update_yaxes(ticksuffix="%")
    return fig


def build_rolling_volatility_chart(rolling_vol_df: pd.DataFrame) -> go.Figure:
    """Plot rolling annualized portfolio volatility regimes."""
    fig = go.Figure()
    for idx, col in enumerate(rolling_vol_df.columns):
        fig.add_trace(
            go.Scatter(
                x=rolling_vol_df.index,
                y=rolling_vol_df[col] * 100.0,
                mode="lines",
                name=col,
                line={"color": SERIES_COLORS[idx % len(SERIES_COLORS)], "width": 1.9},
                hovertemplate=f"{col}: " + "%{y:.1f}%<extra></extra>",
            )
        )
    _apply_dark_layout(
        fig,
        title="Rolling Annualized Portfolio Volatility",
        xaxis_title="Date",
        yaxis_title="Annualized Volatility (%)",
        height=360,
    )
    fig.update_yaxes(ticksuffix="%")
    return fig


def build_stress_matrix_chart(
    stress_df: pd.DataFrame, confidence_level: float = 0.95
) -> go.Figure:
    """Compare Baseline and crisis scenario VaR, CVaR, and Median Max Drawdown."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=stress_df["Scenario"],
            y=stress_df["VaR (%)"] * 100.0,
            name=f"{confidence_level * 100:.0f}% VaR (%)",
            marker_color=CYAN,
            hovertemplate="%{x}<br>VaR: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=stress_df["Scenario"],
            y=stress_df["CVaR (%)"] * 100.0,
            name=f"{confidence_level * 100:.0f}% CVaR (%)",
            marker_color=ROSE,
            hovertemplate="%{x}<br>CVaR: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=stress_df["Scenario"],
            y=stress_df["Median Max DD"] * 100.0,
            name="Median Max DD (%)",
            marker_color=AMBER,
            hovertemplate="%{x}<br>Median Max DD: %{y:.2f}%<extra></extra>",
        )
    )
    _apply_dark_layout(
        fig,
        title=f"Multi-Scenario Stress Comparison ({confidence_level * 100:.0f}% Confidence)",
        xaxis_title="",
        yaxis_title="Loss / Drawdown (%)",
        height=430,
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(ticksuffix="%")
    return fig


def build_correlation_heatmap(
    corr_matrix: np.ndarray,
    tickers: list[str],
    title: str = "Historical Asset Correlation Matrix",
) -> go.Figure:
    """Build annotated interactive correlation heatmap."""
    z = np.asarray(corr_matrix, dtype=float)
    text_labels = [[f"{val:.2f}" for val in row] for row in z]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=tickers,
            y=tickers,
            zmin=-1.0,
            zmax=1.0,
            colorscale=[
                [0.0, "#F43F5E"],
                [0.5, "#1E293B"],
                [1.0, "#22D3EE"],
            ],
            text=text_labels,
            texttemplate="%{text}",
            textfont={"color": "#F9FAFB", "size": 12},
            colorbar={"title": "Corr", "tickfont": {"color": MUTED_TEXT}},
            hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>",
        )
    )

    _apply_dark_layout(fig, title=title, height=400)
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(autorange="reversed")
    return fig


def build_risk_contribution_chart(component_df: pd.DataFrame) -> go.Figure:
    """Build grouped comparison of Portfolio Weight (%) vs. Risk Contribution (%)."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=component_df["Ticker"],
            y=component_df["Weight"] * 100.0,
            name="Capital Weight (%)",
            marker_color=INDIGO,
            hovertemplate="%{x}<br>Weight: %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=component_df["Ticker"],
            y=component_df["Risk Contribution %"] * 100.0,
            name="Risk Contribution (%)",
            marker_color=AMBER,
            hovertemplate="%{x}<br>Risk Share: %{y:.1f}%<extra></extra>",
        )
    )

    _apply_dark_layout(
        fig,
        title="Capital Weight vs. Volatility Contribution",
        xaxis_title="Asset",
        yaxis_title="Share (%)",
        height=390,
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(ticksuffix="%")
    return fig


def build_historical_prices_chart(prices: pd.DataFrame) -> go.Figure:
    """Build normalized cumulative growth chart (base = 100) for historical prices."""
    normalized = (prices / prices.iloc[0]) * 100.0
    fig = go.Figure()
    for idx, ticker in enumerate(normalized.columns):
        fig.add_trace(
            go.Scatter(
                x=normalized.index,
                y=normalized[ticker],
                mode="lines",
                name=ticker,
                line={"width": 1.9, "color": SERIES_COLORS[idx % len(SERIES_COLORS)]},
                hovertemplate=f"{ticker}: " + "%{y:.1f}<extra></extra>",
            )
        )

    _apply_dark_layout(
        fig,
        title="Normalized Historical Asset Performance (Base = 100)",
        xaxis_title="Date",
        yaxis_title="Indexed Price (Base 100)",
        height=380,
    )
    return fig


def build_efficient_frontier_chart(result: EfficientFrontierResult) -> go.Figure:
    """Plot feasible portfolio cloud, efficient frontier curve, and optimal markers."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=result.cloud_volatilities * 100.0,
            y=result.cloud_returns * 100.0,
            mode="markers",
            name="Feasible Portfolios",
            marker={
                "size": 4.5,
                "color": result.cloud_sharpes,
                "colorscale": "Viridis",
                "opacity": 0.55,
                "colorbar": {"title": "Sharpe", "tickfont": {"color": MUTED_TEXT}},
            },
            hovertemplate="Vol: %{x:.2f}%<br>Return: %{y:.2f}%<extra>Feasible</extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=result.frontier_volatilities * 100.0,
            y=result.frontier_returns * 100.0,
            mode="lines",
            name="Efficient Frontier",
            line={"color": CYAN, "width": 2.6},
            hovertemplate="Vol: %{x:.2f}%<br>Return: %{y:.2f}%<extra>Frontier</extra>",
        )
    )

    highlights = [
        (result.current, AMBER, "diamond", 13),
        (result.min_variance, EMERALD, "circle", 12),
        (result.max_sharpe, ROSE, "star", 15),
        (result.risk_parity, INDIGO, "square", 12),
    ]
    for port, color, symbol, size in highlights:
        fig.add_trace(
            go.Scatter(
                x=[port.volatility * 100.0],
                y=[port.expected_return * 100.0],
                mode="markers",
                name=port.name,
                marker={
                    "color": color,
                    "symbol": symbol,
                    "size": size,
                    "line": {"color": "#F9FAFB", "width": 1.2},
                },
                hovertemplate=(
                    f"{port.name}<br>Vol: {port.volatility * 100:.2f}%<br>"
                    f"Return: {port.expected_return * 100:.2f}%<br>"
                    f"Sharpe: {port.sharpe_ratio:.2f}<extra></extra>"
                ),
            )
        )

    _apply_dark_layout(
        fig,
        title="Markowitz Efficient Frontier & Optimal Allocations",
        xaxis_title="Annualized Volatility (%)",
        yaxis_title="Expected Annualized Return (%)",
        height=460,
    )
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(ticksuffix="%")
    fig.update_yaxes(ticksuffix="%")
    return fig
