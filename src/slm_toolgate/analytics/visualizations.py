"""Shared dark Plotly visualizations for ToolGuard.

All figures read frozen summary/evidence tables. No figure fabricates data or
recomputes model metrics. A single visual grammar is reused across pages.
"""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..utils.formatting import num, pct

PALETTE = {
    "bg": "#0A0F14",
    "surface": "#0E151D",
    "panel": "#121C26",
    "raised": "#17232E",
    "border": "rgba(160,190,205,0.14)",
    "grid": "rgba(160,190,205,0.10)",
    "text": "#EAF2F5",
    "secondary": "#99ABB6",
    "muted": "#6F8290",
    "teal": "#67E3D0",
    "blue": "#80A7FF",
    "green": "#65D6A5",
    "amber": "#F0BC72",
    "rose": "#F07D85",
}

FONT_FAMILY = 'Inter, "Segoe UI", system-ui, -apple-system, sans-serif'


def _base_layout(fig: go.Figure, *, height: int = 380, legend: bool = True) -> go.Figure:
    has_title = bool(fig.layout.title and fig.layout.title.text)
    has_x_title = bool(fig.layout.xaxis and fig.layout.xaxis.title and fig.layout.xaxis.title.text)
    top_margin = 60 if has_title else 30
    if legend and has_x_title:
        bottom_margin, legend_y = 96, -0.30
    elif legend:
        bottom_margin, legend_y = 66, -0.20
    else:
        bottom_margin = 54 if has_x_title else 30
        legend_y = -0.20
    fig.update_layout(
        height=height,
        margin=dict(l=18, r=18, t=top_margin, b=bottom_margin),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PALETTE["surface"],
        font=dict(family=FONT_FAMILY, color=PALETTE["secondary"], size=12),
        title_font=dict(color=PALETTE["text"], size=14, family=FONT_FAMILY),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=legend_y,
            xanchor="left",
            x=0,
            font=dict(color=PALETTE["secondary"], size=11),
            bgcolor="rgba(0,0,0,0)",
        )
        if legend
        else dict(visible=False),
        hoverlabel=dict(
            bgcolor=PALETTE["raised"],
            bordercolor=PALETTE["border"],
            font=dict(color=PALETTE["text"], family=FONT_FAMILY, size=12),
        ),
        hovermode="closest",
    )
    fig.update_xaxes(
        color=PALETTE["muted"],
        gridcolor=PALETTE["grid"],
        zeroline=False,
        linecolor=PALETTE["border"],
        tickfont=dict(color=PALETTE["muted"]),
        title_font=dict(color=PALETTE["secondary"]),
    )
    fig.update_yaxes(
        color=PALETTE["muted"],
        gridcolor=PALETTE["grid"],
        zeroline=False,
        linecolor=PALETTE["border"],
        tickfont=dict(color=PALETTE["muted"]),
        title_font=dict(color=PALETTE["secondary"]),
    )
    return fig


def risk_coverage_figure(frame: pd.DataFrame, *, height: int = 330) -> go.Figure:
    """Frozen group-CRC risk-coverage trade-off with all-execute reference."""
    fig = go.Figure()
    group = frame.loc[frame["policy_type"].eq("frozen_group_crc")].sort_values("alpha")
    baseline = frame.loc[frame["policy_type"].ne("frozen_group_crc")]
    fig.add_trace(
        go.Scatter(
            x=group["coverage_pct"],
            y=group["joint_risk_pct"],
            mode="lines+markers+text",
            name="Frozen group CRC",
            line=dict(color=PALETTE["teal"], width=2.5),
            marker=dict(size=9, color=PALETTE["teal"], line=dict(color=PALETTE["bg"], width=1.5)),
            text=[f"α={float(a):g}" for a in group["alpha"]],
            textposition="top center",
            textfont=dict(color=PALETTE["secondary"], size=10),
            customdata=group[["policy_id", "joint_risk_pct", "group_loss_pct", "executed_failures"]].to_numpy(),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>Coverage: %{x:.1f}%<br>"
                "Joint risk: %{y:.2f}%<br>Group loss: %{customdata[2]:.2f}%<br>"
                "Executed failures: %{customdata[3]}<extra></extra>"
            ),
        )
    )
    if not baseline.empty:
        row = baseline.iloc[0]
        fig.add_trace(
            go.Scatter(
                x=[row["coverage_pct"]],
                y=[row["joint_risk_pct"]],
                mode="markers+text",
                name="All-execute baseline",
                marker=dict(size=13, color=PALETTE["rose"], symbol="diamond", line=dict(color=PALETTE["bg"], width=1.5)),
                text=["All-execute"],
                textposition="middle left",
                textfont=dict(color=PALETTE["secondary"], size=10),
                hovertemplate=(
                    "All-execute baseline<br>Coverage: %{x:.1f}%<br>Joint risk: %{y:.2f}%<extra></extra>"
                ),
            )
        )
    fig.add_hline(
        y=5.0,
        line_dash="dot",
        line_color=PALETTE["amber"],
        line_width=1,
        annotation_text="α = 5%",
        annotation_font_color=PALETTE["amber"],
        annotation_position="top left",
    )
    fig.update_xaxes(title="Execution coverage (%)", range=[0, 105])
    fig.update_yaxes(title="Empirical joint risk (%)", rangemode="tozero")
    fig.update_layout(title="Frozen risk–coverage trade-off")
    return _base_layout(fig, height=height)


def decision_distribution_figure(
    primary: Dict[str, Any], baseline: Dict[str, Any], *, height: int = 310
) -> go.Figure:
    """Stacked execution outcomes: successes, executed failures, abstentions."""
    n = int(primary["n_test_observations"])
    executed = int(primary["executed_calls"])
    abstained = int(primary["abstained_calls"])
    exec_fail = int(primary["executed_failures"])
    exec_success = executed - exec_fail
    base_fail = int(baseline["executed_failures"])
    base_success = n - base_fail

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=["All-execute", "Frozen CRC"],
            x=[base_success, exec_success],
            name="Executed · success",
            orientation="h",
            marker=dict(color=PALETTE["teal"]),
            hovertemplate="%{y}<br>Executed successes: %{x}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=["All-execute", "Frozen CRC"],
            x=[base_fail, exec_fail],
            name="Executed · failure",
            orientation="h",
            marker=dict(color=PALETTE["rose"]),
            hovertemplate="%{y}<br>Executed failures: %{x}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=["All-execute", "Frozen CRC"],
            x=[0, abstained],
            name="Abstained",
            orientation="h",
            marker=dict(color="#3B4B58"),
            hovertemplate="%{y}<br>Abstained: %{x}<extra></extra>",
        )
    )
    fig.update_layout(barmode="stack", title="Locked-test execution outcomes")
    fig.update_xaxes(title="Locked-test records (n = 608)", range=[0, n])
    fig.update_yaxes(title=None)
    return _base_layout(fig, height=height)


def split_distribution_figure(split_df: pd.DataFrame, *, height: int = 320) -> go.Figure:
    """Stacked bars of frozen non-failures and failures by split."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=split_df["split"],
            y=split_df["non_failures_y_loss_0"],
            name="Non-failures (y_loss = 0)",
            marker_color=PALETTE["teal"],
            hovertemplate="%{x}<br>Non-failures: %{y}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=split_df["split"],
            y=split_df["failures_y_loss_1"],
            name="Failures (y_loss = 1)",
            marker_color=PALETTE["rose"],
            hovertemplate="%{x}<br>Failures: %{y}<extra></extra>",
        )
    )
    fig.update_layout(barmode="stack", title="Frozen group-disjoint split composition")
    fig.update_yaxes(title="Rows")
    fig.update_xaxes(title=None)
    return _base_layout(fig, height=height)


def category_failure_figure(frame: pd.DataFrame, *, height: int = 350) -> go.Figure:
    """Horizontal bar chart of cohort failure rate by category."""
    colors = [
        PALETTE["rose"] if value >= 30 else PALETTE["amber"] if value >= 15 else PALETTE["teal"]
        for value in frame["failure_pct"]
    ]
    fig = go.Figure(
        go.Bar(
            x=frame["failure_pct"],
            y=frame["category_short"],
            orientation="h",
            marker_color=colors,
            text=[f"{value:.1f}%" for value in frame["failure_pct"]],
            textposition="outside",
            textfont=dict(color=PALETTE["secondary"], size=10),
            customdata=frame[["rows", "failures"]].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>Failure rate: %{x:.1f}%<br>"
                "Rows: %{customdata[0]}<br>Failures: %{customdata[1]}<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(title="Cohort failure rate (%)", range=[0, max(45.0, float(frame["failure_pct"].max()) + 8 if not frame.empty else 45.0)])
    fig.update_yaxes(title=None, automargin=True)
    fig.update_layout(title="Historical failure rate by category")
    return _base_layout(fig, height=height, legend=False)


def category_execution_figure(diag_df: pd.DataFrame, *, height: int = 350) -> go.Figure:
    """Horizontal bar chart of descriptive locked-test execution coverage."""
    fig = go.Figure(
        go.Bar(
            x=diag_df["coverage_pct"],
            y=diag_df["category"],
            orientation="h",
            marker_color=PALETTE["blue"],
            text=[f"{value:.1f}%" for value in diag_df["coverage_pct"]],
            textposition="outside",
            textfont=dict(color=PALETTE["secondary"], size=10),
            customdata=diag_df[["executed_calls", "abstained_calls", "executed_failures"]].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>Coverage: %{x:.1f}%<br>Executed: %{customdata[0]}<br>"
                "Abstained: %{customdata[1]}<br>Executed failures: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(title="Execution coverage (%)", range=[0, 105])
    fig.update_yaxes(title=None, automargin=True)
    fig.update_layout(title="Locked-test coverage by category (descriptive)")
    return _base_layout(fig, height=height, legend=False)


def model_comparison_figure(frame: pd.DataFrame, *, height: int = 370) -> go.Figure:
    """Grouped-CV AP vs ROC-AUC scatter for all candidate model/config pairs."""
    fig = go.Figure()
    configs = list(dict.fromkeys(frame["config"].astype(str)))
    config_colors = {
        configs[index]: color
        for index, color in enumerate(
            [PALETTE["teal"], PALETTE["blue"], PALETTE["amber"], PALETTE["rose"]]
        )
        if index < len(configs)
    }
    for config in configs:
        subset = frame.loc[frame["config"].astype(str).eq(config)]
        fig.add_trace(
            go.Scatter(
                x=subset["mean_roc_auc"],
                y=subset["mean_average_precision"],
                mode="markers+text",
                name=f"Config {config}",
                text=subset["algorithm"],
                textposition="top center",
                textfont=dict(color=PALETTE["secondary"], size=9),
                marker=dict(
                    size=[15 if flag else 10 for flag in subset["selected"]],
                    color=config_colors[config],
                    symbol=["diamond" if flag else "circle" for flag in subset["selected"]],
                    line=dict(color=PALETTE["bg"], width=1.5),
                ),
                error_x=dict(array=subset["std_roc_auc"], color=config_colors[config], thickness=1, width=3),
                error_y=dict(
                    array=subset["std_average_precision"], color=config_colors[config], thickness=1, width=3
                ),
                customdata=subset[["label", "selected", "mean_log_loss", "mean_brier_score"]].to_numpy(),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>Mean AP: %{y:.4f}<br>Mean ROC-AUC: %{x:.4f}<br>"
                    "Selected frozen: %{customdata[1]}<extra></extra>"
                ),
            )
        )
    fig.update_xaxes(title="Mean grouped-CV ROC-AUC")
    fig.update_yaxes(title="Mean grouped-CV Average Precision")
    fig.update_layout(title="Training grouped-CV model comparison (error bars = fold std)")
    return _base_layout(fig, height=height)


def calibration_comparison_figure(frame: pd.DataFrame, *, height: int = 340) -> go.Figure:
    """Two-panel CV vs locked-test Brier/ECE comparison by calibration method."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Brier score", "Expected calibration error (ECE)"),
        horizontal_spacing=0.12,
    )
    methods = frame["method"].astype(str).tolist()
    colors = [
        PALETTE["secondary"] if method == "raw" else PALETTE["teal"] if method == "platt" else PALETTE["amber"]
        for method in methods
    ]
    for metric, col, name in [
        ("cv_pooled_brier_score", 1, "CV pooled"),
        ("locked_test_brier_score", 1, "Locked test (descriptive)"),
        ("cv_pooled_ece", 2, "CV pooled"),
        ("locked_test_ece", 2, "Locked test (descriptive)"),
    ]:
        fig.add_trace(
            go.Bar(
                x=frame["method_display"],
                y=frame[metric],
                name=name,
                legendgroup=name,
                showlegend=col == 1,
                marker_color=colors,
                opacity=1.0 if "cv" in metric else 0.42,
                hovertemplate=f"%{{x}}<br>{name}: %{{y:.4f}}<extra></extra>",
            ),
            row=1,
            col=col,
        )
    fig.update_layout(barmode="group", title="Calibration comparison · CV selection vs descriptive locked test")
    fig.update_yaxes(range=[0, max(0.20, float(frame[["cv_pooled_brier_score", "cv_pooled_ece", "locked_test_brier_score", "locked_test_ece"]].max().max()) * 1.25)])
    for annotation in fig.layout.annotations:
        annotation.font = dict(color=PALETTE["secondary"], size=11)
    return _base_layout(fig, height=height)


def feature_decile_figure(frame: pd.DataFrame, feature: str, *, height: int = 290) -> go.Figure:
    """Failure rate across approximate feature deciles."""
    fig = go.Figure(
        go.Bar(
            x=frame["decile"],
            y=frame["failure_pct"],
            marker_color=PALETTE["blue"],
            text=[f"{value:.1f}%" for value in frame["failure_pct"]],
            textposition="outside",
            textfont=dict(color=PALETTE["secondary"], size=10),
            customdata=frame[["rows", "feature_mean"]].to_numpy(),
            hovertemplate=(
                "<b>%{x}</b><br>Failure rate: %{y:.1f}%<br>Rows: %{customdata[0]}<br>"
                f"Mean {feature}: %{{customdata[1]:.4g}}<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(title="Approximate feature decile (low → high)")
    fig.update_yaxes(title="Failure rate (%)", rangemode="tozero")
    fig.update_layout(title=f"Failure rate across {feature} deciles")
    return _base_layout(fig, height=height, legend=False)


def feature_histogram_figure(cohort: pd.DataFrame, feature: str, *, height: int = 290) -> go.Figure:
    """Overlaid frozen-cohort histograms for y_loss = 0 and y_loss = 1."""
    valid = cohort[[feature, "y_loss"]].dropna()
    fig = go.Figure()
    for label, name, color in [
        (0, "Non-failure (y_loss = 0)", PALETTE["teal"]),
        (1, "Failure (y_loss = 1)", PALETTE["rose"]),
    ]:
        values = valid.loc[valid["y_loss"].eq(label), feature]
        fig.add_trace(
            go.Histogram(
                x=values,
                name=name,
                marker_color=color,
                opacity=0.65,
                histnorm="probability",
                nbinsx=min(32, max(8, int(values.nunique()))),
                hovertemplate="%{x}<br>Share in class: %{y:.3f}<extra>" + name + "</extra>",
            )
        )
    fig.update_layout(barmode="overlay", title=f"{feature} distribution by recorded label")
    fig.update_xaxes(title=feature)
    fig.update_yaxes(title="Share within class")
    return _base_layout(fig, height=height)
