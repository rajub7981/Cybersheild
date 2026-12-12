"""Plotly figure builders. All figures share one dark, transparent style."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .config import ANOMALOUS, NORMAL, SEVERITY_COLORS, SEVERITY_LEVELS, VERDICT_COLORS

TEXT, MUTED, GRID = "#e6edf7", "#8da2c0", "rgba(141,162,192,0.15)"


def style(fig: go.Figure, height: int = 320, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, size=12), showlegend=legend,
        legend=dict(orientation="h", y=-0.2, font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="#16213a", font_color=TEXT),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def risk_gauge(value: float, title: str = "Threat level") -> go.Figure:
    color = SEVERITY_COLORS[SEVERITY_LEVELS[int(np.digitize(value, [30, 60, 80]))]]
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=round(value, 1),
        title=dict(text=title, font=dict(size=14, color=MUTED)),
        number=dict(font=dict(color=color, size=44)),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor=MUTED),
            bar=dict(color=color, thickness=0.28), bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=[dict(range=[0, 30], color="rgba(52,211,153,.18)"),
                   dict(range=[30, 60], color="rgba(251,191,36,.18)"),
                   dict(range=[60, 80], color="rgba(251,146,60,.20)"),
                   dict(range=[80, 100], color="rgba(244,63,94,.22)")],
        )))
    return style(fig, 250, legend=False)


def threat_donut(scored: pd.DataFrame) -> go.Figure:
    counts = scored["Verdict"].value_counts()
    fig = go.Figure(go.Pie(
        labels=counts.index, values=counts.values, hole=0.62, sort=False,
        marker=dict(colors=[VERDICT_COLORS.get(k, "#94a3b8") for k in counts.index],
                    line=dict(color="#0b1220", width=2)),
        textinfo="percent", hovertemplate="%{label}: %{value:,} flows<extra></extra>"))
    return style(fig, 300)


def severity_bar(scored: pd.DataFrame) -> go.Figure:
    counts = scored["Severity"].value_counts().reindex(SEVERITY_LEVELS, fill_value=0)
    fig = go.Figure(go.Bar(
        x=counts.index, y=counts.values, marker_color=[SEVERITY_COLORS[k] for k in counts.index],
        hovertemplate="%{x}: %{y:,} flows<extra></extra>"))
    fig.update_yaxes(type="log" if counts.max() > 50 * max(counts[counts > 0].min(), 1) else "linear")
    return style(fig, 300, legend=False)


def risk_histogram(scored: pd.DataFrame) -> go.Figure:
    fig = px.histogram(scored, x="Risk Score", color="Verdict", nbins=40, range_x=[0, 100],
                       color_discrete_map=VERDICT_COLORS, barmode="stack")
    fig.update_yaxes(title="Flows")
    return style(fig, 300)


def anomaly_scatter(scored: pd.DataFrame, max_points: int = 3000) -> go.Figure:
    data = scored.sample(min(len(scored), max_points), random_state=1)
    fig = px.scatter(data, x="Threat Probability", y="Anomaly Score", color="Verdict",
                     color_discrete_map=VERDICT_COLORS, opacity=0.65,
                     hover_data=[c for c in ("Source IP", "Destination Port", "Risk Score") if c in data])
    fig.update_traces(marker=dict(size=6))
    fig.update_xaxes(title="Classifier threat probability (Random Forest)")
    fig.update_yaxes(title="Anomaly score (Isolation Forest)")
    return style(fig, 340)


def top_sources_bar(scored: pd.DataFrame, n: int = 8) -> go.Figure | None:
    sus = scored[scored["Verdict"] != NORMAL]
    if "Source IP" not in sus.columns or sus.empty:
        return None
    top = sus.groupby(["Source IP", "Verdict"]).size().reset_index(name="Flows")
    order = top.groupby("Source IP")["Flows"].sum().nlargest(n).index
    top = top[top["Source IP"].isin(order)]
    fig = px.bar(top, y="Source IP", x="Flows", color="Verdict", orientation="h",
                 color_discrete_map=VERDICT_COLORS, category_orders={"Source IP": list(order)})
    fig.update_yaxes(autorange="reversed", title="")
    return style(fig, 300)


def activity_timeline(scored: pd.DataFrame, buckets: int = 40) -> go.Figure | None:
    """Flows over time (normal vs suspicious) for datasets that have timestamps."""
    if "Timestamp" not in scored.columns:
        return None
    ts = pd.to_datetime(scored["Timestamp"], errors="coerce")
    ok = ts.notna()
    if ok.sum() < 10 or ts[ok].nunique() < 2:
        return None
    t = ts[ok].astype("int64")
    bins = pd.cut(t, bins=buckets, labels=False)
    df = pd.DataFrame({"bin": bins, "sus": (scored.loc[ok, "Verdict"] != NORMAL).to_numpy()})
    agg = df.groupby("bin").agg(total=("sus", "size"), sus=("sus", "sum"))
    edges = np.linspace(t.min(), t.max(), buckets + 1)
    x = pd.to_datetime(edges[agg.index.astype(int)])
    fig = go.Figure()
    fig.add_bar(x=x, y=agg["total"] - agg["sus"], name="Normal", marker_color=VERDICT_COLORS[NORMAL])
    fig.add_bar(x=x, y=agg["sus"], name="Suspicious", marker_color="#f87171")
    fig.update_layout(barmode="stack")
    return style(fig, 300)


# ---- live monitor ------------------------------------------------------- #
def live_volume(hist: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=hist["Time"], y=hist["Flows"] - hist["Suspicious"], name="Normal",
                marker_color=VERDICT_COLORS[NORMAL])
    fig.add_bar(x=hist["Time"], y=hist["Suspicious"], name="Suspicious", marker_color="#f87171")
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Flows per batch")
    return style(fig, 260)


def live_risk(hist: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=hist["Time"], y=hist["Max Risk"], name="Max risk", mode="lines",
                    line=dict(color="#f43f5e", width=2))
    fig.add_scatter(x=hist["Time"], y=hist["Avg Risk"], name="Avg risk", mode="lines",
                    line=dict(color="#22d3ee", width=2), fill="tozeroy",
                    fillcolor="rgba(34,211,238,.10)")
    fig.add_hline(y=60, line=dict(color="#fb923c", dash="dot"), annotation_text="High",
                  annotation_font_color="#fb923c")
    fig.update_yaxes(range=[0, 105], title="Risk score")
    return style(fig, 260)


# ---- model performance -------------------------------------------------- #
def confusion_fig(metrics: dict) -> go.Figure:
    labels = metrics["confusion"]["labels"]
    m = np.array(metrics["confusion"]["matrix"], dtype=float)
    norm = m / np.maximum(m.sum(axis=1, keepdims=True), 1)  # colour = recall per true class
    fig = go.Figure(go.Heatmap(
        z=norm, x=labels, y=labels, text=m.astype(int), texttemplate="%{text}",
        colorscale=[[0, "#111a2e"], [1, "#22d3ee"]], showscale=False, zmin=0, zmax=1,
        hovertemplate="True %{y}<br>Predicted %{x}<br>%{text} flows<extra></extra>"))
    fig.update_xaxes(title="Predicted", side="bottom")
    fig.update_yaxes(title="Actual", autorange="reversed")
    return style(fig, 380, legend=False)


def feature_importance_fig(rows: list[dict], top: int = 12) -> go.Figure:
    df = pd.DataFrame(rows).nlargest(top, "importance").sort_values("importance")
    fig = go.Figure(go.Bar(x=df["importance"], y=df["feature"], orientation="h",
                           marker_color="#22d3ee"))
    fig.update_xaxes(title="Random Forest importance")
    return style(fig, 380, legend=False)


def per_class_fig(metrics: dict) -> go.Figure:
    pc = pd.DataFrame(metrics["per_class"]).T
    fig = go.Figure()
    for col, color in (("precision", "#22d3ee"), ("recall", "#fbbf24"), ("f1", "#c084fc")):
        fig.add_bar(x=pc.index, y=pc[col], name=col.upper() if col == "f1" else col.capitalize(),
                    marker_color=color)
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.05])
    return style(fig, 340)


def binary_compare_fig(binary: dict) -> go.Figure:
    names = {"random_forest": "Random Forest", "isolation_forest": "Isolation Forest",
             "hybrid": "Hybrid (either flags)"}
    fig = go.Figure()
    for metric, color in (("precision", "#22d3ee"), ("recall", "#fbbf24"), ("f1", "#c084fc")):
        fig.add_bar(x=[names[k] for k in binary], y=[binary[k][metric] for k in binary],
                    name="F1" if metric == "f1" else metric.capitalize(), marker_color=color)
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.05])
    return style(fig, 340)
