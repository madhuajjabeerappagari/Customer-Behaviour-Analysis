"""Reusable Plotly & Matplotlib visualization builders with navy/purple styling."""

from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from src.analysis.rfm_analysis import RFM_SEGMENT_COLORS
from src.config import THEME_COLORS

CLUSTER_PALETTE = [
    "#1E3A8A",
    "#7C3AED",
    "#0D9488",
    "#E11D48",
    "#D97706",
    "#2563EB",
    "#9333EA",
    "#059669",
]


def _apply_plotly_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=THEME_COLORS["navy"])),
        height=height,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color=THEME_COLORS["navy"], family="sans-serif"),
        margin=dict(l=40, r=24, t=52, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
        hoverlabel=dict(bgcolor="#0F172A", font_color="white"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E2E8F0", linecolor="#CBD5E1")
    return fig


def plot_monthly_revenue_and_orders(monthly_df: pd.DataFrame, currency: str = "£") -> go.Figure:
    """Dual-axis chart of monthly revenue (bar/area) and order count (line)."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=monthly_df["year_month"],
            y=monthly_df["revenue"],
            name=f"Revenue ({currency})",
            marker_color=THEME_COLORS["royal_navy"],
            opacity=0.88,
            hovertemplate="%{x}<br>Revenue: " + currency + "%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly_df["year_month"],
            y=monthly_df["orders"],
            name="Transactions",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color=THEME_COLORS["purple"], width=2.8),
            marker=dict(size=7, color=THEME_COLORS["purple"]),
            hovertemplate="%{x}<br>Orders: %{y:,}<extra></extra>",
        )
    )
    fig.update_layout(
        yaxis=dict(title=f"Revenue ({currency})", gridcolor="#E2E8F0"),
        yaxis2=dict(
            title="Transactions",
            overlaying="y",
            side="right",
            showgrid=False,
        ),
    )
    return _apply_plotly_layout(fig, "Monthly Revenue & Transaction Volume", height=400)


def plot_purchase_frequency(freq_df: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        freq_df,
        x="frequency_bucket",
        y="customer_count",
        text="customer_count",
        color="customer_count",
        color_continuous_scale=["#60A5FA", "#1E3A8A", "#6D28D9"],
    )
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(coloraxis_showscale=False, xaxis_title="Orders per Customer", yaxis_title="Customers")
    return _apply_plotly_layout(fig, "Customer Purchase Frequency Distribution", height=360)


def plot_repeat_donut(repeat_df: pd.DataFrame, value_col: str, title: str) -> go.Figure:
    fig = px.pie(
        repeat_df,
        names="buyer_type",
        values=value_col,
        hole=0.56,
        color_discrete_sequence=[THEME_COLORS["royal_navy"], THEME_COLORS["purple"]],
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return _apply_plotly_layout(fig, title, height=340)


def plot_top_horizontal_bar(
    df: pd.DataFrame,
    y_col: str,
    x_col: str,
    title: str,
    color: str = THEME_COLORS["indigo"],
) -> go.Figure:
    plot_df = df.copy()
    plot_df[y_col] = plot_df[y_col].astype(str).str.slice(0, 42)
    plot_df = plot_df.sort_values(x_col, ascending=True)
    fig = go.Figure(
        go.Bar(
            x=plot_df[x_col],
            y=plot_df[y_col],
            orientation="h",
            marker_color=color,
            hovertemplate="%{y}<br>Value: %{x:,.2f}<extra></extra>",
        )
    )
    return _apply_plotly_layout(fig, title, height=390)


def plot_order_heatmap_matplotlib(pivot_df: pd.DataFrame) -> plt.Figure:
    """Create a Seaborn day-of-week vs hour-of-day order density heatmap."""
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    cmap = sns.color_palette("light:#5B21B6", as_cmap=True)
    sns.heatmap(
        pivot_df,
        cmap=cmap,
        linewidths=0.5,
        linecolor="#F1F5F9",
        ax=ax,
        cbar_kws={"label": "Distinct Orders"},
    )
    ax.set_title("Order Activity Heatmap (Day of Week vs Hour)", fontsize=12, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Hour of Day", fontsize=9.5)
    ax.set_ylabel("")
    ax.tick_params(labelsize=8.5)
    fig.tight_layout()
    return fig


def plot_rfm_distributions(rfm_df: pd.DataFrame) -> plt.Figure:
    """Matplotlib/Seaborn distribution panels for Recency, Frequency, and Monetary."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2))
    specs = [
        ("recency", "Recency (Days Since Last Order)", THEME_COLORS["royal_navy"]),
        ("frequency", "Frequency (Distinct Orders, ≤98th pct)", THEME_COLORS["purple"]),
        ("monetary", "Monetary (Total Spend, ≤98th pct)", THEME_COLORS["teal"]),
    ]
    for ax, (col, label, color) in zip(axes, specs):
        values = rfm_df[col].dropna()
        if col in {"frequency", "monetary"} and len(values) > 10:
            cap = values.quantile(0.98)
            values = values[values <= cap]
        sns.histplot(values, bins=25, kde=True, color=color, ax=ax, alpha=0.72)
        ax.set_title(label, fontsize=9.5, fontweight="bold", color="#0F172A")
        ax.set_xlabel("")
        ax.set_ylabel("Customers", fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_rfm_segments(summary_df: pd.DataFrame, metric_col: str = "customers", title: str = "Customers by RFM Segment") -> go.Figure:
    ordered = summary_df.sort_values(metric_col, ascending=True)
    bar_colors = [RFM_SEGMENT_COLORS.get(s, THEME_COLORS["indigo"]) for s in ordered["rfm_segment"]]
    fig = go.Figure(
        go.Bar(
            x=ordered[metric_col],
            y=ordered["rfm_segment"],
            orientation="h",
            marker_color=bar_colors,
            hovertemplate="%{y}<br>Value: %{x:,.2f}<extra></extra>",
        )
    )
    return _apply_plotly_layout(fig, title, height=400)


def plot_elbow_curve(eval_df: pd.DataFrame, optimal_k: int) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=eval_df["k"],
            y=eval_df["inertia"],
            mode="lines+markers",
            name="Inertia (WCSS)",
            line=dict(color=THEME_COLORS["royal_navy"], width=3),
            marker=dict(size=9),
        )
    )
    if optimal_k in eval_df["k"].values:
        opt_y = float(eval_df.loc[eval_df["k"] == optimal_k, "inertia"].iloc[0])
        fig.add_vline(x=optimal_k, line_dash="dash", line_color=THEME_COLORS["purple"], annotation_text=f"Optimal k={optimal_k}")
        fig.add_trace(
            go.Scatter(
                x=[optimal_k],
                y=[opt_y],
                mode="markers",
                name=f"Selected Opt k={optimal_k}",
                marker=dict(size=14, color=THEME_COLORS["purple"], symbol="star"),
            )
        )
    fig.update_layout(xaxis_title="Number of Clusters (k)", yaxis_title="Inertia (WCSS)")
    return _apply_plotly_layout(fig, "Elbow Method (Within-Cluster Sum of Squares)", height=360)


def plot_silhouette_curve(eval_df: pd.DataFrame, optimal_k: int) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=eval_df["k"],
            y=eval_df["silhouette_score"],
            mode="lines+markers",
            name="Silhouette Score",
            line=dict(color=THEME_COLORS["purple"], width=3),
            marker=dict(size=9),
        )
    )
    if optimal_k in eval_df["k"].values:
        opt_row = eval_df.loc[eval_df["k"] == optimal_k, "silhouette_score"].iloc[0]
        if pd.notna(opt_row):
            fig.add_vline(x=optimal_k, line_dash="dash", line_color=THEME_COLORS["royal_navy"], annotation_text=f"Best k={optimal_k}")
    fig.update_layout(xaxis_title="Number of Clusters (k)", yaxis_title="Silhouette Score")
    return _apply_plotly_layout(fig, "Silhouette Score by Cluster Count", height=360)


def plot_clusters_pca(clustered_df: pd.DataFrame, explained_pct: float) -> go.Figure:
    plot_df = clustered_df.copy()
    if len(plot_df) > 4000:
        plot_df = plot_df.sample(4000, random_state=42)
    fig = px.scatter(
        plot_df,
        x="pca_1",
        y="pca_2",
        color="cluster_label",
        color_discrete_sequence=CLUSTER_PALETTE,
        hover_data=["customer_id", "recency", "frequency", "monetary"],
        opacity=0.72,
    )
    fig.update_traces(marker=dict(size=6.5))
    fig.update_layout(
        xaxis_title="PCA Component 1",
        yaxis_title="PCA Component 2",
        legend_title_text="Cluster",
    )
    return _apply_plotly_layout(
        fig, f"K-Means Customer Clusters (2D PCA — {explained_pct:.1f}% variance explained)", height=430
    )


def plot_clusters_3d(clustered_df: pd.DataFrame) -> go.Figure:
    plot_df = clustered_df.copy()
    if len(plot_df) > 3000:
        plot_df = plot_df.sample(3000, random_state=42)
    fig = px.scatter_3d(
        plot_df,
        x="recency",
        y="frequency",
        z="monetary",
        color="cluster_label",
        color_discrete_sequence=CLUSTER_PALETTE,
        hover_data=["customer_id"],
        opacity=0.72,
    )
    fig.update_traces(marker=dict(size=4))
    fig.update_layout(
        title=dict(text="3D RFM Cluster Space", font=dict(size=15, color=THEME_COLORS["navy"])),
        height=460,
        margin=dict(l=0, r=0, t=42, b=0),
        scene=dict(
            xaxis_title="Recency (days)",
            yaxis_title="Frequency (orders)",
            zaxis_title="Monetary",
        ),
    )
    return fig


def plot_association_rules_scatter(rules_df: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        rules_df.head(150),
        x="support",
        y="confidence",
        size="lift",
        color="lift",
        color_continuous_scale=["#60A5FA", "#1E3A8A", "#7C3AED"],
        hover_data={
            "antecedents_str": True,
            "consequents_str": True,
            "support": ":.4f",
            "confidence": ":.2%",
            "lift": ":.2f",
        },
        labels={"support": "Support", "confidence": "Confidence", "lift": "Lift"},
    )
    return _apply_plotly_layout(fig, "Association Rules: Support vs Confidence (sized & colored by Lift)", height=410)


def plot_top_rules_lift(rules_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    top = rules_df.head(top_n).copy()
    top["rule_label"] = (
        top["antecedents_str"].str.slice(0, 24)
        + " → "
        + top["consequents_str"].str.slice(0, 24)
    )
    top = top.sort_values("lift", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=top["lift"],
            y=top["rule_label"],
            orientation="h",
            marker=dict(
                color=top["confidence"],
                colorscale=[[0, "#1E3A8A"], [1, "#7C3AED"]],
                colorbar=dict(title="Confidence"),
            ),
            hovertemplate="%{y}<br>Lift: %{x:.2f}x<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Lift (× above random)")
    return _apply_plotly_layout(fig, f"Top {len(top)} Association Rules by Lift", height=420)


def plot_product_network(rules_df: pd.DataFrame, max_rules: int = 18) -> go.Figure:
    """Simple circular network graph of top product co-purchase rules (zero extra deps)."""
    subset = rules_df.head(max_rules).copy()
    nodes: List[str] = sorted(
        set(subset["antecedents_str"].tolist()) | set(subset["consequents_str"].tolist())
    )
    n = max(1, len(nodes))
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos: Dict[str, tuple[float, float]] = {
        node: (float(np.cos(a)), float(np.sin(a))) for node, a in zip(nodes, angles)
    }

    edge_x, edge_y = [], []
    for r in subset.itertuples(index=False):
        x0, y0 = pos[r.antecedents_str]
        x1, y1 = pos[r.consequents_str]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=1.4, color="rgba(109, 40, 217, 0.45)"),
            hoverinfo="none",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[pos[k][0] for k in nodes],
            y=[pos[k][1] for k in nodes],
            mode="markers+text",
            text=[k[:20] for k in nodes],
            textposition="top center",
            hovertext=nodes,
            hoverinfo="text",
            marker=dict(
                size=14,
                color=THEME_COLORS["royal_navy"],
                line=dict(width=2, color="#EDE9FE"),
            ),
            textfont=dict(size=9.5, color=THEME_COLORS["navy"]),
            showlegend=False,
        )
    )
    fig.update_layout(
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.45, 1.45]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.35, 1.35]),
    )
    return _apply_plotly_layout(fig, f"Top {len(subset)} Product Association Network", height=470)


# --- ADVANCED INTELLIGENCE CHART BUILDERS ---

def plot_cohort_heatmap(retention_pct: pd.DataFrame) -> go.Figure:
    """Interactive Plotly monthly customer acquisition cohort retention heatmap."""
    z = retention_pct.to_numpy(dtype=float)
    x_labels = [f"M+{c}" for c in retention_pct.columns]
    y_labels = list(retention_pct.index)
    text = [[f"{val:.1f}%" if val > 0 else "" for val in row] for row in z]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x_labels,
            y=y_labels,
            text=text,
            texttemplate="%{text}",
            textfont={"size": 9.5},
            colorscale=[[0, "#F1F5F9"], [0.25, "#C4B5FD"], [0.6, "#6D28D9"], [1.0, "#0F172A"]],
            colorbar=dict(title="Retention %"),
            hovertemplate="Cohort: %{y}<br>Month Offset: %{x}<br>Retention: %{z:.1f}%<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", title="Acquisition Cohort")
    fig.update_xaxes(title="Months Since First Purchase")
    return _apply_plotly_layout(fig, "Monthly Customer Retention Cohort Heatmap (%)", height=460)


def plot_new_vs_returning(monthly_repeat_df: pd.DataFrame) -> go.Figure:
    """Stacked bar of monthly new vs returning active customers."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=monthly_repeat_df["order_month"],
            y=monthly_repeat_df["new_customers"],
            name="New Customers",
            marker_color=THEME_COLORS["royal_navy"],
        )
    )
    fig.add_trace(
        go.Bar(
            x=monthly_repeat_df["order_month"],
            y=monthly_repeat_df["returning_customers"],
            name="Returning Customers",
            marker_color=THEME_COLORS["purple"],
        )
    )
    fig.update_layout(barmode="stack", yaxis_title="Active Customers")
    return _apply_plotly_layout(fig, "Monthly Active Customers: New vs Returning", height=360)


def plot_lifecycle_stages(lc_summary: pd.DataFrame) -> go.Figure:
    """Horizontal bar of customer lifecycle stages colored by stage."""
    fig = go.Figure(
        go.Bar(
            x=lc_summary["customers"],
            y=lc_summary["lifecycle_stage"],
            orientation="h",
            marker_color=[
                THEME_COLORS["blue"],
                THEME_COLORS["emerald"],
                THEME_COLORS["teal"],
                THEME_COLORS["amber"],
                THEME_COLORS["slate"],
            ][: len(lc_summary)],
            text=[f"{int(c):,} ({p:.1f}%)" for c, p in zip(lc_summary["customers"], lc_summary["customer_pct"])],
            textposition="outside",
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(xaxis_title="Customers")
    return _apply_plotly_layout(fig, "Customer Purchase Lifecycle Distribution", height=360)


def plot_clv_actual_vs_pred(holdout_df: pd.DataFrame, currency: str = "£") -> go.Figure:
    """Actual vs predicted future CLV scatter plot on holdout test set."""
    plot_df = holdout_df.copy()
    if len(plot_df) > 2000:
        plot_df = plot_df.sample(2000, random_state=42)
    cap = float(max(plot_df["actual_future_clv"].quantile(0.98), plot_df["predicted_future_clv"].quantile(0.98), 100.0))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df["actual_future_clv"],
            y=plot_df["predicted_future_clv"],
            mode="markers",
            name="Holdout Customers",
            marker=dict(size=6, color=THEME_COLORS["purple"], opacity=0.55),
            hovertemplate="Actual: " + currency + "%{x:,.2f}<br>Predicted: " + currency + "%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, cap],
            y=[0, cap],
            mode="lines",
            name="Ideal Fit (y = x)",
            line=dict(color=THEME_COLORS["royal_navy"], dash="dash", width=2),
        )
    )
    fig.update_layout(
        xaxis=dict(title=f"Actual Future Spend ({currency})", range=[0, cap * 1.05]),
        yaxis=dict(title=f"Predicted Future Spend ({currency})", range=[0, cap * 1.05]),
    )
    return _apply_plotly_layout(fig, "CLV Holdout: Actual vs Predicted (clipped at 98th pct)", height=400)


def plot_feature_importance(imp_df: pd.DataFrame, title: str = "Model Feature Importance (%)") -> go.Figure:
    ordered = imp_df.sort_values("importance_pct", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=ordered["importance_pct"],
            y=ordered["feature"].str.replace("_", " ").str.title(),
            orientation="h",
            marker_color=THEME_COLORS["indigo"],
            text=[f"{v:.1f}%" for v in ordered["importance_pct"]],
            textposition="outside",
        )
    )
    fig.update_layout(xaxis_title="Relative Importance (%)")
    return _apply_plotly_layout(fig, title, height=390)


def plot_confusion_matrix(cm: np.ndarray) -> go.Figure:
    labels = ["Active (0)", "Churned (1)"]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Pred Active (0)", "Pred Churned (1)"],
            y=labels,
            text=[[f"{int(v):,}" for v in row] for row in cm],
            texttemplate="%{text}",
            textfont={"size": 14},
            colorscale=[[0, "#EDE9FE"], [1, "#1E3A8A"]],
            showscale=False,
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_plotly_layout(fig, "Churn Confusion Matrix (Holdout Test Set)", height=340)


def plot_roc_curve(roc_df: pd.DataFrame, auc_score: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=roc_df["fpr"],
            y=roc_df["tpr"],
            mode="lines",
            name=f"Model ROC (AUC = {auc_score:.3f})",
            line=dict(color=THEME_COLORS["purple"], width=3),
            fill="tozeroy",
            fillcolor="rgba(124, 58, 237, 0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (0.500)",
            line=dict(color="#94A3B8", dash="dash"),
        )
    )
    fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    return _apply_plotly_layout(fig, "ROC Curve — Holdout Evaluation", height=340)


def plot_sales_forecast(
    history_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    currency: str = "£",
    title: str = "Historical & Forecasted Revenue",
) -> go.Figure:
    fig = go.Figure()
    # 95% uncertainty band
    fig.add_trace(
        go.Scatter(
            x=pd.concat([forecast_df["date"], forecast_df["date"][::-1]]),
            y=pd.concat([forecast_df["upper_95"], forecast_df["lower_95"][::-1]]),
            fill="toself",
            fillcolor="rgba(124, 58, 237, 0.12)",
            line=dict(color="rgba(255,255,255,0)"),
            name="95% Uncertainty Band",
            hoverinfo="skip",
        )
    )
    # 80% uncertainty band
    fig.add_trace(
        go.Scatter(
            x=pd.concat([forecast_df["date"], forecast_df["date"][::-1]]),
            y=pd.concat([forecast_df["upper_80"], forecast_df["lower_80"][::-1]]),
            fill="toself",
            fillcolor="rgba(124, 58, 237, 0.22)",
            line=dict(color="rgba(255,255,255,0)"),
            name="80% Uncertainty Band",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=history_df["date"],
            y=history_df["revenue"],
            mode="lines+markers",
            name="Historical Actual",
            line=dict(color=THEME_COLORS["royal_navy"], width=2.4),
            marker=dict(size=4.5),
            hovertemplate="%{x|%Y-%m-%d}<br>Actual: " + currency + "%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=holdout_df["date"],
            y=holdout_df["predicted_revenue"],
            mode="lines",
            name="Holdout Backtest",
            line=dict(color=THEME_COLORS["teal"], width=2, dash="dot"),
            hovertemplate="%{x|%Y-%m-%d}<br>Backtest: " + currency + "%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["date"],
            y=forecast_df["forecast_revenue"],
            mode="lines+markers",
            name="Forward Estimate",
            line=dict(color=THEME_COLORS["purple"], width=2.8, dash="dash"),
            marker=dict(size=6),
            hovertemplate="%{x|%Y-%m-%d}<br>Forecast: " + currency + "%{y:,.2f}<extra></extra>",
        )
    )
    fig.update_layout(yaxis_title=f"Revenue ({currency})")
    return _apply_plotly_layout(fig, title, height=440)


def plot_revenue_anomalies(daily_df: pd.DataFrame, currency: str = "£") -> go.Figure:
    fig = go.Figure()
    if "expected_upper" in daily_df.columns and "expected_lower" in daily_df.columns:
        fig.add_trace(
            go.Scatter(
                x=pd.concat([daily_df["date_only"], daily_df["date_only"][::-1]]),
                y=pd.concat([daily_df["expected_upper"].fillna(0), daily_df["expected_lower"].fillna(0)[::-1]]),
                fill="toself",
                fillcolor="rgba(30, 58, 138, 0.09)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Expected Range (Rolling)",
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=daily_df["date_only"],
            y=daily_df["revenue"],
            mode="lines",
            name="Daily Revenue",
            line=dict(color=THEME_COLORS["royal_navy"], width=1.8),
        )
    )
    anoms = daily_df.loc[daily_df["is_anomaly"]]
    if not anoms.empty:
        fig.add_trace(
            go.Scatter(
                x=anoms["date_only"],
                y=anoms["revenue"],
                mode="markers",
                name="Detected Anomaly",
                marker=dict(color=THEME_COLORS["rose"], size=9.5, symbol="diamond", line=dict(width=1, color="white")),
                hovertemplate="%{x|%Y-%m-%d}<br>Revenue: " + currency + "%{y:,.2f}<br>%{text}<extra></extra>",
                text=anoms["anomaly_type"],
            )
        )
    fig.update_layout(yaxis_title=f"Daily Revenue ({currency})")
    return _apply_plotly_layout(fig, "Daily Revenue with Detected Anomalies", height=420)


def plot_yearly_monthly_comparison(df: pd.DataFrame, currency: str = "£") -> go.Figure:
    """Compare revenue by calendar month across years present in the dataset."""
    work = df.copy()
    work["year"] = work["invoice_date"].dt.year.astype(str)
    work["month_num"] = work["invoice_date"].dt.month
    work["month_name"] = work["invoice_date"].dt.strftime("%b")
    grouped = (
        work.groupby(["year", "month_num", "month_name"], as_index=False)["total_price"]
        .sum()
        .sort_values(["month_num", "year"])
    )
    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig = px.bar(
        grouped,
        x="month_name",
        y="total_price",
        color="year",
        barmode="group",
        category_orders={"month_name": month_order},
        color_discrete_sequence=[THEME_COLORS["royal_navy"], THEME_COLORS["purple"], THEME_COLORS["teal"]],
        labels={"month_name": "Month", "total_price": f"Revenue ({currency})", "year": "Year"},
    )
    return _apply_plotly_layout(fig, "Monthly Revenue Comparison by Year", height=360)
