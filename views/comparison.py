"""Model Comparison - compare runs with interactive Plotly charts."""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from views.common import get_settings, load_runs, page_header, run_label

METRICS = ["accuracy", "precision", "recall", "f1_score"]


def render():
    settings = get_settings()
    page_header("Model Comparison", "Compare accuracy, precision, recall and F1-score.")

    runs = load_runs(settings)
    if runs.empty:
        st.info("No runs to compare yet. Train some models first.")
        return

    labels = {run_label(row): row["run_id"] for _, row in runs.iterrows()}
    # default: the latest run of each model type
    latest = runs.sort_values("start_time", ascending=False).drop_duplicates("model_type")
    default = [run_label(row) for _, row in latest.iterrows()]
    chosen = st.multiselect("Runs to compare", list(labels.keys()), default=default)
    if not chosen:
        st.warning("Select at least one run.")
        return

    data = runs[runs["run_id"].isin([labels[c] for c in chosen])].copy()
    data["name"] = data["model_type"] + " · " + data["run_id"].str[:6]

    rank_metric = st.selectbox("Rank by", METRICS, index=3)
    best = data.loc[data[rank_metric].idxmax()]
    st.success(f"🏆 Best by **{rank_metric}**: **{best['model_type']}** "
               f"(run `{best['run_id'][:8]}`) — {rank_metric} = {best[rank_metric]:.4f}")

    long = data.melt(id_vars="name", value_vars=METRICS, var_name="metric")
    fig = px.bar(long, x="metric", y="value", color="name", barmode="group",
                 text_auto=".3f", range_y=[0, 1.05], title="Metrics by run")
    fig.update_layout(height=400, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        radar = go.Figure()
        for _, row in data.iterrows():
            values = [row[m] for m in METRICS]
            radar.add_trace(go.Scatterpolar(r=values + values[:1], theta=METRICS + METRICS[:1],
                                            fill="toself", name=row["name"]))
        lo = max(0.0, float(data[METRICS].min().min()) - 0.05)
        radar.update_layout(polar=dict(radialaxis=dict(range=[lo, 1])), height=400,
                            title="Metric profile", margin=dict(l=30, r=30, t=50, b=10))
        st.plotly_chart(radar, width="stretch")
    with right:
        fig2 = px.scatter(data, x="training_time_sec", y=rank_metric, color="model_type",
                          size=[14] * len(data), hover_name="name",
                          title=f"{rank_metric} vs training time")
        fig2.update_layout(height=400, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig2, width="stretch")

    st.subheader("Comparison table")
    table = data[["name", *METRICS, "roc_auc", "training_time_sec", "run_id"]]
    st.dataframe(table.style.highlight_max(subset=METRICS, color="#C8F0D2"),
                 width="stretch", hide_index=True)
    st.caption("Tip: register the winner on the **Model Registry** page.")
