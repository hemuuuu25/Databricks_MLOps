"""Monitoring - prediction count, latency, model version and history."""

import plotly.express as px
import streamlit as st

from src import monitoring
from views.common import get_settings, page_header


def render():
    get_settings()
    page_header("Monitoring",
                "Prediction count, latency, model version and history "
                "(recorded by this app for every prediction request).")

    df = monitoring.read_predictions()
    if df.empty:
        st.info("No predictions logged yet. Make some on the **Predictions** page.")
        return

    summary = monitoring.prediction_summary(df)
    c = st.columns(5)
    c[0].metric("Total predictions", summary["total"])
    c[1].metric("Requests", summary["requests"])
    c[2].metric("Avg latency (ms)", summary["avg_latency"])
    c[3].metric("P95 latency (ms)", summary["p95_latency"])
    c[4].metric("Latest model version", summary["latest_version"])

    sources = st.multiselect("Filter by source", sorted(df["source"].unique()))
    if sources:
        df = df[df["source"].isin(sources)]

    requests = df.drop_duplicates("request_id").sort_values("timestamp")
    left, right = st.columns(2)
    with left:
        fig = px.line(requests, x="timestamp", y="latency_ms", color="source", markers=True,
                      title="Latency per request (ms)")
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        per_minute = (df.set_index("timestamp").resample("1min").size()
                      .reset_index(name="predictions"))
        per_minute = per_minute[per_minute["predictions"] > 0]
        fig = px.bar(per_minute, x="timestamp", y="predictions", title="Predictions per minute")
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        by_version = (df.groupby(["model", "model_version"]).size()
                      .reset_index(name="predictions"))
        by_version["model / version"] = by_version["model"] + " v" + by_version["model_version"]
        fig = px.bar(by_version, x="model / version", y="predictions",
                     title="Predictions by model version")
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        dist = df["prediction"].value_counts().reset_index()
        dist.columns = ["prediction", "count"]
        fig = px.pie(dist, names="prediction", values="count", hole=0.4,
                     title="Prediction distribution")
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Prediction history")
    st.dataframe(df.sort_values("timestamp", ascending=False), width="stretch",
                 hide_index=True)
    st.download_button("⬇️ Download prediction log",
                       df.to_csv(index=False).encode("utf-8"),
                       file_name="prediction_log.csv", mime="text/csv")
    with st.expander("Clear the prediction log"):
        sure = st.checkbox("Yes, delete all logged predictions")
        if st.button("🗑️ Clear log", disabled=not sure):
            monitoring.clear_predictions()
            st.success("Prediction log cleared.")
            st.rerun()
