"""Dataset Management - upload, preview, analyse and choose the target."""

import plotly.express as px
import streamlit as st

from src import monitoring
from src.data_utils import (check_target, dataset_info, default_feature_columns,
                            guess_target_column, list_datasets, load_csv,
                            missing_value_report, save_uploaded_dataset, summary_statistics)
from views.common import get_settings, page_header


def render():
    settings = get_settings()
    page_header("Dataset Management",
                "Upload a CSV or use the sample, explore it and pick the target column.")

    source = st.radio("Dataset source", ["Saved datasets", "Upload new CSV"], horizontal=True)

    df, name = None, None
    if source == "Upload new CSV":
        file = st.file_uploader("Upload a CSV file", type=["csv"])
        if file is not None:
            try:
                df = load_csv(file)
                path = save_uploaded_dataset(df, file.name)
                name = path.name
                st.success(f"Uploaded and saved to `data/uploads/{path.name}` "
                           f"({df.shape[0]} rows × {df.shape[1]} columns).")
                # log only once per uploaded file (Streamlit reruns this code often)
                if st.session_state.get("last_upload") != (file.name, file.size):
                    st.session_state.last_upload = (file.name, file.size)
                    monitoring.log_activity(settings.mode, "Dataset uploaded", path.name)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read this CSV: {exc}")
    else:
        datasets = list_datasets()
        if not datasets:
            st.warning("No datasets found. Upload one.")
        else:
            labels = list(datasets.keys())
            current = st.session_state.get("active_label")
            index = labels.index(current) if current in labels else 0
            label = st.selectbox("Choose a dataset", labels, index=index)
            path = datasets[label]
            st.caption(" · ".join(f"{k}: {v}" for k, v in dataset_info(path).items()))
            df = load_csv(path)
            name = path.name

    if df is None:
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing cells", int(df.isna().sum().sum()))
    c4.metric("Duplicate rows", int(df.duplicated().sum()))

    tab_prev, tab_missing, tab_stats, tab_target = st.tabs(
        ["👀 Preview", "🕳️ Missing values", "📐 Statistics", "🎯 Target & features"])

    with tab_prev:
        st.dataframe(df.head(100), width="stretch")
        st.caption("Showing the first 100 rows.")

    with tab_missing:
        report = missing_value_report(df)
        left, right = st.columns([2, 3])
        left.dataframe(report, width="stretch", hide_index=True)
        with_missing = report[report["missing"] > 0]
        if with_missing.empty:
            right.success("No missing values in this dataset.")
        else:
            fig = px.bar(with_missing, x="column", y="missing_%", text="missing",
                         title="Missing values per column (%)")
            fig.update_layout(height=350, margin=dict(l=10, r=10, t=50, b=10))
            right.plotly_chart(fig, width="stretch")
            right.info("Missing values are handled automatically during training: "
                       "numbers → median, categories → 'missing'.")

    with tab_stats:
        stats = summary_statistics(df)
        if stats.empty:
            st.info("No numeric columns.")
        else:
            st.dataframe(stats, width="stretch")
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        if numeric_cols:
            col = st.selectbox("Distribution of", numeric_cols)
            fig = px.histogram(df, x=col, nbins=40)
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, width="stretch")

    with tab_target:
        columns = df.columns.tolist()
        default_target = st.session_state.get("active_target")
        if default_target not in columns:
            default_target = guess_target_column(df)
        target = st.selectbox("Target column (what to predict)", columns,
                              index=columns.index(default_target))
        problems = check_target(df, target)
        counts = df[target].value_counts(dropna=False).reset_index()
        counts.columns = [target, "count"]
        left, right = st.columns(2)
        fig = px.pie(counts, names=target, values="count", title="Class distribution", hole=0.4)
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=50, b=10))
        left.plotly_chart(fig, width="stretch")

        default_features = default_feature_columns(df, target)
        skipped = [c for c in columns if c not in default_features and c != target]
        features = right.multiselect("Feature columns",
                                     [c for c in columns if c != target],
                                     default=default_features)
        if skipped:
            right.caption(f"Not selected by default (look like IDs / free text): {skipped}")

        for problem in problems:
            st.error(problem)

        if st.button("✅ Use this dataset", type="primary",
                     disabled=bool(problems) or not features):
            st.session_state.active_df = df
            st.session_state.active_name = name
            st.session_state.active_target = target
            st.session_state.active_features = features
            st.session_state.active_label = next(
                (k for k, v in list_datasets().items() if v.name == name), None)
            monitoring.log_activity(settings.mode, "Dataset selected",
                                    f"{name} (target={target}, {len(features)} features)")
            st.success(f"**{name}** is now the active dataset. "
                       "Go to **Model Training** to train models.")
