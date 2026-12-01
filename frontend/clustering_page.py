import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import streamlit as st

from core.clustering_workflow import (
    run_clustering_workflow
)

from agents.model_saver_agent import json_converter


BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs" / "clustering"

MAX_ROWS = 10000
MAX_FEATURES = 50


def save_clustering_results(
    result,
    run_dir,
    dataset_source,
    excluded_columns
):

    profile = result["profile"]

    optimization = result["optimization"]

    clustered_data = profile["clustered_data"]

    cluster_summary = profile["cluster_summary"]

    cluster_summary.to_csv(
        run_dir / "cluster_summary.csv"
    )

    clustered_data.to_csv(
        run_dir / "clustered_data.csv",
        index=False
    )

    optimization["leaderboard"].to_csv(
        run_dir / "leaderboard.csv",
        index=False
    )

    for index, (feature, report) in enumerate(
        profile["numerical_profile"].items()
    ):

        report.to_csv(
            run_dir / f"numerical_profile_{index}.csv"
        )

    for index, (feature, report) in enumerate(
        profile["categorical_profile"].items()
    ):

        report.to_csv(
            run_dir / f"categorical_profile_{index}.csv",
            index=False
        )

    summary = {
        "status": "completed",

        "dataset_source": dataset_source,

        "best_model": result["best_model_name"],

        "best_parameters": result["best_parameters"],

        "best_metrics": optimization["best_result"],

        "training_records": result["training_records"],

        "processed_records": result["processed_records"],

        "number_of_clusters": int(
            clustered_data.loc[
                clustered_data["Cluster"] != -1,
                "Cluster"
            ].nunique()
        ),

        "noise_records": int(
            (clustered_data["Cluster"] == -1).sum()
        ),

        "excluded_columns": excluded_columns,

        "stability": result["stability"],

        "model_path": (
            str(result["model_path"])
            if result["model_path"] is not None
            else None
        ),

        "numerical_features": list(
            profile["numerical_profile"].keys()
        ),

        "categorical_features": list(
            profile["categorical_profile"].keys()
        )
    }

    with (run_dir / "summary.json").open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            default=json_converter
        )

    return summary


def show_clustering_results(run_dir):

    run_dir = Path(run_dir)

    with (run_dir / "summary.json").open(
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    st.divider()

    st.header("Clustering Results")

    st.success(
        "Clustering completed successfully!"
    )

    st.caption(
        f"Dataset: {summary['dataset_source']} | "
        f"Run: {run_dir.name}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Selected Algorithm",
        summary["best_model"]
    )

    col2.metric(
        "Number of Clusters",
        summary["number_of_clusters"]
    )

    col3.metric(
        "Processed Records",
        summary["processed_records"]
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Training Records",
        summary["training_records"]
    )

    col2.metric(
        "Noise Records",
        summary["noise_records"]
    )

    stability = summary["stability"]

    col3.metric(
        "Mean Stability ARI",
        (
            f"{stability['Mean_ARI']:.4f}"
            if stability is not None
            else "Not evaluated"
        )
    )

    if summary["model_path"] is None:

        st.warning(
            "The selected algorithm does not support "
            "prediction for new records. "
            "Only the processed records are clustered."
        )

    tabs = st.tabs([
        "Cluster Distribution",
        "Model Comparison",
        "Model Metrics",
        "Cluster Profiles",
        "Cluster Visualization",
        "Saved Artifacts"
    ])

    with tabs[0]:

        cluster_summary = pd.read_csv(
            run_dir / "cluster_summary.csv"
        )

        st.subheader("Cluster Distribution")

        st.dataframe(
            cluster_summary,
            hide_index=True
        )

        chart_data = cluster_summary.copy()

        chart_data["Cluster"] = (
            chart_data["Cluster"].astype(str)
        )

        st.bar_chart(
            chart_data.set_index(
                "Cluster"
            )["Customers"]
        )

        st.caption(
            "Cluster -1 represents noise when "
            "a density-based algorithm is selected."
        )

    with tabs[1]:

        st.subheader("Algorithm Comparison")

        leaderboard = pd.read_csv(
            run_dir / "leaderboard.csv"
        )

        st.dataframe(
            leaderboard,
            hide_index=True
        )

        st.caption(
            "Clustering configurations are ranked "
            "using the existing optimization engine."
        )

    with tabs[2]:

        st.subheader("Best Model Metrics")

        metrics = pd.DataFrame([
            {
                "Metric": key,
                "Value": str(value)
            }
            for key, value
            in summary["best_metrics"].items()
        ])

        st.dataframe(
            metrics,
            hide_index=True
        )

        st.subheader("Selected Parameters")

        st.json(
            summary["best_parameters"]
        )

        if stability is not None:

            st.subheader("Stability Evaluation")

            st.json(stability)

        st.caption(
            "Clustering metrics describe group structure. "
            "They do not measure supervised prediction accuracy."
        )

    with tabs[3]:

        st.subheader("Numerical Cluster Profiles")

        numerical = summary["numerical_features"]

        if numerical:

            feature = st.selectbox(
                "Select numerical feature",
                numerical,
                key="clustering_numeric_profile"
            )

            index = numerical.index(feature)

            report = pd.read_csv(
                run_dir / f"numerical_profile_{index}.csv"
            )

            st.dataframe(
                report,
                hide_index=True
            )

        st.subheader("Categorical Cluster Profiles")

        categorical = summary["categorical_features"]

        if categorical:

            feature = st.selectbox(
                "Select categorical feature",
                categorical,
                key="clustering_category_profile"
            )

            index = categorical.index(feature)

            report = pd.read_csv(
                run_dir / f"categorical_profile_{index}.csv"
            )

            st.dataframe(
                report,
                hide_index=True
            )

        else:

            st.info(
                "No categorical input features."
            )

    with tabs[4]:

        st.subheader("Cluster Visualization")

        clustered_data = pd.read_csv(
            run_dir / "clustered_data.csv"
        )

        numerical = [
            column
            for column in clustered_data.select_dtypes(
                include="number"
            ).columns
            if column != "Cluster"
        ]

        if len(numerical) >= 2:

            col1, col2 = st.columns(2)

            x_feature = col1.selectbox(
                "X-axis feature",
                numerical,
                index=0
            )

            y_feature = col2.selectbox(
                "Y-axis feature",
                numerical,
                index=1
            )

            plot_data = clustered_data[
                [
                    x_feature,
                    y_feature,
                    "Cluster"
                ]
            ].copy() if x_feature != y_feature else None

            if plot_data is None:

                st.warning(
                    "Select two different features."
                )

            else:

                plot_data["Cluster"] = (
                    plot_data["Cluster"].astype(str)
                )

                if len(plot_data) > 2000:

                    plot_data = plot_data.sample(
                        n=2000,
                        random_state=42
                    )

                st.scatter_chart(
                    plot_data,
                    x=x_feature,
                    y=y_feature,
                    color="Cluster"
                )

                st.caption(
                    "Two-feature projection of the clusters, "
                    "showing up to 2,000 records."
                )

        else:

            st.info(
                "At least two numerical features "
                "are required for a scatter plot."
            )

        st.subheader("Clustered Dataset")

        st.dataframe(
            clustered_data.head(100),
            hide_index=True
        )

    with tabs[5]:

        st.subheader("Download Clustering Results")

        st.download_button(
            "Download Clustered Dataset",
            data=(
                run_dir / "clustered_data.csv"
            ).read_bytes(),
            file_name="clustered_data.csv",
            mime="text/csv"
        )

        st.download_button(
            "Download Cluster Summary",
            data=(
                run_dir / "cluster_summary.csv"
            ).read_bytes(),
            file_name="cluster_summary.csv",
            mime="text/csv"
        )

        st.download_button(
            "Download Model Comparison",
            data=(
                run_dir / "leaderboard.csv"
            ).read_bytes(),
            file_name="leaderboard.csv",
            mime="text/csv"
        )

        st.download_button(
            "Download Clustering Report",
            data=(
                run_dir / "summary.json"
            ).read_bytes(),
            file_name="summary.json",
            mime="application/json"
        )

        model_path = summary["model_path"]

        if model_path is not None:

            model_path = Path(model_path)

            if model_path.is_file():

                st.download_button(
                    "Download Clustering Model",
                    data=model_path.read_bytes(),
                    file_name="clustering_model.joblib",
                    mime="application/octet-stream"
                )

        st.caption(f"Results directory: {run_dir}")


def show_clustering_page():

    st.title("Automated Clustering")

    st.write(
        "Discover hidden groups using "
        "unsupervised machine learning."
    )

    df = st.session_state.get(
        "active_dataset"
    )

    if df is None:

        st.warning(
            "Upload a dataset in Data Explorer first."
        )

        return

    config = st.session_state.get(
        "problem_configuration"
    )

    if (
        config is None
        or config["problem_type"] != "clustering"
    ):

        st.info(
            "In Data Explorer, select Clustering "
            "and confirm the problem configuration."
        )

        return

    source = st.session_state.get(
        "dataset_source",
        "Uploaded dataset"
    )

    st.success(f"Active Dataset: {source}")

    col1, col2 = st.columns(2)

    col1.metric("Rows", len(df))

    col2.metric("Columns", len(df.columns))

    if not 10 <= len(df) <= MAX_ROWS:

        st.error(
            f"Clustering requires between 10 "
            f"and {MAX_ROWS:,} records."
        )

        return

    suggested_exclusions = [
        column
        for column in df.columns
        if str(column).lower() in [
            "id",
            "customerid",
            "rownumber",
            "surname",
            "wineclass",
            "species",
            "exited",
            "diseaseprogression",
            "target",
            "label",
            "cluster"
        ]
    ]

    st.subheader("Clustering Configuration")

    with st.form("clustering_training_form"):

        excluded_columns = st.multiselect(
            "Columns to Exclude",
            options=list(df.columns),
            default=suggested_exclusions
        )

        st.caption(
            "Exclude identifiers and known target labels "
            "to avoid influencing the clustering results."
        )

        feature_mode = st.selectbox(
            "Feature Engineering",
            ["none", "banking", "banking_log"],
            format_func=lambda value: {
                "none": "No additional features",
                "banking": "Banking features",
                "banking_log": "Banking log features"
            }[value]
        )

        max_clusters = st.slider(
            "Maximum Number of Clusters",
            min_value=2,
            max_value=8,
            value=4
        )

        submitted = st.form_submit_button(
            "Start Clustering",
            type="primary"
        )

    if submitted:

        st.session_state.pop(
            "clustering_last_run",
            None
        )

        X = df.drop(
            columns=excluded_columns
        ).copy()

        if X.shape[1] == 0:

            st.error(
                "At least one input feature is required."
            )

            return

        if X.shape[1] > MAX_FEATURES:

            st.error(
                f"Use at most {MAX_FEATURES} features."
            )

            return

        if "Cluster" in X.columns:

            st.error(
                "Exclude the existing Cluster column."
            )

            return

        try:

            run_dir = (
                OUTPUT_DIR
                / ("run_" + uuid4().hex[:12])
            )

            run_dir.mkdir(
                parents=True,
                exist_ok=False
            )

            with st.spinner(
                "Comparing clustering algorithms..."
            ):

                result = run_clustering_workflow(
                    X=X,

                    feature_mode=feature_mode,

                    max_clusters=max_clusters,

                    model_path=str(
                        run_dir / "model.joblib"
                    ),

                    batch_size=1000
                )

                if result["status"] != "completed":

                    st.warning(
                        "No eligible clustering model found."
                    )

                    st.dataframe(
                        result["optimization"]["leaderboard"],
                        hide_index=True
                    )

                    return

                save_clustering_results(
                    result=result,

                    run_dir=run_dir,

                    dataset_source=source,

                    excluded_columns=excluded_columns
                )

                from tracking.automatic_tracking import auto_track_run
                
                tracking_message = auto_track_run('clustering', run_dir)
                st.caption(tracking_message)

                st.session_state[
                    "clustering_last_run"
                ] = str(run_dir)

                del result

        except Exception as error:

            st.error(
                f"Clustering failed: {error}"
            )

    last_run = st.session_state.get(
        "clustering_last_run"
    )

    if last_run is not None:

        st.caption(
            "Showing the most recent successful "
            "clustering run in this session."
        )

        show_clustering_results(last_run)