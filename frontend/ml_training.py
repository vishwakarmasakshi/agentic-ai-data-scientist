from pathlib import Path

import pandas as pd
import streamlit as st

from agents.agentic_workflow import run_agentic_workflow


MAX_TRAINING_ROWS = 10000
MAX_TRAINING_FEATURES = 50


def show_metric_table(metrics, sample_label):

    rows = []

    for name, value in metrics.items():

        if name == "Test_Samples":
            name = sample_label

        if isinstance(value, float):
            value = f"{value:.4f}"
        else:
            value = str(value)

        rows.append({
            "Metric": name,
            "Value": value
        })

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True
    )


def create_result_summary(result, dataset_source, config):

    explanation = result.get(
        "explainability_report"
    ) or {}

    report = result.get(
        "automated_report"
    ) or {}

    return {
        "dataset_source": dataset_source,

        "target_column": config["target_column"],

        "problem_type": config["problem_type"],

        "model": result["best_configuration"]["model"],

        "configuration": result["best_configuration"],

        "best_score": result["best_score"],

        "iterations": result["iterations"],

        "stop_reason": result["stop_reason"],

        "beats_dummy": result["beats_dummy"],

        "validation_results":
            result["validation_results"],

        "experiment_history":
            result["experiment_history"],

        "model_path": result["model_path"],

        "final_test_results":
            result.get("final_test_results"),

        "explainability_status":
            result.get("explainability_status"),

        "explainability_error":
            result.get("explainability_error"),

        "explanation_directory":
            explanation.get("output_directory"),

        "report_status":
            result.get("report_status"),

        "report_error":
            result.get("report_error"),

        "report_path":
            report.get("report_path")
    }


def show_training_results(result):

    st.divider()

    st.header("Model Training Results")

    st.caption(
        f"Dataset: {result['dataset_source']} | "
        f"Target: {result['target_column']}"
    )

    st.success("Model training completed successfully!")

    col1, col2 = st.columns(2)

    col1.metric(
        "Selected Model",
        result["model"]
    )

    col2.metric(
        "Best Selection Score",
        f"{result['best_score']:.4f}"
    )

    col3, col4 = st.columns(2)

    col3.metric(
        "Optimization Iterations",
        result["iterations"]
    )

    col4.metric(
        "Beats Dummy Baseline",
        "Yes" if result["beats_dummy"] else "No"
    )

    if not result["beats_dummy"]:

        st.warning(
            "The selected model did not demonstrate "
            "improvement over the dummy baseline."
        )

    st.write(
        "Stopping reason:",
        result["stop_reason"]
    )

    tabs = st.tabs([
        "Validation",
        "Optimization History",
        "Configuration",
        "SHAP Explainability",
        "Final Test",
        "Saved Artifacts"
    ])

    with tabs[0]:

        st.subheader("Validation Performance")

        show_metric_table(
            result["validation_results"],
            "Validation Samples"
        )

        st.caption(
            "Validation metrics are not final "
            "held-out test metrics."
        )

    with tabs[1]:

        st.subheader("Agentic Optimization History")

        history = pd.DataFrame(
            result["experiment_history"]
        )

        columns = [
            "iteration",
            "model",
            "objective",
            "selection_score",
            "improvement",
            "improved",
            "beats_dummy"
        ]

        available_columns = [
            column
            for column in columns
            if column in history.columns
        ]

        st.dataframe(
            history[available_columns],
            hide_index=True
        )

        if {
            "iteration",
            "selection_score"
        }.issubset(history.columns):

            st.line_chart(
                history.set_index(
                    "iteration"
                )["selection_score"]
            )

        objective = result[
            "configuration"
        ].get("objective")

        if objective in ["RMSE", "MAE"]:

            st.caption(
                "Lower selection scores are better."
            )

        else:

            st.caption(
                "Higher selection scores are better."
            )

    with tabs[2]:

        st.subheader("Best Model Configuration")

        st.json(result["configuration"])

    with tabs[3]:

        st.subheader("SHAP Explainability")

        if result["explainability_status"] == "completed":

            directory = Path(
                result["explanation_directory"]
            )

            importance_path = (
                directory / "feature_importance.csv"
            )

            if importance_path.is_file():

                importance = pd.read_csv(
                    importance_path
                )

                st.dataframe(
                    importance,
                    hide_index=True
                )

            for filename, title in [
                (
                    "shap_importance.png",
                    "Global Feature Importance"
                ),
                (
                    "shap_summary.png",
                    "SHAP Summary"
                ),
                (
                    "local_explanation.png",
                    "Local Prediction Explanation"
                )
            ]:

                image_path = directory / filename

                if image_path.is_file():

                    st.markdown(f"#### {title}")

                    st.image(str(image_path))

            st.caption(
                "SHAP explains model behavior on sampled "
                "records. It does not establish causation."
            )

        elif result["explainability_status"] == "failed":

            st.warning(
                "The model was trained, but "
                "SHAP explainability failed."
            )

            st.write(
                result["explainability_error"]
            )

        else:

            st.info(
                "SHAP explainability was skipped."
            )

    with tabs[4]:

        st.subheader("Final Held-Out Test Evaluation")

        final_test = result["final_test_results"]

        if final_test is None:

            st.info(
                "The final held-out test "
                "was not evaluated."
            )

        else:

            show_metric_table(
                final_test,
                "Test Samples"
            )

    with tabs[5]:

        st.subheader("Saved Model and Reports")

        st.write(
            "Model path:",
            result["model_path"]
        )

        st.write(
            "Report status:",
            result["report_status"]
        )

        model_path = Path(
            result["model_path"]
        )

        if model_path.is_file():

            st.download_button(
                "Download Trained Model",
                data=model_path.read_bytes(),
                file_name="model.joblib",
                mime="application/octet-stream"
            )

        if result["report_path"]:

            report_path = Path(
                result["report_path"]
            )

            if report_path.is_file():

                st.download_button(
                    "Download ML Report",
                    data=report_path.read_bytes(),
                    file_name="report.md",
                    mime="text/markdown"
                )

        if result["report_status"] == "failed":

            st.warning(
                "The model was saved, but "
                "report generation failed."
            )

            st.write(result["report_error"])


def show_ml_training():

    st.title("Agentic AI Model Training")

    st.write(
        "Train, optimize, evaluate and explain "
        "machine learning models."
    )

    df = st.session_state.get(
        "active_dataset"
    )

    config = st.session_state.get(
        "problem_configuration"
    )

    if df is None:

        st.warning(
            "Please upload a dataset in Data Explorer."
        )

        return

    if config is None:

        st.warning(
            "Please confirm your problem configuration "
            "in Data Explorer."
        )

        return

    target = config["target_column"]

    problem_type = config["problem_type"]

    dataset_source = st.session_state.get(
        "dataset_source",
        "Uploaded dataset"
    )

    if problem_type == "clustering":

        st.info(
            "The clustering training interface "
            "will be integrated separately."
        )

        return

    supported_problems = [
        "binary_classification",
        "multiclass_classification",
        "regression"
    ]

    if problem_type not in supported_problems:

        st.error("Unsupported problem type")

        return

    if target not in df.columns:

        st.error(
            "The configured target column "
            "is not present in the dataset."
        )

        return

    st.success(
        f"Active Dataset: {dataset_source}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Records", len(df))

    col2.metric("Columns", len(df.columns))

    col3.metric("Target", str(target))

    st.write(
        "Problem Type:",
        problem_type.replace("_", " ").title()
    )

    if len(df) > MAX_TRAINING_ROWS:

        st.warning(
            f"Training currently supports up to "
            f"{MAX_TRAINING_ROWS:,} rows. "
            "Upload a smaller representative dataset."
        )

        return

    feature_columns = [
        column
        for column in df.columns
        if column != target
    ]

    suggested_exclusions = [
        column
        for column in feature_columns
        if str(column).lower() in [
            "rownumber",
            "customerid",
            "surname",
            "id"
        ]
    ]

    st.subheader("Training Configuration")

    with st.form("agentic_training_form"):

        excluded_columns = st.multiselect(
            "Columns to Exclude",
            options=feature_columns,
            default=suggested_exclusions
        )

        st.caption(
            "Exclude identifiers, irrelevant columns "
            "and features containing future information."
        )

        feature_mode = st.selectbox(
            "Feature Engineering",
            options=[
                "none",
                "banking",
                "banking_log"
            ],
            format_func=lambda value: {
                "none": "No additional features",
                "banking": "Banking features",
                "banking_log": "Banking features with log transformation"
            }[value]
        )

        if problem_type == "regression":

            objectives = ["RMSE", "MAE"]

        elif problem_type == "binary_classification":

            objectives = ["F1", "F2"]

        else:

            objectives = ["F1"]

        objective = st.selectbox(
            "Optimization Objective",
            objectives
        )

        positive_label = None

        if problem_type == "binary_classification":

            labels = df[target].dropna().unique().tolist()

            if len(labels) != 2:

                st.error(
                    "Binary classification requires "
                    "exactly two target classes."
                )

                return

            positive_label = st.selectbox(
                "Positive Class",
                options=labels,
                index=(
                    labels.index(1)
                    if 1 in labels
                    else len(labels) - 1
                )
            )

        max_budget = st.selectbox(
            "Maximum Configuration Budget",
            [1, 2, 4],
            format_func=lambda value: {
                1: "Quick Test - 1",
                2: "Lightweight - 2",
                4: "Standard - 4"
            }[value]
        )

        max_iterations = st.slider(
            "Maximum Optimization Iterations",
            min_value=1,
            max_value=3,
            value=1
        )

        remove_duplicates = st.checkbox(
            "Allow Removal of Duplicate Rows",
            value=False
        )

        explain_model = st.checkbox(
            "Generate SHAP Explainability",
            value=True
        )

        evaluate_test = st.checkbox(
            "Evaluate Final Held-Out Test Set",
            value=False
        )

        st.caption(
            "Enable final test evaluation only when "
            "you are ready to freeze your selected model."
        )

        submitted = st.form_submit_button(
            "Start Agentic AI Training",
            type="primary"
        )

    if submitted:

        selected_features = [
            column
            for column in feature_columns
            if column not in excluded_columns
        ]

        if not selected_features:

            st.error(
                "At least one feature must remain."
            )

            return

        if len(selected_features) > MAX_TRAINING_FEATURES:

            st.error(
                f"Select at most "
                f"{MAX_TRAINING_FEATURES} features."
            )

            return

        if df.duplicated().any() and not remove_duplicates:

            st.warning(
                "Duplicate rows detected. Review the data "
                "and allow duplicate removal before training."
            )

            return

        try:

            with st.spinner(
                "Agentic AI workflow is running. "
                "Training, optimization and evaluation..."
            ):

                result = run_agentic_workflow(
                    dataset=df,

                    target_column=target,

                    problem_type=problem_type,

                    excluded_columns=excluded_columns,

                    feature_mode=feature_mode,

                    positive_label=positive_label,

                    objective=objective,

                    remove_duplicates=remove_duplicates,

                    initial_budget=1,

                    max_budget=max_budget,

                    max_iterations=max_iterations,

                    evaluate_test=evaluate_test,

                    explain_model=explain_model,

                    generate_report=True
                )

                from tracking.automatic_tracking import track_supervised_result
                
                tracking_message = track_supervised_result('agentic', result)
                st.caption(tracking_message)

                if result["status"] != "completed":

                    raise RuntimeError(
                        "Training workflow did not complete."
                    )

                st.session_state["ml_last_run"] = (
                    create_result_summary(
                        result,
                        dataset_source,
                        config
                    )
                )

                del result

        except Exception as error:

            st.error(
                f"Training failed: {error}"
            )

    last_result = st.session_state.get(
        "ml_last_run"
    )

    if last_result is not None:

        st.caption(
            "Showing the most recent successful "
            "training run in this session."
        )

        show_training_results(last_result)
        