import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from core.supervised_prediction import (
    load_supervised_model,
    predict_supervised
)

from frontend.data_explorer import (
    load_uploaded_dataset
)


BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUTS_DIR = BASE_DIR / "outputs"

MAX_PREDICTION_ROWS = 10000


def find_saved_models():

    models = []

    for folder in ["agentic", "supervised"]:

        root = OUTPUTS_DIR / folder

        if not root.is_dir():
            continue

        for path in root.glob("run_*/model.joblib"):

            if (
                path.is_file()
                and path.resolve().is_relative_to(
                    root.resolve()
                )
            ):

                models.append(path)

    models.sort(
        key=lambda path: path.stat().st_mtime,
        reverse=True
    )

    return models


def validate_prediction_data(df, feature_columns):

    if df.empty:
        raise ValueError("Prediction dataset is empty")

    if df.columns.has_duplicates:
        raise ValueError("Duplicate column names")

    if len(df) > MAX_PREDICTION_ROWS:

        raise ValueError(
            f"Maximum prediction records: "
            f"{MAX_PREDICTION_ROWS:,}"
        )

    missing_columns = [
        column
        for column in feature_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required features: "
            f"{missing_columns}"
        )

    extra_columns = [
        column
        for column in df.columns
        if column not in feature_columns
    ]

    X = df.loc[:, feature_columns].copy()

    return X, extra_columns


def generate_predictions(bundle, df):

    feature_columns = list(
        bundle["feature_columns"]
    )

    X, extra_columns = validate_prediction_data(
        df,
        feature_columns
    )

    predictions = predict_supervised(
        bundle,
        X
    )

    if len(predictions) != len(df):

        raise ValueError(
            "Prediction count does not match input records"
        )

    predictions = predictions.reset_index(
        drop=True
    )

    return predictions, extra_columns


def show_model_information(bundle, model_path):

    configuration = bundle.get(
        "configuration", {}
    )

    model_name = configuration.get(
        "model",
        "Saved supervised model"
    )

    problem_type = bundle["problem_type"]

    feature_columns = list(
        bundle["feature_columns"]
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Selected Model",
        model_name
    )

    col2.metric(
        "Required Features",
        len(feature_columns)
    )

    col3.metric(
        "Problem Type",
        problem_type.replace("_", " ").title()
    )

    st.write(
        "Target Column:",
        bundle.get("target_column") or "Not recorded"
    )

    st.caption(
        f"Saved run: {model_path.parent.name}"
    )

    if problem_type in [
        "binary_classification",
        "multiclass_classification"
    ]:

        st.write(
            "Target Classes:",
            list(bundle["class_labels"])
        )

    if problem_type == "binary_classification":

        threshold = configuration.get(
            "threshold"
        )

        if threshold is not None:

            st.write(
                "Model Classification Threshold:",
                threshold
            )

    with st.expander("Required Input Features"):

        st.dataframe(
            pd.DataFrame({
                "Feature": feature_columns
            }),
            hide_index=True
        )

    template = pd.DataFrame(
        columns=feature_columns
    )

    st.download_button(
        "Download Input Dataset Template",
        data=template.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="prediction_template.csv",
        mime="text/csv"
    )


def show_prediction_results(predictions, problem_type):

    st.divider()

    st.subheader("Prediction Results")

    st.success(
        "Predictions generated successfully!"
    )

    st.metric(
        "Total Predictions",
        len(predictions)
    )

    if "Prediction" in predictions.columns:

        if problem_type in [
            "binary_classification",
            "multiclass_classification"
        ]:

            distribution = (
                predictions["Prediction"]
                .astype(str)
                .value_counts()
            )

            st.subheader(
                "Predicted Class Distribution"
            )

            st.bar_chart(distribution)

        elif problem_type == "regression":

            values = pd.to_numeric(
                predictions["Prediction"],
                errors="raise"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Minimum Prediction",
                f"{values.min():.4f}"
            )

            col2.metric(
                "Average Prediction",
                f"{values.mean():.4f}"
            )

            col3.metric(
                "Maximum Prediction",
                f"{values.max():.4f}"
            )

    st.dataframe(
        predictions.head(100),
        hide_index=True
    )

    st.caption(
        "Showing up to 100 predictions. "
        "The download contains all records."
    )

    st.download_button(
        "Download All Predictions",
        data=predictions.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="predictions.csv",
        mime="text/csv",
        key="saved_predictions_download"
    )

    st.info(
        "Predictions were generated using the existing "
        "trained model. No model retraining was performed."
    )


def show_saved_predictions():

    st.title("Saved-Model Predictions")

    st.write(
        "Make predictions on new records "
        "using previously trained models."
    )

    models = find_saved_models()

    if not models:

        st.warning(
            "No saved supervised models found. "
            "Train a model using Agentic ML first."
        )

        return

    model_path = st.selectbox(
        "Select Trained Model",
        options=models,
        format_func=lambda path: str(
            path.relative_to(OUTPUTS_DIR)
        )
    )

    try:

        bundle = load_supervised_model(
            model_path
        )

        show_model_information(
            bundle,
            model_path
        )

    except Exception as error:

        st.error(
            f"Unable to load model: {error}"
        )

        return

    st.divider()

    st.subheader("Upload New Prediction Dataset")

    st.caption(
        "Provide the original input features. "
        "The target column is not required."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV or Excel",
        type=["csv", "xlsx"],
        key="prediction_upload"
    )

    if uploaded_file is None:

        st.session_state.pop(
            "saved_prediction_result",
            None
        )

        return

    try:

        df = load_uploaded_dataset(
            uploaded_file
        )

        X, extra_columns = validate_prediction_data(
            df,
            list(bundle["feature_columns"])
        )

    except Exception as error:

        st.session_state.pop(
            "saved_prediction_result",
            None
        )

        st.error(str(error))

        return

    col1, col2 = st.columns(2)

    col1.metric("Input Records", len(X))

    col2.metric(
        "Input Features",
        len(X.columns)
    )

    if extra_columns:

        st.warning(
            "These additional columns will be ignored: "
            + ", ".join(
                map(str, extra_columns)
            )
        )

    st.subheader("Input Dataset Preview")

    st.dataframe(
        X.head(10),
        hide_index=True
    )

    fingerprint = (
        str(model_path.resolve()),
        model_path.stat().st_mtime_ns,
        hashlib.sha256(
            uploaded_file.getvalue()
        ).hexdigest()
    )

    previous = st.session_state.get(
        "saved_prediction_result"
    )

    if (
        previous is not None
        and previous["fingerprint"] != fingerprint
    ):

        st.session_state.pop(
            "saved_prediction_result",
            None
        )

    if st.button(
        "Generate Predictions",
        type="primary"
    ):

        st.session_state.pop(
            "saved_prediction_result",
            None
        )

        try:

            with st.spinner(
                "Generating model predictions..."
            ):

                predictions, ignored = (
                    generate_predictions(
                        bundle,
                        df
                    )
                )

            st.session_state[
                "saved_prediction_result"
            ] = {
                "fingerprint": fingerprint,

                "predictions": predictions,

                "problem_type":
                    bundle["problem_type"]
            }

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

    result = st.session_state.get(
        "saved_prediction_result"
    )

    if result is not None:

        show_prediction_results(
            result["predictions"],
            result["problem_type"]
        )