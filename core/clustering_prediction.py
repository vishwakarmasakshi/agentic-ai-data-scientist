import numpy as np
import pandas as pd
import joblib

from pathlib import Path

from sklearn.utils.validation import check_is_fitted


def save_clustering_model(pipeline, file_path):

    check_is_fitted(pipeline)

    if not callable(getattr(pipeline, "predict", None)):
        raise ValueError(
            "This clustering model does not support prediction"
        )

    path = Path(file_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(pipeline, path)

    return path


def load_clustering_model(file_path):

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Model not found: {path}"
        )

    pipeline = joblib.load(path)

    check_is_fitted(pipeline)

    if not callable(getattr(pipeline, "predict", None)):
        raise ValueError(
            "Loaded model does not support prediction"
        )

    return pipeline


def predict_clusters(
    pipeline,
    X,
    batch_size=1000
):

    if not isinstance(X, pd.DataFrame):
        raise TypeError(
            "Input must be a DataFrame"
        )

    if X.empty:
        raise ValueError("Dataset is empty")

    if X.columns.duplicated().any():
        raise ValueError("Duplicate columns detected")

    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Invalid batch size")

    check_is_fitted(pipeline)

    if not callable(getattr(pipeline, "predict", None)):
        raise ValueError(
            "Model does not support new record prediction"
        )

    expected_columns = list(
        pipeline.feature_names_in_
    )

    missing_columns = [
        column
        for column in expected_columns
        if column not in X.columns
    ]

    extra_columns = [
        column
        for column in X.columns
        if column not in expected_columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing features: {missing_columns}"
        )

    if extra_columns:
        raise ValueError(
            f"Unexpected features: {extra_columns}"
        )

    X_ordered = X.loc[:, expected_columns]

    predictions = []

    for start in range(0, len(X_ordered), batch_size):

        batch = X_ordered.iloc[
            start:start + batch_size
        ]

        labels = pipeline.predict(batch)

        predictions.append(labels)

    return pd.Series(
        np.concatenate(predictions),
        index=X.index,
        name="Cluster"
    )