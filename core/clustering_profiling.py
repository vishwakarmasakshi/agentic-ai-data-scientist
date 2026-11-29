import numpy as np
import pandas as pd


def profile_clusters(X, labels):

    if not isinstance(X, pd.DataFrame):
        raise TypeError("Input must be a DataFrame")

    if X.empty:
        raise ValueError("Dataset is empty")

    if len(X) != len(labels):
        raise ValueError("Records and labels must match")

    if "Cluster" in X.columns:
        raise ValueError("Cluster column already exists")

    if isinstance(labels, pd.Series):
        if not labels.index.equals(X.index):
            raise ValueError("Label indexes do not match")

    labels = np.asarray(labels)

    if labels.ndim != 1 or pd.isna(labels).any():
        raise ValueError("Invalid cluster labels")

    df = X.copy()

    numerical_columns = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    df["Cluster"] = labels

    grouped = df.groupby("Cluster")

    cluster_summary = grouped.size().to_frame(
        name="Customers"
    )

    cluster_summary["Percentage"] = (
        cluster_summary["Customers"]
        / len(df) * 100
    )

    numerical_profile = {}

    for column in numerical_columns:

        numerical_profile[column] = grouped[column].agg(
            ["mean", "median", "std", "min", "max"]
        )

        numerical_profile[column]["Zero_Percentage"] = (
            grouped[column].apply(
                lambda x: (x.dropna() == 0).mean() * 100
            )
        )

    categorical_profile = {}

    for column in categorical_columns:

        categorical_profile[column] = (
            df.groupby("Cluster")[column]
            .value_counts(
                normalize=True,
                dropna=False
            )
            .mul(100)
            .rename("Percentage")
            .reset_index()
        )

    return {
        "cluster_summary": cluster_summary,
        "numerical_profile": numerical_profile,
        "categorical_profile": categorical_profile,
        "clustered_data": df
    }