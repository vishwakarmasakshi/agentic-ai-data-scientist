import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split


def split_dataset(df, target, problem_type,
                  excluded_columns=None):

    supported_problems = [
        "binary_classification",
        "multiclass_classification",
        "regression"
    ]

    if problem_type not in supported_problems:
        raise ValueError("Unsupported problem type")

    if target not in df.columns:
        raise ValueError("Target column not found")

    if excluded_columns is None:
        excluded_columns = []

    if target in excluded_columns:
        raise ValueError("Cannot exclude target column")

    clean_df = df.dropna(
        subset=[target]
    ).reset_index(drop=True)

    if clean_df.empty:
        raise ValueError("No valid target values")

    if clean_df.duplicated().any():
        raise ValueError(
            "Review duplicate records before splitting"
        )

    X = clean_df.drop(
        columns=[target] + excluded_columns
    )

    y = clean_df[target]

    if X.shape[1] == 0:
        raise ValueError("No input features available")

    classification = problem_type in [
        "binary_classification",
        "multiclass_classification"
    ]

    if pd.api.types.is_numeric_dtype(y):

        if not np.isfinite(
            y.to_numpy(dtype=float)
        ).all():
            raise ValueError(
                "Target contains infinite values"
            )

    if classification:

        n_classes = y.nunique()

        if (
            problem_type == "binary_classification"
            and n_classes != 2
        ):
            raise ValueError(
                "Binary classification requires two classes"
            )

        if (
            problem_type == "multiclass_classification"
            and n_classes < 3
        ):
            raise ValueError(
                "Multiclass classification requires at least three classes"
            )

    elif not pd.api.types.is_numeric_dtype(y):

        raise ValueError(
            "Regression requires a numerical target"
        )

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y if classification else None
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp if classification else None
    )

    if classification:

        for subset in [y_train, y_val, y_test]:

            if subset.nunique() != n_classes:

                raise ValueError(
                    "Insufficient samples for each class"
                )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "excluded_columns": excluded_columns,
        "dropped_target_rows": len(df) - len(clean_df)
    }