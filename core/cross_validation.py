import numpy as np
import pandas as pd

from sklearn.model_selection import (
    StratifiedKFold,
    KFold
)

from sklearn.metrics import (
    get_scorer,
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)


def evaluate_cross_validation(
    X,
    y,
    pipeline_factory,
    problem_type,
    n_splits=5
):

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a DataFrame")

    y = np.asarray(y)

    if y.ndim != 1 or len(X) != len(y):
        raise ValueError("Invalid target shape")

    if pd.isna(y).any():
        raise ValueError("Missing target values detected")

    if not 2 <= n_splits <= len(X):
        raise ValueError("Invalid number of folds")

    if problem_type in [
        "binary_classification",
        "multiclass_classification"
    ]:

        classes, counts = np.unique(
            y,
            return_counts=True
        )

        if len(classes) < 2:
            raise ValueError("At least two classes required")

        if counts.min() < n_splits:
            raise ValueError(
                "Insufficient samples in minority class"
            )

        if problem_type == "binary_classification":

            if not np.array_equal(classes, [0, 1]):
                raise ValueError(
                    "Binary target must be encoded as 0 and 1"
                )

            average = "binary"
            auc_metric = "roc_auc"

        else:

            if len(classes) < 3:
                raise ValueError(
                    "At least three classes required"
                )

            average = "macro"
            auc_metric = "roc_auc_ovr"

        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42
        )

        scorers = {
            "Accuracy": get_scorer("accuracy"),

            "Precision": make_scorer(
                precision_score,
                average=average,
                zero_division=0
            ),

            "Recall": make_scorer(
                recall_score,
                average=average,
                zero_division=0
            ),

            "F1": make_scorer(
                f1_score,
                average=average,
                zero_division=0
            ),

            "ROC_AUC": get_scorer(auc_metric)
        }

    elif problem_type == "regression":

        cv = KFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42
        )

        scorers = {
            "MAE": get_scorer(
                "neg_mean_absolute_error"
            ),

            "RMSE": get_scorer(
                "neg_root_mean_squared_error"
            ),

            "R2": get_scorer("r2")
        }

    else:

        raise ValueError("Unsupported problem type")

    fold_results = []

    for fold, (train_indices, val_indices) in enumerate(
        cv.split(X, y),
        start=1
    ):

        X_fold_train = X.iloc[train_indices]

        X_fold_val = X.iloc[val_indices]

        y_fold_train = y[train_indices]

        y_fold_val = y[val_indices]

        pipeline = pipeline_factory(y_fold_train)

        pipeline.fit(
            X_fold_train,
            y_fold_train
        )

        report = {"Fold": fold}

        for metric, scorer in scorers.items():

            score = scorer(
                pipeline,
                X_fold_val,
                y_fold_val
            )

            if metric in ["MAE", "RMSE"]:
                score = -score

            report[metric] = float(score)

        fold_results.append(report)

        print(f"Fold {fold}/{n_splits}:", report)

    fold_scores = pd.DataFrame(fold_results)

    summary = {}

    for metric in scorers:

        summary[f"Mean_{metric}"] = float(
            fold_scores[metric].mean()
        )

        summary[f"Std_{metric}"] = float(
            fold_scores[metric].std(ddof=0)
        )

    return {
        "fold_scores": fold_scores,
        "summary": summary,
        "n_splits": n_splits
    }