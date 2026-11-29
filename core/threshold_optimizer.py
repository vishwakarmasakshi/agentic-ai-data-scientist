import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


def optimize_threshold(
    y_true,
    probabilities,
    thresholds=None
):

    y_true = np.asarray(y_true)

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    if y_true.ndim != 1 or probabilities.ndim != 1:
        raise ValueError("Expected one-dimensional arrays")

    if len(y_true) != len(probabilities):
        raise ValueError("Length mismatch")

    if not np.array_equal(
        np.unique(y_true), [0, 1]
    ):
        raise ValueError("Expected binary target: 0 and 1")

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probability values")

    if np.any(
        (probabilities < 0) |
        (probabilities > 1)
    ):
        raise ValueError("Probabilities must be between 0 and 1")

    if thresholds is None:

        thresholds = np.round(
            np.arange(0.10, 0.901, 0.025),
            3
        )

    thresholds = np.asarray(
        thresholds,
        dtype=float
    )

    if thresholds.ndim != 1 or len(thresholds) == 0:
        raise ValueError("Invalid thresholds")

    if not np.isfinite(thresholds).all():
        raise ValueError("Non-finite thresholds")

    if np.any(
        (thresholds < 0) |
        (thresholds > 1)
    ):
        raise ValueError("Thresholds must be between 0 and 1")

    thresholds = np.unique(
        np.append(thresholds, 0.5)
    )

    roc_auc = roc_auc_score(
        y_true,
        probabilities
    )

    average_precision = average_precision_score(
        y_true,
        probabilities
    )

    results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        ).ravel()

        results.append({

            "Threshold": float(threshold),

            "Accuracy": accuracy_score(
                y_true, predictions
            ),

            "Precision": precision_score(
                y_true,
                predictions,
                zero_division=0
            ),

            "Recall": recall_score(
                y_true,
                predictions,
                zero_division=0
            ),

            "F1": f1_score(
                y_true,
                predictions,
                zero_division=0
            ),

            "ROC_AUC": roc_auc,

            "Average_Precision": average_precision,

            "TN": int(tn),

            "FP": int(fp),

            "FN": int(fn),

            "TP": int(tp)

        })

    leaderboard = pd.DataFrame(results)

    leaderboard = leaderboard.sort_values(

        by=[
            "F1",
            "Precision",
            "Recall",
            "Threshold"
        ],

        ascending=[
            False,
            False,
            False,
            False
        ]

    ).reset_index(drop=True)

    best_result = leaderboard.iloc[0].to_dict()

    default_result = leaderboard[
        leaderboard["Threshold"] == 0.5
    ].iloc[0].to_dict()

    return {

        "leaderboard": leaderboard,

        "best_threshold": best_result["Threshold"],

        "best_result": best_result,

        "default_result": default_result,

        "f1_improvement": (
            best_result["F1"] -
            default_result["F1"]
        )

    }