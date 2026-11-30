import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    r2_score
)


def evaluate_final_classification(
    model,
    X_test,
    y_test,
    problem_type,
    threshold=0.5
):

    y_test = np.asarray(y_test)

    probabilities = model.predict_proba(X_test)

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid prediction probabilities")

    if problem_type == "binary_classification":

        if not np.array_equal(model.classes_, [0, 1]):
            raise ValueError("Expected binary classes 0 and 1")

        if not 0 <= threshold <= 1:
            raise ValueError("Invalid threshold")

        positive_probabilities = probabilities[:, 1]

        predictions = (
            positive_probabilities >= threshold
        ).astype(int)

        average = "binary"

        auc = roc_auc_score(
            y_test,
            positive_probabilities
        )

        ap = average_precision_score(
            y_test,
            positive_probabilities
        )

    elif problem_type == "multiclass_classification":

        predictions = model.predict(X_test)

        average = "macro"

        auc = roc_auc_score(
            y_test,
            probabilities,
            multi_class="ovr",
            average="macro",
            labels=model.classes_
        )

        ap = None

    else:

        raise ValueError("Unsupported classification type")

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=model.classes_
    )

    report = {

        "Test_Samples": int(len(y_test)),

        "Accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "Precision": float(
            precision_score(
                y_test,
                predictions,
                average=average,
                zero_division=0
            )
        ),

        "Recall": float(
            recall_score(
                y_test,
                predictions,
                average=average,
                zero_division=0
            )
        ),

        "F1": float(
            f1_score(
                y_test,
                predictions,
                average=average,
                zero_division=0
            )
        ),

        "ROC_AUC": float(auc),

        "Confusion_Matrix": matrix.tolist(),

        "Classification_Report": classification_report(
            y_test,
            predictions,
            labels=model.classes_,
            output_dict=True,
            zero_division=0
        )

    }

    if problem_type == "binary_classification":

        tn, fp, fn, tp = matrix.ravel()

        report.update({

            "Threshold": float(threshold),

            "Average_Precision": float(ap),

            "True_Negatives": int(tn),

            "False_Positives": int(fp),

            "False_Negatives": int(fn),

            "True_Positives": int(tp)

        })

    return report


def evaluate_final_regression(
    model,
    X_test,
    y_test
):

    y_test = np.asarray(
        y_test,
        dtype=float
    )

    predictions = model.predict(X_test)

    if not np.isfinite(predictions).all():
        raise ValueError("Invalid regression predictions")

    return {

        "Test_Samples": int(len(y_test)),

        "MAE": float(
            mean_absolute_error(
                y_test, predictions
            )
        ),

        "MSE": float(
            mean_squared_error(
                y_test, predictions
            )
        ),

        "RMSE": float(
            root_mean_squared_error(
                y_test, predictions
            )
        ),

        "R2": float(
            r2_score(
                y_test, predictions
            )
        )

    }