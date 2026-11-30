import time
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold

from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from core.preprocessing import build_preprocessor
from core.feature_engineering import FeatureEngineer


def get_classification_models(n_classes):

    models = {
        "Dummy Classifier": (
            DummyClassifier(
                strategy="most_frequent"
            ),
            "tree"
        ),

        "Logistic Regression": (
            LogisticRegression(
                max_iter=1000,
                random_state=42
            ),
            "scaled"
        ),

        "Decision Tree": (
            DecisionTreeClassifier(
                random_state=42
            ),
            "tree"
        ),

        "Random Forest": (
            RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=1
            ),
            "tree"
        ),

        "XGBoost": (
            XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                eval_metric=(
                    "logloss" if n_classes == 2
                    else "mlogloss"
                ),
                random_state=42,
                n_jobs=1
            ),
            "tree"
        ),

        "SVM": (
            SVC(kernel="rbf", random_state=42),
            "scaled"
        )
    }

    return models


def calibrate_svm(pipeline, y, max_folds=5):
    _, counts = np.unique(y, return_counts=True)
    folds = min(max_folds, int(counts.min()))
    if folds < 2:
        raise ValueError("Insufficient examples per class for SVM calibration")
    return CalibratedClassifierCV(
        estimator=pipeline, method="sigmoid",
        cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=42),
        ensemble=False, n_jobs=1
    )


def evaluate_classifier(model, X, y, n_classes):

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)

    average = (
        "binary" if n_classes == 2
        else "macro"
    )

    accuracy = accuracy_score(
        y, predictions
    )

    precision = precision_score(
        y,
        predictions,
        average=average,
        zero_division=0
    )

    recall = recall_score(
        y,
        predictions,
        average=average,
        zero_division=0
    )

    f1 = f1_score(
        y,
        predictions,
        average=average,
        zero_division=0
    )

    if n_classes == 2:

        roc_auc = roc_auc_score(
            y,
            probabilities[:, 1]
        )

    else:

        roc_auc = roc_auc_score(
            y,
            probabilities,
            multi_class="ovr",
            average="macro"
        )

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": roc_auc,
        "Confusion_Matrix": confusion_matrix(
            y, predictions
        )
    }


def train_classification_models(
    X_train,
    y_train,
    X_val,
    y_val,
    feature_mode="none"
):

    label_encoder = LabelEncoder()

    y_train_encoded = (
        label_encoder.fit_transform(y_train)
    )

    y_val_encoded = (
        label_encoder.transform(y_val)
    )

    n_classes = len(label_encoder.classes_)

    if n_classes < 2:

        raise ValueError(
            "Classification requires at least two classes"
        )

    print("\nTarget Class Mapping:")

    for index, label in enumerate(
        label_encoder.classes_
    ):

        print(f"{label} -> {index}")

    if n_classes == 2:

        print(
            "Positive class:",
            label_encoder.classes_[1]
        )

    models = get_classification_models(n_classes)

    results = []

    trained_models = {}

    confusion_matrices = {}

    failed_models = {}

    for name, (estimator, family) in models.items():

        print("\n" + "=" * 50)
        print(f"Training: {name}")

        try:

            pipeline = Pipeline([

                (
                    "features",
                    FeatureEngineer(
                        mode=feature_mode
                    )
                ),

                (
                    "preprocessor",
                    build_preprocessor(
                        model_family=family
                    )
                ),

                (
                    "model",
                    estimator
                )

            ])

            if name == "SVM":
                pipeline = calibrate_svm(pipeline, y_train_encoded)

            start_time = time.perf_counter()

            pipeline.fit(
                X_train,
                y_train_encoded
            )

            training_time = (
                time.perf_counter() - start_time
            )

            metrics = evaluate_classifier(
                pipeline,
                X_val,
                y_val_encoded,
                n_classes
            )

            confusion_matrices[name] = (
                metrics.pop("Confusion_Matrix")
            )

            trained_models[name] = pipeline

            results.append({
                "Model": name,
                **metrics,
                "Training_Time": training_time
            })

            print(
                "Accuracy:",
                round(metrics["Accuracy"], 4)
            )

            print(
                "Precision:",
                round(metrics["Precision"], 4)
            )

            print(
                "Recall:",
                round(metrics["Recall"], 4)
            )

            print(
                "F1 Score:",
                round(metrics["F1"], 4)
            )

            print(
                "ROC-AUC:",
                round(metrics["ROC_AUC"], 4)
            )

            print(
                "Training Time:",
                round(training_time, 4),
                "seconds"
            )

        except Exception as error:

            failed_models[name] = str(error)

            print(f"Model failed: {error}")

    if not results:

        raise RuntimeError(
            "All classification models failed"
        )

    leaderboard = pd.DataFrame(results)

    leaderboard = leaderboard.sort_values(
        by=["F1", "ROC_AUC"],
        ascending=False
    ).reset_index(drop=True)

    candidates = leaderboard[
        leaderboard["Model"] != "Dummy Classifier"
    ]

    if candidates.empty:

        raise RuntimeError(
            "No machine learning candidate succeeded"
        )

    best_model_name = candidates.iloc[0]["Model"]

    return {
        "leaderboard": leaderboard,

        "trained_models": trained_models,

        "best_model_name": best_model_name,

        "best_model": trained_models[
            best_model_name
        ],

        "top_two_models": (
            candidates["Model"].head(2).tolist()
        ),

        "confusion_matrices": confusion_matrices,

        "label_encoder": label_encoder,

        "failed_models": failed_models
    }