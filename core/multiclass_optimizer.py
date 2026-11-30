import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV

from xgboost import XGBClassifier

from core.preprocessing import build_preprocessor
from core.feature_engineering import FeatureEngineer
from core.cross_validation import evaluate_cross_validation
from core.feature_selection import add_feature_selection


def generate_multiclass_configurations():

    return [

        (
            "Logistic Regression",
            {"C": 1.0}
        ),

        (
            "Logistic Regression",
            {"C": 10.0}
        ),

        (
            "Random Forest",
            {
                "n_estimators": 100,
                "max_depth": None
            }
        ),

        (
            "Random Forest",
            {
                "n_estimators": 150,
                "max_depth": 5
            }
        ),

        (
            "XGBoost",
            {
                "n_estimators": 100,
                "max_depth": 6,
                "learning_rate": 0.1
            }
        ),

        (
            "XGBoost",
            {
                "n_estimators": 150,
                "max_depth": 3,
                "learning_rate": 0.05
            }
        ),

        (
            "SVM",
            {
                "C": 1.0,
                "kernel": "rbf"
            }
        ),

        (
            "SVM",
            {
                "C": 10.0,
                "kernel": "rbf"
            }
        )
    ]


def build_multiclass_pipeline(
    model_name,
    parameters,
    feature_mode="none",
    percentile=100
):

    model_family = "tree"

    if model_name == "Logistic Regression":

        model = LogisticRegression(
            **parameters,
            max_iter=1000,
            random_state=42
        )

        model_family = "scaled"

    elif model_name == "Random Forest":

        model = RandomForestClassifier(
            **parameters,
            random_state=42,
            n_jobs=1
        )

    elif model_name == "XGBoost":

        model = XGBClassifier(
            **parameters,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=1
        )

    elif model_name == "SVM":

        model = SVC(
            **parameters,
            random_state=42
        )

        model_family = "scaled"

    else:

        raise ValueError("Unsupported model")

    pipeline = Pipeline([

        (
            "features",
            FeatureEngineer(mode=feature_mode)
        ),

        (
            "preprocessor",
            build_preprocessor(
                model_family=model_family
            )
        ),

        ("model", model)

    ])

    pipeline = add_feature_selection(
        pipeline=pipeline,
        problem_type="multiclass_classification",
        percentile=percentile
    )

    if model_name == "SVM":

        pipeline = CalibratedClassifierCV(
            estimator=pipeline,
            method="sigmoid",
            cv=3,
            ensemble=False
        )

    return pipeline


def optimize_multiclass(
    X,
    y,
    feature_mode="none",
    n_splits=5
):

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a DataFrame")

    y = np.asarray(y)

    if y.ndim != 1 or len(X) != len(y):
        raise ValueError("Invalid target shape")

    if pd.isna(y).any():
        raise ValueError("Missing target values")

    encoder = LabelEncoder()

    y_encoded = encoder.fit_transform(y)

    if len(encoder.classes_) < 3:

        raise ValueError(
            "At least three classes are required"
        )

    configurations = generate_multiclass_configurations()

    results = []

    failed_trials = {}

    for trial, (model_name, parameters) in enumerate(
        configurations,
        start=1
    ):

        print("\n" + "=" * 60)

        print(f"Trial {trial}/{len(configurations)}")

        print("Model:", model_name)

        print("Parameters:", parameters)

        try:

            def factory(y_fold):

                return build_multiclass_pipeline(
                    model_name=model_name,
                    parameters=parameters,
                    feature_mode=feature_mode
                )

            report = evaluate_cross_validation(
                X=X,
                y=y_encoded,
                pipeline_factory=factory,
                problem_type="multiclass_classification",
                n_splits=n_splits
            )

            summary = report["summary"]

            if not np.isfinite(
                list(summary.values())
            ).all():

                raise ValueError("Non-finite scores")

            results.append({

                "Trial": trial,

                "Model": model_name,

                "Parameters": parameters.copy(),

                **summary

            })

            print(
                "Mean Macro F1:",
                round(summary["Mean_F1"], 4)
            )

        except Exception as error:

            failed_trials[trial] = str(error)

            print("Trial failed:", error)

    if not results:

        raise RuntimeError(
            f"All multiclass trials failed: {failed_trials}"
        )

    leaderboard = pd.DataFrame(results)

    leaderboard = leaderboard.sort_values(

        [
            "Mean_F1",
            "Mean_ROC_AUC",
            "Std_F1",
            "Trial"
        ],

        ascending=[
            False,
            False,
            True,
            True
        ]

    ).reset_index(drop=True)

    return {

        "leaderboard": leaderboard,

        "best_configuration": (
            leaderboard.iloc[0].to_dict()
        ),

        "best_by_model": (
            leaderboard
            .drop_duplicates(subset=["Model"])
            .reset_index(drop=True)
        ),

        "label_encoder": encoder,

        "total_trials": len(configurations),

        "successful_trials": len(results),

        "failed_trials": failed_trials

    }