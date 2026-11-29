import time
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from core.preprocessing import build_preprocessor
from core.feature_engineering import FeatureEngineer
from core.cross_validation import evaluate_cross_validation


def generate_configurations():

    configurations = []

    random_forest_parameters = [

        {
            "n_estimators": 100,
            "max_depth": None,
            "min_samples_leaf": 1
        },

        {
            "n_estimators": 150,
            "max_depth": 8,
            "min_samples_leaf": 2
        },

        {
            "n_estimators": 150,
            "max_depth": 12,
            "min_samples_leaf": 4
        },

        {
            "n_estimators": 200,
            "max_depth": None,
            "min_samples_leaf": 5
        }
    ]

    xgboost_parameters = [

        {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1
        },

        {
            "n_estimators": 150,
            "max_depth": 3,
            "learning_rate": 0.05
        },

        {
            "n_estimators": 200,
            "max_depth": 4,
            "learning_rate": 0.05
        },

        {
            "n_estimators": 150,
            "max_depth": 5,
            "learning_rate": 0.1
        }
    ]

    for parameters in random_forest_parameters:

        for weighting in ["none", "balanced"]:

            configurations.append(
                (
                    "Random Forest",
                    parameters.copy(),
                    weighting
                )
            )

    for parameters in xgboost_parameters:

        for weighting in ["none", "balanced"]:

            configurations.append(
                (
                    "XGBoost",
                    parameters.copy(),
                    weighting
                )
            )

    return configurations


def build_classification_pipeline(
    model_name,
    parameters,
    weighting,
    y_train,
    feature_mode="none"
):

    y_train = np.asarray(y_train)

    if weighting not in ["none", "balanced"]:
        raise ValueError("Unsupported weighting mode")

    if not np.array_equal(
        np.unique(y_train), [0, 1]
    ):
        raise ValueError("Expected binary target encoded as 0 and 1")

    if model_name == "Random Forest":

        model = RandomForestClassifier(
            **parameters,
            class_weight=(
                "balanced"
                if weighting == "balanced"
                else None
            ),
            random_state=42,
            n_jobs=1
        )

    elif model_name == "XGBoost":

        negative = np.sum(y_train == 0)

        positive = np.sum(y_train == 1)

        positive_weight = (
            negative / positive
            if weighting == "balanced"
            else 1.0
        )

        model = XGBClassifier(
            **parameters,
            scale_pos_weight=positive_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1
        )

    else:

        raise ValueError("Unsupported model")

    return Pipeline([

        (
            "features",
            FeatureEngineer(mode=feature_mode)
        ),

        (
            "preprocessor",
            build_preprocessor(model_family="tree")
        ),

        ("model", model)

    ])


def optimize_classification(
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

    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError(
            "Binary target must be encoded as 0 and 1"
        )

    configurations = generate_configurations()

    results = []

    failed_trials = {}

    total_trials = len(configurations)

    print("\nTotal Configurations:", total_trials)

    for trial, configuration in enumerate(
        configurations,
        start=1
    ):

        model_name, parameters, weighting = configuration

        print("\n" + "=" * 60)

        print(f"Trial {trial}/{total_trials}")

        print("Model:", model_name)

        print("Parameters:", parameters)

        print("Weighting:", weighting)

        try:

            start_time = time.perf_counter()

            def factory(y_fold):

                return build_classification_pipeline(
                    model_name=model_name,
                    parameters=parameters,
                    weighting=weighting,
                    y_train=y_fold,
                    feature_mode=feature_mode
                )

            report = evaluate_cross_validation(
                X=X,
                y=y,
                pipeline_factory=factory,
                problem_type="binary_classification",
                n_splits=n_splits
            )

            elapsed_time = (
                time.perf_counter() - start_time
            )

            summary = report["summary"]

            if not np.isfinite(
                list(summary.values())
            ).all():
                raise ValueError("Non-finite evaluation scores")

            results.append({

                "Trial": trial,

                "Model": model_name,

                "Parameters": parameters.copy(),

                "Weighting": weighting,

                **summary,

                "CV_Time": elapsed_time

            })

            print(
                "Mean F1:",
                round(summary["Mean_F1"], 4)
            )

            print(
                "Mean ROC-AUC:",
                round(summary["Mean_ROC_AUC"], 4)
            )

        except Exception as error:

            failed_trials[trial] = str(error)

            print("Trial failed:", error)

    if not results:

        raise RuntimeError(
            f"All configurations failed: {failed_trials}"
        )

    leaderboard = pd.DataFrame(results)

    leaderboard = leaderboard.sort_values(

        by=[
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

    best_configuration = (
        leaderboard.iloc[0].to_dict()
    )

    best_by_model = (
        leaderboard
        .drop_duplicates(subset=["Model"])
        .reset_index(drop=True)
    )

    return {

        "leaderboard": leaderboard,

        "best_configuration": best_configuration,

        "best_by_model": best_by_model,

        "total_trials": total_trials,

        "successful_trials": len(results),

        "failed_trials": failed_trials

    }