import time
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor

from core.preprocessing import build_preprocessor
from core.feature_engineering import FeatureEngineer
from core.cross_validation import evaluate_cross_validation


def generate_regression_configurations():

    configurations = [

        ("Dummy Regressor", {"strategy": "mean"}),

        ("Linear Regression", {}),

        ("Decision Tree", {"max_depth": None})
    ]

    for alpha in [0.1, 1.0, 10.0]:

        configurations.append(
            ("Ridge Regression", {"alpha": alpha})
        )

    for parameters in [

        {
            "n_estimators": 100,
            "max_depth": None,
            "min_samples_leaf": 1
        },

        {
            "n_estimators": 150,
            "max_depth": 5,
            "min_samples_leaf": 4
        },

        {
            "n_estimators": 200,
            "max_depth": 8,
            "min_samples_leaf": 5
        }

    ]:

        configurations.append(
            ("Random Forest", parameters)
        )

    for parameters in [

        {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1
        },

        {
            "n_estimators": 150,
            "max_depth": 2,
            "learning_rate": 0.05
        },

        {
            "n_estimators": 200,
            "max_depth": 3,
            "learning_rate": 0.03
        }

    ]:

        configurations.append(
            ("XGBoost", parameters)
        )

    return configurations


def build_regression_pipeline(
    model_name,
    parameters,
    feature_mode="none"
):

    model_family = "tree"

    if model_name == "Dummy Regressor":

        model = DummyRegressor(**parameters)

    elif model_name == "Linear Regression":

        model = LinearRegression(**parameters)

        model_family = "scaled"

    elif model_name == "Ridge Regression":

        model = Ridge(
            **parameters,
            solver="lsqr"
        )

        model_family = "scaled"

    elif model_name == "Decision Tree":

        model = DecisionTreeRegressor(
            **parameters,
            random_state=42
        )

    elif model_name == "Random Forest":

        model = RandomForestRegressor(
            **parameters,
            random_state=42,
            n_jobs=1
        )

    elif model_name == "XGBoost":

        model = XGBRegressor(
            **parameters,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=1
        )

    else:

        raise ValueError("Unsupported regression model")

    return Pipeline([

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


def optimize_regression(
    X,
    y,
    feature_mode="none",
    n_splits=5
):

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a DataFrame")

    y = np.asarray(y, dtype=float)

    if y.ndim != 1 or len(X) != len(y):
        raise ValueError("Invalid target shape")

    if not np.isfinite(y).all():
        raise ValueError("Invalid target values")

    if not 2 <= n_splits <= len(X) // 2:
        raise ValueError("Invalid number of folds")

    configurations = generate_regression_configurations()

    results = []
    failed_trials = {}

    total_trials = len(configurations)

    print("\nTotal Configurations:", total_trials)

    for trial, (model_name, parameters) in enumerate(
        configurations,
        start=1
    ):

        print("\n" + "=" * 60)

        print(f"Trial {trial}/{total_trials}")

        print("Model:", model_name)

        print("Parameters:", parameters)

        try:

            start_time = time.perf_counter()

            def factory(y_fold):

                return build_regression_pipeline(
                    model_name=model_name,
                    parameters=parameters,
                    feature_mode=feature_mode
                )

            report = evaluate_cross_validation(
                X=X,
                y=y,
                pipeline_factory=factory,
                problem_type="regression",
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

                **summary,

                "CV_Time": (
                    time.perf_counter() - start_time
                )

            })

            print(
                "Mean RMSE:",
                round(summary["Mean_RMSE"], 4)
            )

            print(
                "Mean R2:",
                round(summary["Mean_R2"], 4)
            )

        except Exception as error:

            failed_trials[trial] = str(error)

            print("Trial failed:", error)

    if not results:

        raise RuntimeError("All regression trials failed")

    leaderboard = pd.DataFrame(results)

    leaderboard = leaderboard.sort_values(

        by=[
            "Mean_RMSE",
            "Mean_MAE",
            "Std_RMSE",
            "Trial"
        ],

        ascending=True

    ).reset_index(drop=True)

    candidates = leaderboard[
        leaderboard["Model"] != "Dummy Regressor"
    ]

    if candidates.empty:

        raise RuntimeError(
            "No candidate regression model succeeded"
        )

    return {

        "leaderboard": leaderboard,

        "best_configuration": (
            candidates.iloc[0].to_dict()
        ),

        "best_by_model": (
            candidates
            .drop_duplicates(subset=["Model"])
            .reset_index(drop=True)
        ),

        "total_trials": total_trials,

        "successful_trials": len(results),

        "failed_trials": failed_trials

    }