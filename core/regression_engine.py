import time
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from core.preprocessing import build_preprocessor
from core.feature_engineering import FeatureEngineer


def get_regression_models():

    models = {

        "Dummy Regressor": (
            DummyRegressor(strategy="mean"),
            "tree"
        ),

        "Linear Regression": (
            LinearRegression(),
            "scaled"
        ),

        "Ridge Regression": (
            Ridge(alpha=1.0, solver="lsqr"),
            "scaled"
        ),

        "Decision Tree": (
            DecisionTreeRegressor(
                random_state=42
            ),
            "tree"
        ),

        "Random Forest": (
            RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=1
            ),
            "tree"
        ),

        "XGBoost": (
            XGBRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                objective="reg:squarederror",
                random_state=42,
                n_jobs=1
            ),
            "tree"
        )

    }

    return models


def evaluate_regressor(model, X, y):

    predictions = model.predict(X)

    mae = mean_absolute_error(
        y, predictions
    )

    mse = mean_squared_error(
        y, predictions
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y, predictions
    )

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }


def train_regression_models(
    X_train,
    y_train,
    X_val,
    y_val,
    feature_mode="none"
):

    models = get_regression_models()

    results = []

    trained_models = {}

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

            start_time = time.perf_counter()

            pipeline.fit(
                X_train,
                y_train
            )

            training_time = (
                time.perf_counter() - start_time
            )

            metrics = evaluate_regressor(
                pipeline,
                X_val,
                y_val
            )

            trained_models[name] = pipeline

            results.append({
                "Model": name,
                **metrics,
                "Training_Time": training_time
            })

            for metric, value in metrics.items():

                print(
                    f"{metric}: {value:.4f}"
                )

            print(
                f"Training Time: {training_time:.4f} seconds"
            )

        except Exception as error:

            failed_models[name] = str(error)

            print(f"Model failed: {error}")

    if not results:

        raise RuntimeError(
            "All regression models failed"
        )

    leaderboard = pd.DataFrame(results)

    leaderboard = leaderboard.sort_values(
        by=["RMSE", "MAE"],
        ascending=True
    ).reset_index(drop=True)

    candidates = leaderboard[
        leaderboard["Model"] != "Dummy Regressor"
    ]

    if candidates.empty:

        raise RuntimeError(
            "No regression candidate succeeded"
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

        "failed_models": failed_models

    }