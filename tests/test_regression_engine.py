import pandas as pd
import numpy as np

from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

from core.regression_engine import (
    train_regression_models
)


def test_regression_engine():

    X, y = make_regression(
        n_samples=300,
        n_features=6,
        n_informative=4,
        noise=10,
        random_state=42
    )

    X = pd.DataFrame(
        X,
        columns=[
            f"Feature_{i}"
            for i in range(6)
        ]
    )

    y = pd.Series(y)

    X_train, X_val, y_train, y_val = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )
    )

    result = train_regression_models(
        X_train,
        y_train,
        X_val,
        y_val
    )

    assert len(result["leaderboard"]) == 6

    assert not result["failed_models"]

    assert len(result["trained_models"]) == 6

    assert len(result["top_two_models"]) == 2

    assert (
        result["leaderboard"]["RMSE"] >= 0
    ).all()

    assert np.isfinite(
        result["leaderboard"][
            ["MAE", "MSE", "RMSE", "R2"]
        ].to_numpy()
    ).all()

    print("\n===== REGRESSION LEADERBOARD =====")

    print(
        result["leaderboard"]
        .round(4)
        .to_string(index=False)
    )

    print("\nBest Model:")
    print(result["best_model_name"])

    print("\nTop Two Models:")
    print(result["top_two_models"])

    print("\nAll regression engine tests passed!")


if __name__ == "__main__":

    test_regression_engine()