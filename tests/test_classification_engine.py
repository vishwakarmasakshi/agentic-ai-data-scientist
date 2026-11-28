import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from core.classification_engine import (
    train_classification_models
)


def test_classification_engine():

    X, y = make_classification(
        n_samples=300,
        n_features=6,
        n_informative=4,
        random_state=42
    )

    X = pd.DataFrame(
        X,
        columns=[
            f"Feature_{i}"
            for i in range(6)
        ]
    )

    y = pd.Series(y).map({
        0: "Stayed",
        1: "Left"
    })

    X_train, X_val, y_train, y_val = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )
    )

    result = train_classification_models(
        X_train,
        y_train,
        X_val,
        y_val
    )

    assert len(result["leaderboard"]) == 6

    assert not result["failed_models"]

    assert len(result["trained_models"]) == 6

    assert len(result["top_two_models"]) == 2

    assert result["leaderboard"]["F1"].between(
        0, 1
    ).all()

    assert result["leaderboard"]["ROC_AUC"].between(
        0, 1
    ).all()

    print("\nAll classification engine tests passed!")


if __name__ == "__main__":

    test_classification_engine()