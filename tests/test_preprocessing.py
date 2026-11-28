import pandas as pd
import numpy as np

from sklearn.base import clone
from core.preprocessing import build_preprocessor


def test_preprocessing():

    train = pd.DataFrame({
        "Age": [20, 21, 22, 23, 100, None],
        "Balance": [1000, 2000, None, 4000, 5000, 6000],
        "Gender": ["Male", "Female", None,
                   "Male", "Female", "Male"]
    })

    val = pd.DataFrame({
        "Age": [None, 30],
        "Balance": [np.inf, 5000],
        "Gender": ["Unknown", "Female"]
    })

    preprocessor = clone(
        build_preprocessor()
    )

    X_train = preprocessor.fit_transform(train)

    X_val = preprocessor.transform(val)

    if hasattr(X_train, "toarray"):
        X_train = X_train.toarray()

    if hasattr(X_val, "toarray"):
        X_val = X_val.toarray()

    assert np.isfinite(X_train).all()
    assert np.isfinite(X_val).all()

    assert X_train.shape[1] == X_val.shape[1]

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)

    print("Missing values handled successfully")
    print("Infinite values handled successfully")
    print("Unknown categories handled successfully")
    print("All preprocessing tests passed!")


if __name__ == "__main__":
    test_preprocessing()