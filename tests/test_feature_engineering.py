import pandas as pd
import numpy as np

from core.feature_engineering import FeatureEngineer


def test_feature_engineering():

    df = pd.DataFrame({
        "Balance": [100000, 90000, 50000],
        "NumOfProducts": [2, 3, 0],
        "EstimatedSalary": [50000, 30000, 0]
    })

    engineer = FeatureEngineer(mode="banking")

    result = engineer.fit_transform(df)

    assert result.shape == (3, 5)

    assert result.loc[0, "BalancePerProduct"] == 50000

    assert result.loc[1, "BalancePerProduct"] == 30000

    assert result.loc[0, "BalanceSalaryRatio"] == 2

    assert np.isnan(
        result.loc[2, "BalanceSalaryRatio"]
    )

    assert np.isnan(
        result.loc[2, "BalancePerProduct"]
    )

    assert df.shape == (3, 3)

    unchanged = FeatureEngineer(
        mode="none"
    ).fit_transform(df)

    assert unchanged.equals(df)

    print(result)

    print("\nFeature creation successful")
    print("Division by zero handled successfully")
    print("Original dataset unchanged")
    print("Generic mode verified")
    print("All feature engineering tests passed!")


if __name__ == "__main__":

    test_feature_engineering()