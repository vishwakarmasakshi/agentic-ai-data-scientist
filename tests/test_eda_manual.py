import pandas as pd
from core.eda import perform_eda



def test_eda_manual():
    df = pd.DataFrame({
        "Age": [20, 25, 30, 35, 40, 45, 100],
        "Country": [
            "India", "India", "France",
            "France", "Spain", "India", "Spain"
        ]
    })

    report = perform_eda(df)

    print("Statistics:")
    print(report["statistics"])

    print("\nOutliers:")
    print(report["outliers"])

    print("\nCategory Frequency:")
    print(report["category_frequency"])

    assert report["outliers"].loc["Age", "outlier_count"] == 1

    print("\nEDA test passed!")
