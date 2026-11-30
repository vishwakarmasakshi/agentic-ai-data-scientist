import pandas as pd
import numpy as np


def perform_eda(df):

    numerical = df.select_dtypes(
        include="number"
    ).replace([np.inf, -np.inf], np.nan)

    categorical = df.select_dtypes(
        include=["object", "string", "category", "bool"]
    )

    if not numerical.empty:

        statistics = numerical.describe().T

        skewness = numerical.skew()

        if numerical.shape[1] <= 50:
            correlation = numerical.corr()
        else:
            correlation = None

    else:
        statistics = pd.DataFrame()
        skewness = pd.Series(dtype=float)
        correlation = pd.DataFrame()

    outlier_report = {}

    for column in numerical.columns:

        if numerical[column].nunique() <= 2:
            continue

        Q1 = numerical[column].quantile(0.25)
        Q3 = numerical[column].quantile(0.75)

        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = numerical[column][
            (numerical[column] < lower_bound) |
            (numerical[column] > upper_bound)
        ]

        outlier_report[column] = {
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "outlier_count": len(outliers),
            "outlier_percentage": round(
                len(outliers) / len(df) * 100, 2
            )
        }

    category_report = {}

    for column in categorical.columns:

        category_report[column] = (
            df[column]
            .value_counts(dropna=False)
            .head(10)
        )

    report = {
        "statistics": statistics,
        "correlation": correlation,
        "skewness": skewness,
        "outliers": pd.DataFrame(outlier_report).T,
        "category_frequency": category_report
    }

    return report