import pandas as pd
import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin

from sklearn.compose import (
    ColumnTransformer,
    make_column_selector
)

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    StandardScaler,
    RobustScaler,
    OneHotEncoder,
    FunctionTransformer
)


class AdaptiveNumericalTransformer(
    TransformerMixin, BaseEstimator
):

    def __init__(self, model_family="scaled"):
        self.model_family = model_family

    def clean_column(self, column):

        values = column.to_numpy(
            dtype=float,
            na_value=np.nan
        ).copy()

        values[~np.isfinite(values)] = np.nan

        return values.reshape(-1, 1)

    def fit(self, X, y=None):

        self.feature_names_in_ = np.array(
            X.columns, dtype=object
        )

        self.pipelines_ = {}
        self.decisions_ = {}

        for column in X.columns:

            values = self.clean_column(X[column])

            valid = values[np.isfinite(values)]

            steps = []

            scaler_name = "None"

            skewness = 0.0
            outlier_ratio = 0.0

            if len(valid) == 0:

                imputation = "constant"

            elif np.isin(valid, [0, 1]).all():

                imputation = "most_frequent"

            else:

                if len(valid) >= 3:

                    skewness = pd.Series(valid).skew()

                Q1, Q3 = np.percentile(valid, [25, 75])

                IQR = Q3 - Q1

                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR

                outlier_ratio = np.mean(
                    (valid < lower) |
                    (valid > upper)
                )

                if (
                    abs(skewness) > 1
                    or outlier_ratio > 0.01
                ):

                    imputation = "median"

                    if self.model_family == "scaled":
                        scaler_name = "RobustScaler"

                else:

                    imputation = "mean"

                    if self.model_family == "scaled":
                        scaler_name = "StandardScaler"

            if imputation == "constant":

                imputer = SimpleImputer(
                    strategy="constant",
                    fill_value=0,
                    keep_empty_features=True
                )

            else:

                imputer = SimpleImputer(
                    strategy=imputation,
                    keep_empty_features=True
                )

            steps.append(("imputer", imputer))

            if scaler_name == "RobustScaler":

                steps.append(
                    ("scaler", RobustScaler())
                )

            elif scaler_name == "StandardScaler":

                steps.append(
                    ("scaler", StandardScaler())
                )

            pipeline = Pipeline(steps)

            pipeline.fit(values)

            self.pipelines_[column] = pipeline

            self.decisions_[column] = {
                "imputation": imputation,
                "scaler": scaler_name,
                "skewness": round(float(skewness), 4),
                "outlier_percentage": round(
                    float(outlier_ratio) * 100, 2
                )
            }

        return self

    def transform(self, X):

        transformed_columns = []

        for column in self.feature_names_in_:

            values = self.clean_column(X[column])

            transformed = self.pipelines_[
                column
            ].transform(values)

            transformed_columns.append(transformed)

        return np.hstack(transformed_columns)

    def get_feature_names_out(
        self, input_features=None
    ):

        return self.feature_names_in_


def clean_categorical(X):

    return (
        X.astype("string")
        .fillna("__MISSING__")
        .astype(object)
    )


def build_preprocessor(model_family="scaled"):

    if model_family not in ["scaled", "tree"]:

        raise ValueError("Unsupported model family")

    numerical_pipeline = AdaptiveNumericalTransformer(
        model_family=model_family
    )

    categorical_pipeline = Pipeline([

        (
            "cleaner",
            FunctionTransformer(
                clean_categorical,
                feature_names_out="one-to-one"
            )
        ),

        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                max_categories=30
            )
        )

    ])

    preprocessor = ColumnTransformer(

        transformers=[

            (
                "num",
                numerical_pipeline,
                make_column_selector(
                    dtype_include=np.number
                )
            ),

            (
                "cat",
                categorical_pipeline,
                make_column_selector(
                    dtype_exclude=np.number
                )
            )

        ],

        remainder="drop"

    )

    return preprocessor