import pandas as pd
import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class FeatureEngineer(TransformerMixin, BaseEstimator):

    def __init__(self, mode="none"):

        self.mode = mode

    def fit(self, X, y=None):

        if not isinstance(X, pd.DataFrame):
            raise TypeError("Input must be a DataFrame")

        if self.mode not in [
            "none",
            "banking",
            "banking_log"
        ]:
            raise ValueError("Invalid feature engineering mode")

        self.feature_names_in_ = np.array(
            X.columns,
            dtype=object
        )

        if self.mode in ["banking", "banking_log"]:

            required_columns = [
                "Balance",
                "NumOfProducts",
                "EstimatedSalary"
            ]

            missing_columns = [
                column
                for column in required_columns
                if column not in X.columns
            ]

            if missing_columns:

                raise ValueError(
                    f"Missing banking columns: {missing_columns}"
                )

            for column in [
                "BalancePerProduct",
                "BalanceSalaryRatio"
            ]:

                if column in X.columns:

                    raise ValueError(
                        f"Feature already exists: {column}"
                    )

        return self

    def safe_divide(self, numerator, denominator):

        numerator = pd.to_numeric(
            numerator,
            errors="coerce"
        )

        denominator = pd.to_numeric(
            denominator,
            errors="coerce"
        )

        denominator = denominator.where(
            denominator > 0,
            np.nan
        )

        result = numerator / denominator

        return result.replace(
            [np.inf, -np.inf],
            np.nan
        )

    def transform(self, X):

        check_is_fitted(self, "feature_names_in_")

        df = X.loc[:, self.feature_names_in_].copy()

        if self.mode in ["banking", "banking_log"]:

            df["BalancePerProduct"] = self.safe_divide(
                df["Balance"],
                df["NumOfProducts"]
            )

            df["BalanceSalaryRatio"] = self.safe_divide(
                df["Balance"],
                df["EstimatedSalary"]
            )

        if self.mode == "banking_log":

            ratio = df["BalanceSalaryRatio"]

            df["BalanceSalaryRatio"] = (
                np.sign(ratio) *
                np.log1p(np.abs(ratio))
            )

        return df

    def get_feature_names_out(self, input_features=None):

        check_is_fitted(self, "feature_names_in_")

        names = self.feature_names_in_.tolist()

        if self.mode in ["banking", "banking_log"]:

            names.extend([
                "BalancePerProduct",
                "BalanceSalaryRatio"
            ])

        return np.array(names, dtype=object)