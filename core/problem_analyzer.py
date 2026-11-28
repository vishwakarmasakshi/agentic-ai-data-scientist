import pandas as pd


def identify_problem(df, target=None, objective="prediction"):

    if objective == "clustering":

        return {
            "problem_type": "clustering",
            "target_column": None,
            "reason": "User selected customer or data grouping"
        }

    if target is None:
        raise ValueError("Please select a target column")

    if target not in df.columns:
        raise ValueError(f"Target column not found: {target}")

    y = df[target].dropna()

    unique_count = y.nunique()

    if unique_count < 2:
        raise ValueError(
            "Target must contain at least two distinct values"
        )

    if unique_count == 2:

        problem_type = "binary_classification"
        reason = "Target contains two unique values"

    elif not pd.api.types.is_numeric_dtype(y):

        problem_type = "multiclass_classification"
        reason = "Target contains multiple categorical values"

    elif (
        pd.api.types.is_integer_dtype(y)
        and unique_count <= 10
    ):

        problem_type = "multiclass_classification"
        reason = "Target contains a small number of integer values"

    else:

        problem_type = "regression"
        reason = "Target contains numerical values"

    report = {
        "problem_type": problem_type,
        "target_column": target,
        "target_dtype": str(y.dtype),
        "unique_values": unique_count,
        "missing_target_values": int(
            df[target].isna().sum()
        ),
        "reason": reason
    }

    return report