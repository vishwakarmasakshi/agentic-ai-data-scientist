import pandas as pd
import numpy as np
import psutil


def validate_data(df):

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame")

    if df.empty:
        raise ValueError("Dataset is empty")

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names detected")

    rows, columns = df.shape

    missing_values = df.isnull().sum()

    missing_percentage = (
        missing_values / rows * 100
    ).round(2)

    duplicate_rows = int(df.duplicated().sum())

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    unique_values = df.nunique()

    constant_columns = unique_values[
        unique_values == 1
    ].index.tolist()

    empty_columns = missing_values[
        missing_values == rows
    ].index.tolist()

    infinite_values = int(
        df[numerical_columns]
        .isin([np.inf, -np.inf])
        .sum()
        .sum()
    )

    memory_mb = df.memory_usage(
        deep=True
    ).sum() / (1024 ** 2)

    available_ram = (
        psutil.virtual_memory().available
        / (1024 ** 3)
    )

    report = {
        "rows": rows,
        "columns": columns,
        "missing_values": missing_values,
        "missing_percentage": missing_percentage,
        "total_missing": int(missing_values.sum()),
        "duplicate_rows": duplicate_rows,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "data_types": df.dtypes.astype(str),
        "unique_values": unique_values,
        "constant_columns": constant_columns,
        "empty_columns": empty_columns,
        "infinite_values": infinite_values,
        "memory_mb": round(memory_mb, 2),
        "available_ram_gb": round(available_ram, 2)
    }

    return report