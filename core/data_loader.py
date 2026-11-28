import pandas as pd
from pathlib import Path


def load_csv(file_path):

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    if path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are supported")

    df = pd.read_csv(path)

    return df


def load_excel(file_path, sheet_name=0):

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    if path.suffix.lower() != ".xlsx":
        raise ValueError("Only XLSX files are supported")

    df = pd.read_excel(
        path,
        sheet_name=sheet_name,
        engine="openpyxl"
    )

    return df