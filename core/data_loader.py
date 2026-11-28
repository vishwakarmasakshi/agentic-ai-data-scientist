import pandas as pd
from sqlalchemy import create_engine, URL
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
def load_mysql(host, username, password, database,
               table_name, port=3306):

    connection_url = URL.create(
        drivername="mysql+pymysql",
        username=username,
        password=password,
        host=host,
        port=port,
        database=database
    )

    engine = create_engine(connection_url)

    try:
        df = pd.read_sql_table(table_name, engine)
        return df

    finally:
        engine.dispose()
def load_data(source_type, **kwargs):

    source_type = source_type.strip().lower()

    if source_type == "csv":
        return load_csv(**kwargs)

    elif source_type == "excel":
        return load_excel(**kwargs)

    elif source_type == "mysql":
        return load_mysql(**kwargs)

    else:
        raise ValueError(
            f"Unsupported data source: {source_type}"
        )        