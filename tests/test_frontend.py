from io import BytesIO
from decimal import Decimal
from unittest.mock import MagicMock

import pandas as pd
import pytest

from pandas.testing import assert_frame_equal
from streamlit.testing.v1 import AppTest

from frontend import docker_mysql
from frontend.data_explorer import load_uploaded_dataset
from frontend.saved_predictions import validate_prediction_data


class UploadedFile(BytesIO):

    def __init__(self, content, name):

        super().__init__(content)

        self.name = name
        self.size = len(content)

        self.type = (
            "text/csv"
            if name.endswith(".csv")
            else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )


@pytest.fixture
def sample_data():

    return pd.DataFrame({
        "Age": [25, 35, 45],
        "Balance": [1000, 2000, 3000],
        "Exited": [0, 1, 0]
    })


def test_frontend_csv_upload(sample_data):

    content = sample_data.to_csv(
        index=False
    ).encode("utf-8")

    uploaded = UploadedFile(
        content,
        "customers.csv"
    )

    result = load_uploaded_dataset(uploaded)

    assert_frame_equal(
        result,
        sample_data,
        check_dtype=False
    )


def test_frontend_excel_upload(sample_data):

    buffer = BytesIO()

    sample_data.to_excel(
        buffer,
        index=False,
        engine="openpyxl"
    )

    uploaded = UploadedFile(
        buffer.getvalue(),
        "customers.xlsx"
    )

    result = load_uploaded_dataset(uploaded)

    assert_frame_equal(
        result,
        sample_data,
        check_dtype=False
    )


def test_prediction_missing_feature(sample_data):

    with pytest.raises(ValueError):

        validate_prediction_data(
            sample_data,
            ["Age", "CreditScore"]
        )


def test_prediction_empty_dataset(sample_data):

    with pytest.raises(ValueError):

        validate_prediction_data(
            sample_data.iloc[:0],
            ["Age", "Balance"]
        )


def test_prediction_duplicate_columns():

    df = pd.DataFrame(
        [[25, 35]],
        columns=["Age", "Age"]
    )

    with pytest.raises(ValueError):

        validate_prediction_data(
            df,
            ["Age"]
        )


@pytest.mark.parametrize(
    "module,function",
    [
        (
            "data_explorer",
            "show_data_explorer"
        ),
        (
            "ml_training",
            "show_ml_training"
        ),
        (
            "clustering_page",
            "show_clustering_page"
        ),
        (
            "saved_predictions",
            "show_saved_predictions"
        ),
        (
            "model_history",
            "show_model_history"
        )
    ]
)
def test_frontend_page_rendering(
    module,
    function,
    monkeypatch
):

    monkeypatch.delenv(
        "MYSQL_HOST",
        raising=False
    )

    script = (
        f"from frontend.{module} import {function}\n"
        f"{function}()\n"
    )

    app = AppTest.from_string(
        script,
        default_timeout=30
    )

    app.run()

    assert not app.exception


@pytest.fixture
def mysql_environment(monkeypatch):

    variables = {
        "MYSQL_HOST": "mysql",
        "MYSQL_PORT": "3306",
        "MYSQL_DATABASE": "agentic_ai_db",
        "MYSQL_USER": "agentic_reader",
        "MYSQL_PASSWORD": "synthetic_test_password"
    }

    for key, value in variables.items():

        monkeypatch.setenv(key, value)

    return variables


@pytest.fixture
def mock_database(
    monkeypatch,
    mysql_environment
):

    connection = MagicMock()

    cursor = connection.cursor.return_value

    cursor.__enter__.return_value = cursor

    cursor.description = [
        ("CustomerId",),
        ("Balance",),
        ("Exited",)
    ]

    cursor.fetchall.return_value = [
        (1001, Decimal("1500.50"), 0),
        (1002, Decimal("2500.75"), 1)
    ]

    connect = MagicMock(
        return_value=connection
    )

    monkeypatch.setattr(
        docker_mysql.pymysql,
        "connect",
        connect
    )

    return {
        "connection": connection,
        "cursor": cursor,
        "connect": connect
    }


def test_docker_mysql_loading(mock_database):

    df = docker_mysql.load_docker_banking_data()

    assert df.shape == (2, 3)

    assert df["CustomerId"].tolist() == [
        1001, 1002
    ]

    assert df["Balance"].tolist() == [
        1500.50, 2500.75
    ]

    assert df["Exited"].sum() == 1

    mock_database[
        "cursor"
    ].execute.assert_any_call(
        "START TRANSACTION READ ONLY"
    )

    kwargs = mock_database[
        "connect"
    ].call_args.kwargs

    assert kwargs["host"] == "mysql"
    assert kwargs["port"] == 3306
    assert kwargs["user"] == "agentic_reader"

    mock_database[
        "connection"
    ].rollback.assert_called_once()

    mock_database[
        "connection"
    ].close.assert_called_once()


def test_missing_mysql_configuration(
    monkeypatch,
    mysql_environment
):

    monkeypatch.delenv("MYSQL_PASSWORD")

    with pytest.raises(ValueError):

        docker_mysql.load_docker_banking_data()


def test_mysql_root_account_rejected(
    monkeypatch,
    mysql_environment
):

    monkeypatch.setenv("MYSQL_USER", "root")

    with pytest.raises(ValueError):

        docker_mysql.load_docker_banking_data()


def test_empty_mysql_dataset(mock_database):

    mock_database[
        "cursor"
    ].fetchall.return_value = []

    with pytest.raises(ValueError):

        docker_mysql.load_docker_banking_data()

    mock_database[
        "connection"
    ].close.assert_called_once()


def test_mysql_row_limit(
    monkeypatch,
    mock_database
):

    monkeypatch.setattr(
        docker_mysql,
        "MAX_ROWS",
        1
    )

    with pytest.raises(ValueError):

        docker_mysql.load_docker_banking_data()

    mock_database[
        "connection"
    ].close.assert_called_once()


def test_mysql_query_failure(mock_database):

    mock_database[
        "cursor"
    ].execute.side_effect = RuntimeError(
        "Synthetic database failure"
    )

    with pytest.raises(RuntimeError):

        docker_mysql.load_docker_banking_data()

    mock_database[
        "connection"
    ].rollback.assert_called_once()

    mock_database[
        "connection"
    ].close.assert_called_once()


def test_mysql_frontend_button(mock_database):

    script = """
import streamlit as st

from frontend.docker_mysql import (
    show_docker_mysql_source
)

def store_dataset(df, source):

    st.session_state["test_dataset"] = df
    st.session_state["test_source"] = source

show_docker_mysql_source(store_dataset)
"""

    app = AppTest.from_string(
        script,
        default_timeout=30
    )

    app.run()

    assert not app.exception

    app.button(
        key="load_docker_mysql_dataset"
    ).click().run()

    assert not app.exception

    assert len(app.success) == 1

    assert len(
        app.session_state["test_dataset"]
    ) == 2

