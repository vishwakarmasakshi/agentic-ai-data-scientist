import pandas as pd
import pytest

from unittest.mock import Mock
from pandas.testing import assert_frame_equal

from core import data_loader
from core.data_validator import validate_data


@pytest.fixture
def sample_dataframe():

    return pd.DataFrame({
        "Age": [25, 35, 45],
        "Balance": [1000.0, 2000.0, 3000.0],
        "Exited": [0, 1, 0]
    })


def test_load_csv(tmp_path, sample_dataframe):

    path = tmp_path / "customers.csv"

    sample_dataframe.to_csv(path, index=False)

    result = data_loader.load_csv(path)

    assert_frame_equal(result, sample_dataframe)


def test_load_excel(tmp_path, sample_dataframe):

    path = tmp_path / "customers.xlsx"

    sample_dataframe.to_excel(path, index=False)

    result = data_loader.load_excel(path)

    assert_frame_equal(
        result,
        sample_dataframe,
        check_dtype=False
    )


def test_excel_sheet_selection(
    tmp_path,
    sample_dataframe
):

    path = tmp_path / "customers.xlsx"

    with pd.ExcelWriter(path) as writer:

        pd.DataFrame({"Empty": [0]}).to_excel(
            writer,
            sheet_name="Other",
            index=False
        )

        sample_dataframe.to_excel(
            writer,
            sheet_name="Customers",
            index=False
        )

    result = data_loader.load_excel(
        path,
        sheet_name="Customers"
    )

    assert_frame_equal(
        result,
        sample_dataframe,
        check_dtype=False
    )


@pytest.mark.parametrize(
    "loader,filename",
    [
        (data_loader.load_csv, "missing.csv"),
        (data_loader.load_excel, "missing.xlsx")
    ]
)
def test_missing_file(tmp_path, loader, filename):

    with pytest.raises(FileNotFoundError):

        loader(tmp_path / filename)


@pytest.mark.parametrize(
    "loader",
    [
        data_loader.load_csv,
        data_loader.load_excel
    ]
)
def test_invalid_file_extension(tmp_path, loader):

    path = tmp_path / "invalid.txt"

    path.write_text("Invalid dataset")

    with pytest.raises(ValueError):

        loader(path)


def test_csv_source_dispatch(
    tmp_path,
    sample_dataframe
):

    path = tmp_path / "customers.csv"

    sample_dataframe.to_csv(path, index=False)

    result = data_loader.load_data(
        source_type=" CSV ",
        file_path=path
    )

    assert_frame_equal(result, sample_dataframe)


def test_excel_source_dispatch(
    tmp_path,
    sample_dataframe
):

    path = tmp_path / "customers.xlsx"

    sample_dataframe.to_excel(path, index=False)

    result = data_loader.load_data(
        source_type="EXCEL",
        file_path=path
    )

    assert_frame_equal(
        result,
        sample_dataframe,
        check_dtype=False
    )


def test_unsupported_source():

    with pytest.raises(ValueError):

        data_loader.load_data(
            source_type="unsupported"
        )


def test_mysql_loader(
    monkeypatch,
    sample_dataframe
):

    engine = Mock()

    create_engine_mock = Mock(
        return_value=engine
    )

    read_sql_mock = Mock(
        return_value=sample_dataframe
    )

    monkeypatch.setattr(
        data_loader,
        "create_engine",
        create_engine_mock
    )

    monkeypatch.setattr(
        data_loader.pd,
        "read_sql_table",
        read_sql_mock
    )

    result = data_loader.load_data(
        source_type="mysql",
        host="127.0.0.1",
        username="test_user",
        password="test_password",
        database="test_database",
        table_name="customers",
        port=3307
    )

    assert_frame_equal(result, sample_dataframe)

    url = create_engine_mock.call_args.args[0]

    assert url.host == "127.0.0.1"
    assert url.port == 3307
    assert url.database == "test_database"

    read_sql_mock.assert_called_once_with(
        "customers",
        engine
    )

    engine.dispose.assert_called_once()


def test_mysql_connection_cleanup(monkeypatch):

    engine = Mock()

    monkeypatch.setattr(
        data_loader,
        "create_engine",
        Mock(return_value=engine)
    )

    monkeypatch.setattr(
        data_loader.pd,
        "read_sql_table",
        Mock(
            side_effect=RuntimeError(
                "Database query failed"
            )
        )
    )

    with pytest.raises(RuntimeError):

        data_loader.load_mysql(
            host="127.0.0.1",
            username="test_user",
            password="test_password",
            database="test_database",
            table_name="customers"
        )

    engine.dispose.assert_called_once()


def test_empty_dataframe():

    with pytest.raises(ValueError):

        validate_data(pd.DataFrame())


def test_invalid_dataframe_type():

    with pytest.raises(TypeError):

        validate_data([1, 2, 3])

