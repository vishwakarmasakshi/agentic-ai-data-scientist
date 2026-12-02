import os
from pathlib import Path

import pandas as pd
import pymysql
import pytest

from analytics.sql_analytics import run_sql_analytics


pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_MYSQL_TESTS") != "true",
    reason="Requires running Docker MySQL"
)


@pytest.fixture(scope="module")
def connection():

    root = Path(__file__).resolve().parents[1]

    credentials = dict(
        line.split("=", 1)
        for line in (
            root / ".env.mysql-reader"
        ).read_text().splitlines()
        if "=" in line
    )

    conn = pymysql.connect(
        host="127.0.0.1",
        port=3307,
        user=credentials["MYSQL_USER"],
        password=credentials["MYSQL_PASSWORD"],
        database=credentials["MYSQL_DATABASE"],
        cursorclass=pymysql.cursors.DictCursor,
        connect_timeout=5
    )

    try:

        yield conn

    finally:

        conn.rollback()
        conn.close()


@pytest.fixture(scope="module")
def sql_reports(connection, tmp_path_factory):

    output_dir = tmp_path_factory.mktemp(
        "sql_reports"
    )

    run_sql_analytics(
        connection,
        output_dir=str(output_dir)
    )

    return output_dir


def find_report(directory, required_columns):

    for path in directory.rglob("*.csv"):

        df = pd.read_csv(path)

        if required_columns.issubset(df.columns):

            return df

    pytest.fail(
        f"SQL report not found: {required_columns}"
    )


def test_sql_banking_kpis(sql_reports):

    df = find_report(
        sql_reports,
        {
            "Total_Customers",
            "Churned_Customers",
            "Retained_Customers",
            "Churn_Rate"
        }
    )

    row = df.iloc[0]

    assert row["Total_Customers"] == 10000
    assert row["Churned_Customers"] == 2037
    assert row["Retained_Customers"] == 7963

    assert row["Churn_Rate"] == pytest.approx(
        20.37
    )


def test_sql_geography_analysis(sql_reports):

    df = find_report(
        sql_reports,
        {
            "Geography",
            "Total_Customers",
            "Churned_Customers",
            "Churn_Rate",
            "Average_Balance"
        }
    )

    df = df.set_index("Geography")

    assert df["Total_Customers"].sum() == 10000

    assert df["Churned_Customers"].sum() == 2037

    assert df.loc[
        "Germany", "Churn_Rate"
    ] == pytest.approx(32.44)


def test_sql_product_analysis(sql_reports):

    expected_columns = {
        "NumOfProducts",
        "Total_Customers",
        "Churned_Customers",
        "Churn_Rate"
    }

    matches = []

    for path in sql_reports.rglob("*.csv"):

        df = pd.read_csv(path)

        if set(df.columns) == expected_columns:

            matches.append((path, df))

    assert len(matches) == 1, (
        f"Expected one product analysis report, "
        f"found {[str(path) for path, _ in matches]}"
    )

    path, df = matches[0]

    print("Selected report:", path.name)

    assert df["Total_Customers"].sum() == 10000

    assert df["Churned_Customers"].sum() == 2037

    assert df["Churn_Rate"].between(0, 100).all()


def test_sql_report_generation(sql_reports):

    reports = list(
        sql_reports.rglob("*.csv")
    )

    assert len(reports) >= 7

    for report in reports:

        assert report.stat().st_size > 0


def test_database_write_permission_blocked(
    connection
):

    with connection.cursor() as cursor:

        with pytest.raises(
            pymysql.MySQLError
        ) as error:

            cursor.execute("""
                UPDATE bank_customers_analytics
                SET Exited = Exited
                WHERE 1 = 0
            """)

        assert error.value.args[0] == 1142

    connection.rollback()



def test_complete_banking_workflow(
    connection,
    tmp_path
):

    import json

    from analytics.banking_workflow import (
        run_banking_workflow
    )

    root = Path(__file__).resolve().parents[1]

    dataset_path = (
        root / "data" / "Churn_Modelling.csv"
    )

    churn_model = (
        root
        / "outputs"
        / "supervised"
        / "run_e336c11f86dc"
        / "model.joblib"
    )

    clustering_model = (
        root
        / "outputs"
        / "clustering"
        / "banking_workflow.joblib"
    )

    assert dataset_path.is_file()
    assert churn_model.is_file()
    assert clustering_model.is_file()

    df = pd.read_csv(dataset_path)

    output_root = tmp_path / "banking_runs"

    run_banking_workflow(
        df=df,
        connection=connection,
        churn_model_path=str(churn_model),
        clustering_model_path=str(clustering_model),
        output_root=str(output_root),
        medium_threshold=0.25,
        high_threshold=0.50,
        minimum_segment_size=30,
        minimum_difference=5.0
    )

    manifests = list(
        output_root.rglob("workflow_summary.json")
    )

    assert len(manifests) == 1

    summary = json.loads(
        manifests[0].read_text(encoding="utf-8")
    )

    assert summary["status"] == "completed"

    assert summary["total_customers"] == 10000

    assert summary["database_verified_records"] == 10000

    assert summary["churned_customers"] == 2037

    assert summary["retained_customers"] == 7963

    assert summary["churn_rate"] == pytest.approx(
        20.37
    )

    assert summary["model_retrained"] is False

    assert summary["number_of_clusters"] == 2

    assert summary["total_sql_queries"] == 7

    assert summary["total_charts"] == 15

    verification = summary["verification"]

    assert verification["status"] == "completed"

    assert verification["verified_sql_kpis"] == 8

    assert verification["verified_charts"] == 15

    risk_total = (
        summary["high_risk_customers"]
        + summary["medium_risk_customers"]
        + summary["low_risk_customers"]
    )

    assert risk_total == 7963

