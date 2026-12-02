from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analytics.banking_analytics import run_banking_analytics
from analytics.business_insights import run_business_insights


@pytest.fixture(scope="module")
def banking_dataset():

    n = 120

    return pd.DataFrame({
        "CustomerId": np.arange(10001, 10001 + n),
        "CreditScore": [650, 700, 750] * 40,
        "Geography": ["Germany"] * 60 + ["France"] * 60,
        "Gender": ["Female", "Male"] * 60,
        "Age": [25, 35, 45, 55, 65] * 24,
        "Tenure": [2, 4, 6, 8] * 30,
        "Balance": [10000.0, 50000.0, 100000.0] * 40,
        "NumOfProducts": [1] * 60 + [2] * 60,
        "HasCrCard": [0, 1] * 60,
        "IsActiveMember": [0] * 60 + [1] * 60,
        "EstimatedSalary": [40000.0, 60000.0] * 60,
        "Exited": (
            [1] * 48 + [0] * 12
            + [1] * 12 + [0] * 48
        )
    })


@pytest.fixture(scope="module")
def banking_result(
    banking_dataset,
    tmp_path_factory
):

    output_dir = tmp_path_factory.mktemp(
        "banking_analytics"
    )

    dataset = banking_dataset.copy(deep=True)

    result = run_banking_analytics(
        dataset,
        output_dir=str(output_dir),
        minimum_segment_size=10
    )

    return {
        "result": result,
        "output_dir": output_dir,
        "dataset_after": dataset
    }


@pytest.fixture(scope="module")
def insights_result(
    banking_result,
    tmp_path_factory
):

    output_dir = tmp_path_factory.mktemp(
        "business_insights"
    )

    result = run_business_insights(
        analytics_dir=str(
            banking_result["output_dir"]
        ),
        output_dir=str(output_dir),
        minimum_segment_size=10,
        minimum_difference=5.0
    )

    return {
        "result": result,
        "output_dir": output_dir
    }


def find_segment_report(output_dir, segment_column):

    required_columns = {
        segment_column,
        "Total_Customers",
        "Churned_Customers",
        "Churn_Rate"
    }

    for path in Path(output_dir).rglob("*.csv"):

        df = pd.read_csv(path)

        if required_columns.issubset(df.columns):

            return df

    pytest.fail(
        f"Segment report not found: {segment_column}"
    )


def test_customer_counts(banking_result):

    kpis = banking_result["result"]["kpis"]

    assert kpis["total_customers"] == 120
    assert kpis["churned_customers"] == 60
    assert kpis["retained_customers"] == 60


def test_churn_and_retention_rates(banking_result):

    kpis = banking_result["result"]["kpis"]

    assert kpis["churn_rate"] == pytest.approx(50.0)
    assert kpis["retention_rate"] == pytest.approx(50.0)

    assert (
        kpis["churn_rate"] + kpis["retention_rate"]
    ) == pytest.approx(100.0)


def test_account_balance(
    banking_dataset,
    banking_result
):

    kpis = banking_result["result"]["kpis"]

    expected_balance = banking_dataset["Balance"].sum()

    expected_churned_balance = banking_dataset.loc[
        banking_dataset["Exited"] == 1,
        "Balance"
    ].sum()

    assert kpis["total_account_balance"] == pytest.approx(
        expected_balance
    )

    assert kpis["churned_customer_balance"] == pytest.approx(
        expected_churned_balance
    )


def test_active_customer_metrics(banking_result):

    kpis = banking_result["result"]["kpis"]

    assert kpis["active_customers"] == 60
    assert kpis["inactive_customers"] == 60

    assert kpis["active_customer_rate"] == pytest.approx(
        50.0
    )


def test_geography_churn_analysis(banking_result):

    report = find_segment_report(
        banking_result["output_dir"],
        "Geography"
    )

    report = report.set_index("Geography")

    assert report.loc[
        "Germany", "Total_Customers"
    ] == 60

    assert report.loc[
        "Germany", "Churned_Customers"
    ] == 48

    assert report.loc[
        "Germany", "Churn_Rate"
    ] == pytest.approx(80.0)

    assert report.loc[
        "France", "Churn_Rate"
    ] == pytest.approx(20.0)


def test_product_churn_analysis(banking_result):

    report = find_segment_report(
        banking_result["output_dir"],
        "NumOfProducts"
    )

    report = report.set_index("NumOfProducts")

    assert report.loc[
        1, "Churn_Rate"
    ] == pytest.approx(80.0)

    assert report.loc[
        2, "Churn_Rate"
    ] == pytest.approx(20.0)


def test_banking_report_generation(banking_result):

    output_dir = banking_result["output_dir"]

    reports = list(output_dir.rglob("*.csv"))

    assert len(reports) >= 5

    for path in reports:

        assert path.stat().st_size > 0


def test_insight_report_generation(insights_result):

    output_dir = insights_result["output_dir"]

    files = [
        path
        for path in output_dir.rglob("*")
        if path.is_file()
    ]

    assert files

    assert all(
        path.stat().st_size > 0
        for path in files
    )


def test_high_churn_insight(insights_result):

    output_dir = insights_result["output_dir"]

    content = "\n".join(
        path.read_text(encoding="utf-8")
        for path in output_dir.rglob("*")
        if path.is_file()
        and path.suffix in {
            ".json", ".csv", ".md", ".txt"
        }
    ).lower()

    assert "germany" in content
    assert "churn" in content
    assert "recommendation" in content


def test_missing_banking_column(
    banking_dataset,
    tmp_path
):

    invalid = banking_dataset.drop(
        columns=["Exited"]
    )

    with pytest.raises(ValueError):

        run_banking_analytics(
            invalid,
            output_dir=str(tmp_path)
        )


def test_duplicate_customer_ids(
    banking_dataset,
    tmp_path
):

    invalid = banking_dataset.copy()

    invalid.loc[
        1, "CustomerId"
    ] = invalid.loc[0, "CustomerId"]

    with pytest.raises(ValueError):

        run_banking_analytics(
            invalid,
            output_dir=str(tmp_path)
        )

