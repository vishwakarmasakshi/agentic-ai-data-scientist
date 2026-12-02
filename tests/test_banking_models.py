import json

import joblib
import numpy as np
import pandas as pd
import pytest

from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline

from core.preprocessing import build_preprocessor
from agents.agentic_workflow import run_agentic_workflow
from analytics.risk_analysis import run_risk_analysis
from analytics.customer_segmentation import (
    run_customer_segmentation
)


@pytest.fixture(scope="module")
def customers():

    rng = np.random.default_rng(42)

    n = 160

    age = rng.integers(20, 75, size=n)

    active = rng.integers(0, 2, size=n)

    probability = np.clip(
        0.15 + 0.35 * (active == 0)
        + 0.25 * (age > 50),
        0.05,
        0.95
    )

    exited = (
        rng.random(n) < probability
    ).astype(int)

    return pd.DataFrame({
        "CustomerId": np.arange(10001, 10001 + n),
        "CreditScore": rng.integers(400, 851, n),
        "Geography": rng.choice(
            ["Germany", "France", "Spain"], n
        ),
        "Gender": rng.choice(["Male", "Female"], n),
        "Age": age,
        "Tenure": rng.integers(0, 11, n),
        "Balance": rng.uniform(0, 200000, n),
        "NumOfProducts": rng.integers(1, 4, n),
        "HasCrCard": rng.integers(0, 2, n),
        "IsActiveMember": active,
        "EstimatedSalary": rng.uniform(20000, 150000, n),
        "Exited": exited
    })


@pytest.fixture(scope="module")
def churn_model(customers, tmp_path_factory):

    output_dir = tmp_path_factory.mktemp(
        "temporary_churn_model"
    )

    result = run_agentic_workflow(
        dataset=customers.copy(),
        target_column="Exited",
        problem_type="binary_classification",
        excluded_columns=["CustomerId"],
        positive_label=1,
        feature_mode="none",
        max_iterations=1,
        initial_budget=1,
        max_budget=1,
        output_root=str(output_dir),
        evaluate_test=False,
        explain_model=False,
        generate_report=False
    )

    return result["model_path"]


@pytest.fixture(scope="module")
def clustering_model(customers, tmp_path_factory):

    X = customers.drop(
        columns=["CustomerId", "Exited"]
    )

    pipeline = Pipeline([
        (
            "preprocessor",
            build_preprocessor(
                model_family="scaled"
            )
        ),
        (
            "model",
            KMeans(
                n_clusters=3,
                n_init=10,
                random_state=42
            )
        )
    ])

    pipeline.fit(X)

    path = (
        tmp_path_factory.mktemp(
            "temporary_cluster_model"
        )
        / "model.joblib"
    )

    joblib.dump(pipeline, path)

    return path


def find_json_report(output_dir, required_keys):

    for path in output_dir.rglob("*.json"):

        content = json.loads(
            path.read_text(encoding="utf-8")
        )

        if (
            isinstance(content, dict)
            and required_keys.issubset(content)
        ):

            return content

    pytest.fail(
        f"Expected JSON report not found: {required_keys}"
    )


def find_csv_report(output_dir, required_columns):

    for path in output_dir.rglob("*.csv"):

        df = pd.read_csv(path)

        if required_columns.issubset(df.columns):

            return df

    pytest.fail(
        f"Expected CSV report not found: {required_columns}"
    )


@pytest.fixture(scope="module")
def risk_reports(
    customers,
    churn_model,
    tmp_path_factory
):

    output_dir = tmp_path_factory.mktemp(
        "risk_reports"
    )

    run_risk_analysis(
        df=customers.copy(),
        model_path=str(churn_model),
        output_dir=str(output_dir),
        medium_threshold=0.25,
        high_threshold=0.50,
        historical_demo=True
    )

    summary = find_json_report(
        output_dir,
        {
            "total_scored_customers",
            "high_risk_customers",
            "medium_risk_customers",
            "low_risk_customers"
        }
    )

    return {
        "directory": output_dir,
        "summary": summary
    }


@pytest.fixture(scope="module")
def segmentation_reports(
    customers,
    clustering_model,
    tmp_path_factory
):

    output_dir = tmp_path_factory.mktemp(
        "segmentation_reports"
    )

    run_customer_segmentation(
        df=customers.copy(),
        model_path=str(clustering_model),
        output_dir=str(output_dir),
        batch_size=25
    )

    summary = find_json_report(
        output_dir,
        {
            "total_customers",
            "number_of_clusters",
            "overall_churn_rate"
        }
    )

    return {
        "directory": output_dir,
        "summary": summary
    }


def test_risk_population(customers, risk_reports):

    expected = int(
        (customers["Exited"] == 0).sum()
    )

    summary = risk_reports["summary"]

    assert summary["total_scored_customers"] == expected


def test_risk_category_counts(risk_reports):

    summary = risk_reports["summary"]

    total = (
        summary["high_risk_customers"]
        + summary["medium_risk_customers"]
        + summary["low_risk_customers"]
    )

    assert total == summary["total_scored_customers"]


def test_risk_probability_range(risk_reports):

    summary = risk_reports["summary"]

    assert 0 <= summary["average_churn_probability"] <= 1


def test_risk_threshold_configuration(risk_reports):

    summary = risk_reports["summary"]

    assert summary["medium_risk_threshold"] == 0.25
    assert summary["high_risk_threshold"] == 0.50

    assert summary["historical_demo"] is True


def test_risk_distribution_report(risk_reports):

    report = find_csv_report(
        risk_reports["directory"],
        {"Risk_Level", "Total_Customers"}
    )

    assert set(report["Risk_Level"]).issubset(
        {"Low", "Medium", "High"}
    )

    assert report["Total_Customers"].sum() == (
        risk_reports["summary"]["total_scored_customers"]
    )


def test_segmentation_customer_count(
    customers,
    segmentation_reports
):

    summary = segmentation_reports["summary"]

    assert summary["total_customers"] == len(customers)

    assert summary["number_of_clusters"] == 3


def test_segmentation_churn_rate(
    customers,
    segmentation_reports
):

    summary = segmentation_reports["summary"]

    expected_rate = round(
        customers["Exited"].mean() * 100,
        2
    )

    assert summary["overall_churn_rate"] == pytest.approx(
        expected_rate
    )


def test_segmentation_distribution(
    customers,
    segmentation_reports
):

    report = find_csv_report(
        segmentation_reports["directory"],
        {
            "Cluster",
            "Total_Customers",
            "Churned_Customers",
            "Churn_Rate"
        }
    )

    assert report["Total_Customers"].sum() == len(
        customers
    )

    assert report["Churned_Customers"].sum() == (
        customers["Exited"].sum()
    )

    assert report["Churn_Rate"].between(
        0, 100
    ).all()


def test_segmentation_no_retraining(
    segmentation_reports
):

    summary = segmentation_reports["summary"]

    assert summary["model_retrained"] is False

