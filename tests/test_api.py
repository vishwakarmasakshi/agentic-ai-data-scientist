import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient
from sklearn.datasets import make_classification

from agents.agentic_workflow import run_agentic_workflow
from core.supervised_prediction import (
    load_supervised_model,
    predict_supervised
)


api_module = importlib.import_module("api.app")

TEST_RUN_ID = "run_abcdef123456"


@pytest.fixture(scope="module")
def temporary_model(tmp_path_factory):

    X, y = make_classification(
        n_samples=120,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=42
    )

    features = [
        f"feature_{i}"
        for i in range(X.shape[1])
    ]

    dataset = pd.DataFrame(
        X,
        columns=features
    )

    dataset["Target"] = np.array(
        ["Class_A", "Class_B", "Class_C"]
    )[y]

    output_root = tmp_path_factory.mktemp(
        "api_models"
    )

    result = run_agentic_workflow(
        dataset=dataset,
        target_column="Target",
        problem_type="multiclass_classification",
        max_iterations=1,
        initial_budget=1,
        max_budget=1,
        output_root=str(output_root),
        evaluate_test=False,
        explain_model=False,
        generate_report=False
    )

    model_path = Path(result["model_path"])

    assert model_path.is_file()

    X_new = dataset[features].head(3)

    bundle = load_supervised_model(model_path)

    expected = predict_supervised(
        bundle,
        X_new
    )

    return {
        "model_path": model_path,
        "data": X_new,
        "records": X_new.to_dict(
            orient="records"
        ),
        "expected": expected
    }


@pytest.fixture
def client():

    with TestClient(api_module.app) as test_client:

        yield test_client


@pytest.fixture
def prediction_client(
    monkeypatch,
    client,
    temporary_model
):

    original_resolver = api_module.resolve_model_path

    def resolve_test_model(run_id):

        if run_id == TEST_RUN_ID:

            return temporary_model["model_path"]

        return original_resolver(run_id)

    monkeypatch.setattr(
        api_module,
        "resolve_model_path",
        resolve_test_model
    )

    return client


def test_root_endpoint(client):

    response = client.get("/")

    assert response.status_code == 200


def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "healthy"

    assert result["available_models"] >= 0


def test_models_endpoint(client):

    response = client.get("/models")

    assert response.status_code == 200

    assert isinstance(
        response.json(),
        (list, dict)
    )


def test_model_metadata(prediction_client):

    response = prediction_client.get(
        f"/models/{TEST_RUN_ID}"
    )

    assert response.status_code == 200

    assert isinstance(response.json(), dict)


def test_json_prediction(
    prediction_client,
    temporary_model
):

    response = prediction_client.post(
        "/predict",
        json={
            "run_id": TEST_RUN_ID,
            "records": temporary_model["records"]
        }
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["status"] == "completed"

    assert result["total_predictions"] == 3

    assert result["model_retrained"] is False

    expected = temporary_model[
        "expected"
    ]["Prediction"].tolist()

    actual = [
        record["Prediction"]
        for record in result["predictions"]
    ]

    assert actual == expected


def test_csv_prediction(
    prediction_client,
    temporary_model
):

    csv_data = temporary_model[
        "data"
    ].to_csv(index=False)

    response = prediction_client.post(
        "/predict/csv",
        data={"run_id": TEST_RUN_ID},
        files={
            "file": (
                "predictions.csv",
                csv_data.encode("utf-8"),
                "text/csv"
            )
        }
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["total_predictions"] == 3

    assert result["model_retrained"] is False

    actual = [
        record["Prediction"]
        for record in result["predictions"]
    ]

    expected = temporary_model[
        "expected"
    ]["Prediction"].tolist()

    assert actual == expected


def test_extra_input_column(
    prediction_client,
    temporary_model
):

    records = [
        dict(record, Unexpected_Feature=100)
        for record in temporary_model["records"]
    ]

    response = prediction_client.post(
        "/predict",
        json={
            "run_id": TEST_RUN_ID,
            "records": records
        }
    )

    assert response.status_code == 200, response.text

    assert "Unexpected_Feature" in (
        response.json()["ignored_columns"]
    )


def test_missing_feature(
    prediction_client,
    temporary_model
):

    record = temporary_model[
        "records"
    ][0].copy()

    record.pop("feature_0")

    response = prediction_client.post(
        "/predict",
        json={
            "run_id": TEST_RUN_ID,
            "records": [record]
        }
    )

    assert response.status_code == 400


def test_invalid_model_id(client):

    response = client.post(
        "/predict",
        json={
            "run_id": "invalid_model_id",
            "records": [{"feature_0": 1}]
        }
    )

    assert response.status_code == 400


def test_unknown_model_id(client):

    response = client.post(
        "/predict",
        json={
            "run_id": "run_ffffffffffff",
            "records": [{"feature_0": 1}]
        }
    )

    assert response.status_code == 404


def test_empty_prediction_records(client):

    response = client.post(
        "/predict",
        json={
            "run_id": TEST_RUN_ID,
            "records": []
        }
    )

    assert response.status_code == 422


def test_duplicate_csv_columns(prediction_client):

    response = prediction_client.post(
        "/predict/csv",
        data={"run_id": TEST_RUN_ID},
        files={
            "file": (
                "duplicate.csv",
                b"feature_0,feature_0\n1,2\n",
                "text/csv"
            )
        }
    )

    assert response.status_code == 400


def test_missing_csv_file(client):

    response = client.post(
        "/predict/csv",
        data={"run_id": TEST_RUN_ID}
    )

    assert response.status_code == 422

