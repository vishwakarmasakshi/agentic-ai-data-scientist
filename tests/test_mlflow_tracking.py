import json

import pytest

from mlflow.tracking import MlflowClient

from tracking import experiment_tracker as tracker
from tracking.automatic_tracking import auto_track_run


TEST_RUN_ID = "run_abcdef123456"


@pytest.fixture
def saved_experiment(tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)

    output_root = tmp_path / "outputs"

    run_dir = (
        output_root
        / "agentic"
        / TEST_RUN_ID
    )

    run_dir.mkdir(parents=True)

    monkeypatch.setattr(
        tracker,
        "OUTPUTS_DIR",
        output_root
    )

    documents = {
        "summary.json": {
            "status": "completed",
            "best_model": "Random Forest",
            "problem_type": "binary_classification",
            "objective": "F1",
            "best_score": 0.81,
            "iterations": 1,
            "beats_dummy": True,
            "stop_reason": "Maximum iterations reached"
        },

        "configuration.json": {
            "model": "Random Forest",
            "problem_type": "binary_classification",
            "objective": "F1",
            "parameters": {
                "n_estimators": 100,
                "max_depth": 5
            },
            "feature_mode": "none",
            "n_splits": 5
        },

        "validation.json": {
            "Accuracy": 0.85,
            "F1": 0.84,
            "ROC_AUC": 0.90
        },

        "final_test.json": {
            "Accuracy": 0.82,
            "F1": 0.79,
            "ROC_AUC": 0.87
        },

        "experiment_history.json": [
            {
                "iteration": 1,
                "model": "Random Forest",
                "objective": "F1",
                "selection_score": 0.81,
                "validation_metrics": {
                    "F1": 0.84
                },
                "configuration": {
                    "model": "Random Forest"
                },
                "beats_dummy": True,
                "improved": True
            }
        ]
    }

    for filename, content in documents.items():

        (run_dir / filename).write_text(
            json.dumps(content),
            encoding="utf-8"
        )

    (run_dir / "report.md").write_text(
        "# Test ML Report\n\nSynthetic experiment.",
        encoding="utf-8"
    )

    (run_dir / "private_customers.csv").write_text(
        "CustomerId,Balance\n1001,5000\n",
        encoding="utf-8"
    )

    return run_dir


@pytest.fixture
def tracked_experiment(
    tmp_path,
    saved_experiment
):

    database = tmp_path / "tracking.db"

    client = MlflowClient(
        tracking_uri=f"sqlite:///{database}"
    )

    experiment_id = client.create_experiment(
        tracker.EXPERIMENT_NAMES["agentic"],
        artifact_location=(
            tmp_path / "artifacts"
        ).as_uri()
    )

    tracker.track_saved_run(
        category="agentic",
        run_dir=saved_experiment,
        client=client,
        include_model=False
    )

    runs = client.search_runs(
        experiment_ids=[experiment_id]
    )

    assert len(runs) == 1

    return {
        "client": client,
        "experiment_id": experiment_id,
        "run": runs[0],
        "run_dir": saved_experiment
    }


def test_experiment_registration(
    tracked_experiment
):

    run = tracked_experiment["run"]

    assert run.info.status == "FINISHED"

    assert run.data.tags[
        "project_run_id"
    ] == TEST_RUN_ID

    assert run.data.tags[
        "import_complete"
    ].lower() == "true"


def test_metric_logging(tracked_experiment):

    run = tracked_experiment["run"]

    values = list(
        run.data.metrics.values()
    )

    assert values

    assert any(
        value == pytest.approx(0.84)
        for value in values
    )

    assert any(
        value == pytest.approx(0.79)
        for value in values
    )


def test_parameter_logging(
    tracked_experiment
):

    run = tracked_experiment["run"]

    params = run.data.params

    assert params

    assert any(
        value == "100"
        for value in params.values()
    )

    assert any(
        value == "5"
        for value in params.values()
    )


def collect_artifacts(
    client,
    run_id,
    path=None
):

    artifacts = []

    for item in client.list_artifacts(
        run_id,
        path
    ):

        if item.is_dir:

            artifacts.extend(
                collect_artifacts(
                    client,
                    run_id,
                    item.path
                )
            )

        else:

            artifacts.append(item.path)

    return artifacts


def test_artifact_logging(
    tracked_experiment
):

    client = tracked_experiment["client"]

    run = tracked_experiment["run"]

    artifacts = collect_artifacts(
        client,
        run.info.run_id
    )

    filenames = {
        path.split("/")[-1]
        for path in artifacts
    }

    assert "summary.json" in filenames
    assert "configuration.json" in filenames
    assert "report.md" in filenames


def test_sensitive_artifacts_excluded(
    tracked_experiment
):

    client = tracked_experiment["client"]

    run = tracked_experiment["run"]

    artifacts = collect_artifacts(
        client,
        run.info.run_id
    )

    assert not any(
        path.endswith("private_customers.csv")
        for path in artifacts
    )


def test_duplicate_experiment_prevention(
    tracked_experiment
):

    client = tracked_experiment["client"]

    tracker.track_saved_run(
        category="agentic",
        run_dir=tracked_experiment["run_dir"],
        client=client,
        include_model=False
    )

    runs = client.search_runs(
        experiment_ids=[
            tracked_experiment["experiment_id"]
        ]
    )

    assert len(runs) == 1


@pytest.mark.parametrize(
    "disabled_value",
    ["false", "0", "no"]
)
def test_disabled_automatic_tracking(
    monkeypatch,
    saved_experiment,
    disabled_value
):

    monkeypatch.setenv(
        "ENABLE_MLFLOW_TRACKING",
        disabled_value
    )

    result = auto_track_run(
        "agentic",
        saved_experiment
    )

    assert isinstance(result, str)

    assert "disabled" in result.lower()



from pathlib import Path
from unittest.mock import MagicMock
from urllib.error import URLError

import urllib.request

from tracking import automatic_tracking as automatic


@pytest.fixture
def available_tracking_server(monkeypatch):

    monkeypatch.setenv(
        "ENABLE_MLFLOW_TRACKING",
        "true"
    )

    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI",
        "http://127.0.0.1:5001"
    )

    response = MagicMock()

    response.status = 200
    response.getcode.return_value = 200
    response.read.return_value = b"OK"

    response.__enter__.return_value = response

    health_check = MagicMock(
        return_value=response
    )

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        health_check
    )

    monkeypatch.setattr(
        automatic,
        "urlopen",
        health_check,
        raising=False
    )

    return health_check


def test_automatic_tracking_success(
    monkeypatch,
    tmp_path,
    saved_experiment,
    available_tracking_server
):

    database = tmp_path / "automatic_tracking.db"

    client = MlflowClient(
        tracking_uri=f"sqlite:///{database}"
    )

    experiment_id = client.create_experiment(
        tracker.EXPERIMENT_NAMES["agentic"],
        artifact_location=(
            tmp_path / "automatic_artifacts"
        ).as_uri()
    )

    monkeypatch.setattr(
        tracker,
        "create_client",
        lambda *args, **kwargs: client
    )

    result = automatic.auto_track_run(
        "agentic",
        saved_experiment
    )

    runs = client.search_runs(
        experiment_ids=[experiment_id]
    )

    assert len(runs) == 1, result

    assert runs[0].info.status == "FINISHED"

    assert runs[0].data.tags[
        "project_run_id"
    ] == TEST_RUN_ID

    available_tracking_server.assert_called()


def test_automatic_tracking_duplicate(
    monkeypatch,
    tmp_path,
    saved_experiment,
    available_tracking_server
):

    database = tmp_path / "duplicate_tracking.db"

    client = MlflowClient(
        tracking_uri=f"sqlite:///{database}"
    )

    experiment_id = client.create_experiment(
        tracker.EXPERIMENT_NAMES["agentic"],
        artifact_location=(
            tmp_path / "duplicate_artifacts"
        ).as_uri()
    )

    monkeypatch.setattr(
        tracker,
        "create_client",
        lambda *args, **kwargs: client
    )

    for _ in range(2):

        automatic.auto_track_run(
            "agentic",
            saved_experiment
        )

    runs = client.search_runs(
        experiment_ids=[experiment_id]
    )

    assert len(runs) == 1


def test_automatic_tracking_server_unavailable(
    monkeypatch,
    saved_experiment,
    available_tracking_server
):

    available_tracking_server.side_effect = URLError(
        "Synthetic connection failure"
    )

    track_run = MagicMock()

    monkeypatch.setattr(
        tracker,
        "track_saved_run",
        track_run
    )

    if hasattr(automatic, "track_saved_run"):

        monkeypatch.setattr(
            automatic,
            "track_saved_run",
            track_run
        )

    result = automatic.auto_track_run(
        "agentic",
        saved_experiment
    )

    assert isinstance(result, str)

    available_tracking_server.assert_called()

    track_run.assert_not_called()


def test_automatic_tracking_registration_failure(
    monkeypatch,
    saved_experiment,
    available_tracking_server
):

    failing_tracker = MagicMock(
        side_effect=RuntimeError(
            "Synthetic tracking failure"
        )
    )

    monkeypatch.setattr(
        tracker,
        "track_saved_run",
        failing_tracker
    )

    if hasattr(automatic, "track_saved_run"):

        monkeypatch.setattr(
            automatic,
            "track_saved_run",
            failing_tracker
        )

    result = automatic.auto_track_run(
        "agentic",
        saved_experiment
    )

    assert isinstance(result, str)

    assert result.strip()

    failing_tracker.assert_called_once()


def test_automatic_tracking_missing_run(
    available_tracking_server
):

    automatic.auto_track_run(
        "agentic",
        None
    )

    available_tracking_server.assert_not_called()


def test_track_supervised_result(
    monkeypatch,
    saved_experiment
):

    calls = []

    def fake_tracking(category, run_dir):

        calls.append(
            (category, Path(run_dir))
        )

        return "Test tracking completed"

    monkeypatch.setattr(
        automatic,
        "auto_track_run",
        fake_tracking
    )

    result = {
        "model_path": str(
            saved_experiment / "model.joblib"
        )
    }

    automatic.track_supervised_result(
        "supervised",
        result
    )

    assert calls == [
        ("supervised", saved_experiment)
    ]

