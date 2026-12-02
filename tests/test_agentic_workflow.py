import json
import math

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sklearn.datasets import (
    make_classification,
    make_regression
)

from agents.agentic_workflow import run_agentic_workflow

from core.supervised_prediction import (
    load_supervised_model,
    predict_supervised
)


@pytest.fixture(
    scope="module",
    params=[
        "binary_classification",
        "multiclass_classification",
        "regression"
    ]
)
def agentic_result(request, tmp_path_factory):

    problem_type = request.param

    if problem_type == "regression":

        X, y = make_regression(
            n_samples=150,
            n_features=6,
            n_informative=4,
            noise=5,
            random_state=42
        )

    else:

        X, y = make_classification(
            n_samples=150,
            n_features=6,
            n_informative=4,
            n_redundant=0,
            n_classes=(
                2 if problem_type == "binary_classification"
                else 3
            ),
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

    dataset["Target"] = y

    output_root = tmp_path_factory.mktemp(
        problem_type
    )

    result = run_agentic_workflow(
        dataset=dataset,

        target_column="Target",

        problem_type=problem_type,

        feature_mode="none",

        positive_label=(
            1 if problem_type == "binary_classification"
            else None
        ),

        max_iterations=2,

        initial_budget=1,

        max_budget=2,

        output_root=str(output_root),

        evaluate_test=True,

        explain_model=False,

        generate_report=True
    )

    return {
        "result": result,
        "dataset": dataset,
        "features": features,
        "problem_type": problem_type,
        "output_root": output_root
    }


def test_agentic_training(agentic_result):

    result = agentic_result["result"]

    assert result["best_model"]

    assert result["best_configuration"]

    assert math.isfinite(
        float(result["best_score"])
    )

    assert result["validation_results"]

    assert result["model_path"]

    assert Path(
        result["model_path"]
    ).is_file()


def test_agentic_iteration_control(agentic_result):

    result = agentic_result["result"]

    history = result["experiment_history"]

    assert isinstance(history, list)

    assert 1 <= result["iterations"] <= 2

    assert 1 <= len(history) <= 2

    assert result["stop_reason"]

    for experiment in history:

        assert "iteration" in experiment

        assert "selection_score" in experiment

        assert math.isfinite(
            float(experiment["selection_score"])
        )


def test_agentic_artifacts(agentic_result):

    result = agentic_result["result"]

    run_dir = Path(
        result["model_path"]
    ).resolve().parent

    output_root = agentic_result[
        "output_root"
    ].resolve()

    assert run_dir.is_relative_to(
        output_root
    )

    required_files = [
        "model.joblib",
        "summary.json",
        "configuration.json",
        "validation.json",
        "experiment_history.json",
        "final_test.json",
        "report.md"
    ]

    for filename in required_files:

        path = run_dir / filename

        assert path.is_file(), (
            f"Missing artifact: {filename}"
        )

        assert path.stat().st_size > 0

        if path.suffix == ".json":

            with path.open() as file:

                content = json.load(file)

            assert content

    assert result["final_test_results"]


def test_agentic_saved_prediction(agentic_result):

    result = agentic_result["result"]

    dataset = agentic_result["dataset"]

    features = agentic_result["features"]

    problem_type = agentic_result[
        "problem_type"
    ]

    bundle = load_supervised_model(
        result["model_path"]
    )

    X_new = dataset[features].head(5)

    predictions = predict_supervised(
        bundle,
        X_new
    )

    assert len(predictions) == 5

    assert "Prediction" in predictions.columns

    assert predictions["Prediction"].notna().all()

    if problem_type == "regression":

        assert np.isfinite(
            predictions["Prediction"].to_numpy(
                dtype=float
            )
        ).all()

    else:

        valid_labels = set(
            dataset["Target"].astype(str)
        )

        predicted_labels = set(
            predictions["Prediction"].astype(str)
        )

        assert predicted_labels.issubset(
            valid_labels
        )



@pytest.fixture(scope="module")
def shap_artifacts(agentic_result):

    from agents.explainability_agent import (
        explainability_agent
    )

    from core.data_splitter import split_dataset

    result = agentic_result["result"]

    dataset = agentic_result["dataset"]

    problem_type = agentic_result["problem_type"]

    splits = split_dataset(
        df=dataset,
        target="Target",
        problem_type=problem_type
    )

    explainability_agent(
        model_path=result["model_path"],
        X_train=splits["X_train"],
        X_explain=splits["X_val"],
        background_size=10,
        explanation_size=3,
        nsamples=128,
        class_label=(
            0
            if problem_type == "multiclass_classification"
            else None
        )
    )

    run_dir = Path(
        result["model_path"]
    ).parent

    summaries = list(
        run_dir.rglob("shap_summary.json")
    )

    assert len(summaries) == 1

    summary_path = summaries[0]

    with summary_path.open() as file:

        summary = json.load(file)

    return {
        "summary": summary,
        "directory": summary_path.parent,
        "features": agentic_result["features"]
    }


def test_shap_artifact_generation(shap_artifacts):

    directory = shap_artifacts["directory"]

    required_files = [
        "feature_importance.csv",
        "shap_values.csv",
        "shap_importance.png",
        "shap_summary.png",
        "local_explanation.csv",
        "local_explanation.png",
        "shap_summary.json"
    ]

    for filename in required_files:

        path = directory / filename

        assert path.is_file(), (
            f"Missing SHAP artifact: {filename}"
        )

        assert path.stat().st_size > 0


def test_shap_feature_importance(shap_artifacts):

    directory = shap_artifacts["directory"]

    importance = pd.read_csv(
        directory / "feature_importance.csv"
    )

    assert len(importance) == len(
        shap_artifacts["features"]
    )

    assert not importance.empty

    numeric = importance.select_dtypes(
        include="number"
    )

    assert not numeric.empty

    assert np.isfinite(
        numeric.to_numpy()
    ).all()


def test_shap_additivity(shap_artifacts):

    summary = shap_artifacts["summary"]

    assert summary["additivity_verified"] is True

    predicted = float(
        summary["predicted_value"]
    )

    reconstructed = float(
        summary["reconstructed_value"]
    )

    assert math.isfinite(predicted)

    assert math.isfinite(reconstructed)

    assert predicted == pytest.approx(
        reconstructed,
        rel=1e-4,
        abs=1e-4
    )

