import numpy as np
import pandas as pd
import pytest

from sklearn.datasets import (
    make_classification,
    make_regression
)

from core import classification_optimizer as binary
from core import multiclass_optimizer as multi
from core import regression_optimizer as regression


@pytest.fixture(
    params=["binary", "multiclass", "regression"]
)
def optimizer_case(request):

    problem = request.param

    if problem == "regression":

        X, y = make_regression(
            n_samples=120,
            n_features=6,
            noise=5,
            random_state=42
        )

        module = regression
        optimizer = module.optimize_regression
        generator = "generate_regression_configurations"

        configurations = [
            ("Dummy Regressor", {"strategy": "mean"}),
            ("Linear Regression", {}),
            ("Ridge Regression", {"alpha": 1.0}),
            ("Decision Tree", {"max_depth": 3}),
            ("Random Forest", {"n_estimators": 10}),
            ("XGBoost", {"n_estimators": 10}),
            ("Invalid Model", {})
        ]

        score = "Mean_RMSE"

    else:

        n_classes = 2 if problem == "binary" else 3

        X, y = make_classification(
            n_samples=120,
            n_features=6,
            n_informative=4,
            n_redundant=0,
            n_classes=n_classes,
            n_clusters_per_class=1,
            random_state=42
        )

        score = "Mean_F1"

        if problem == "binary":

            module = binary
            optimizer = module.optimize_classification
            generator = "generate_configurations"

            configurations = [
                ("Random Forest", {"n_estimators": 10}, "none"),
                ("Random Forest", {"n_estimators": 10}, "balanced"),
                ("XGBoost", {"n_estimators": 10}, "none"),
                ("XGBoost", {"n_estimators": 10}, "balanced"),
                ("Invalid Model", {}, "none")
            ]

        else:

            module = multi
            optimizer = module.optimize_multiclass
            generator = "generate_multiclass_configurations"

            configurations = [
                ("Logistic Regression", {"C": 1.0}),
                ("Random Forest", {"n_estimators": 10}),
                ("XGBoost", {"n_estimators": 10}),
                ("SVM", {"C": 1.0, "kernel": "rbf"}),
                ("Invalid Model", {})
            ]

    X = pd.DataFrame(
        X,
        columns=[
            f"feature_{i}"
            for i in range(X.shape[1])
        ]
    )

    return {
        "problem": problem,
        "module": module,
        "optimizer": optimizer,
        "generator": generator,
        "configurations": configurations,
        "X": X,
        "y": y,
        "score": score
    }


def test_optimizer_trials(
    optimizer_case,
    monkeypatch
):

    case = optimizer_case
    configurations = case["configurations"]

    monkeypatch.setattr(
        case["module"],
        case["generator"],
        lambda: configurations
    )

    result = case["optimizer"](
        X=case["X"],
        y=case["y"],
        feature_mode="none",
        n_splits=3
    )

    assert result["total_trials"] == len(
        configurations
    )

    assert result["successful_trials"] == (
        len(configurations) - 1
    ), result["failed_trials"]

    assert len(result["failed_trials"]) == 1

    assert len(configurations) in (
        result["failed_trials"]
    )

    leaderboard = result["leaderboard"]

    assert not leaderboard.empty

    assert np.isfinite(
        leaderboard[case["score"]]
    ).all()

    best = result["best_configuration"]

    assert best["Model"] != "Invalid Model"

    if case["problem"] == "regression":

        assert leaderboard[
            "Mean_RMSE"
        ].is_monotonic_increasing

        assert best["Model"] != "Dummy Regressor"

        candidates = leaderboard[
            leaderboard["Model"] != "Dummy Regressor"
        ]

        assert best["Trial"] == (
            candidates.iloc[0]["Trial"]
        )

    else:

        assert leaderboard[
            "Mean_F1"
        ].between(0, 1).all()

        assert leaderboard[
            "Mean_F1"
        ].is_monotonic_decreasing

        assert best["Trial"] == (
            leaderboard.iloc[0]["Trial"]
        )

    assert not result[
        "best_by_model"
    ]["Model"].duplicated().any()


def test_reject_non_dataframe(optimizer_case):

    case = optimizer_case

    with pytest.raises(TypeError):

        case["optimizer"](
            X=case["X"].to_numpy(),
            y=case["y"],
            n_splits=3
        )


def test_reject_mismatched_target(optimizer_case):

    case = optimizer_case

    with pytest.raises(ValueError):

        case["optimizer"](
            X=case["X"],
            y=case["y"][:-1],
            n_splits=3
        )


def test_reject_missing_target(optimizer_case):

    case = optimizer_case

    y = np.asarray(
        case["y"],
        dtype=float
    ).copy()

    y[0] = np.nan

    with pytest.raises(ValueError):

        case["optimizer"](
            X=case["X"],
            y=y,
            n_splits=3
        )


def test_invalid_configuration(optimizer_case):

    case = optimizer_case

    y = case["y"].copy()
    n_splits = 3

    if case["problem"] == "binary":

        y = y + 1

    elif case["problem"] == "multiclass":

        y = y % 2

    else:

        n_splits = 1

    with pytest.raises(ValueError):

        case["optimizer"](
            X=case["X"],
            y=y,
            n_splits=n_splits
        )


def test_all_trials_failed(
    optimizer_case,
    monkeypatch
):

    case = optimizer_case

    monkeypatch.setattr(
        case["module"],
        case["generator"],
        lambda: [case["configurations"][-1]]
    )

    with pytest.raises(RuntimeError):

        case["optimizer"](
            X=case["X"],
            y=case["y"],
            n_splits=3
        )


def test_nonfinite_trial_score(
    optimizer_case,
    monkeypatch
):

    case = optimizer_case

    monkeypatch.setattr(
        case["module"],
        case["generator"],
        lambda: [case["configurations"][0]]
    )

    def invalid_cross_validation(*args, **kwargs):

        return {
            "summary": {
                case["score"]: float("nan")
            }
        }

    monkeypatch.setattr(
        case["module"],
        "evaluate_cross_validation",
        invalid_cross_validation
    )

    with pytest.raises(RuntimeError):

        case["optimizer"](
            X=case["X"],
            y=case["y"],
            n_splits=3
        )


def test_invalid_weighting():

    with pytest.raises(ValueError):

        binary.build_classification_pipeline(
            model_name="Random Forest",
            parameters={"n_estimators": 10},
            weighting="invalid",
            y_train=np.array([0, 0, 1])
        )


def test_xgboost_class_weighting():

    pipeline = binary.build_classification_pipeline(
        model_name="XGBoost",
        parameters={"n_estimators": 10},
        weighting="balanced",
        y_train=np.array([0, 0, 0, 1])
    )

    model = pipeline.named_steps["model"]

    assert model.get_params()[
        "scale_pos_weight"
    ] == pytest.approx(3.0)

