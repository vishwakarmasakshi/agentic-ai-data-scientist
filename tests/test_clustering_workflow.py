import joblib
import numpy as np
import pandas as pd
import pytest

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.clustering_workflow import (
    run_clustering_workflow
)

from core.clustering_prediction import (
    load_clustering_model,
    predict_clusters
)


@pytest.fixture(scope="module")
def clustering_dataset():

    X, _ = make_blobs(
        n_samples=150,
        centers=[
            [-8, -8, -8],
            [0, 0, 0],
            [8, 8, 8]
        ],
        cluster_std=0.5,
        random_state=42
    )

    return pd.DataFrame(
        X,
        columns=[
            "Feature_A",
            "Feature_B",
            "Feature_C"
        ]
    )


@pytest.fixture(scope="module")
def clustering_result(
    clustering_dataset,
    tmp_path_factory
):

    path = (
        tmp_path_factory.mktemp("clustering")
        / "model.joblib"
    )

    return run_clustering_workflow(
        X=clustering_dataset.copy(),
        feature_mode="none",
        max_clusters=4,
        model_path=str(path),
        batch_size=25
    )


@pytest.fixture(scope="module")
def saved_kmeans(
    clustering_dataset,
    tmp_path_factory
):

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "model",
            KMeans(
                n_clusters=3,
                random_state=42,
                n_init=10
            )
        )
    ])

    pipeline.fit(clustering_dataset)

    path = (
        tmp_path_factory.mktemp("saved_clustering")
        / "model.joblib"
    )

    joblib.dump(pipeline, path)

    return path


def test_clustering_workflow(clustering_result):

    assert clustering_result["best_model_name"]

    assert "best_parameters" in clustering_result

    assert clustering_result["optimization"]

    assert clustering_result["training_records"] == 150

    assert clustering_result["processed_records"] == 150


def test_clustering_profile(clustering_result):

    profile = clustering_result["profile"]

    assert "cluster_summary" in profile

    assert "clustered_data" in profile

    clustered = profile["clustered_data"]

    assert len(clustered) == 150

    assert "Cluster" in clustered.columns

    assert clustered["Cluster"].notna().all()

    assert clustered["Cluster"].nunique() >= 2


def test_clustering_stability_result(
    clustering_result
):

    assert "stability" in clustering_result

    if clustering_result["best_model_name"] == "K-Means":

        assert clustering_result["stability"] is not None


def test_saved_clustering_model(saved_kmeans):

    pipeline = load_clustering_model(
        saved_kmeans
    )

    assert callable(
        getattr(pipeline, "predict", None)
    )


def test_cluster_prediction(
    saved_kmeans,
    clustering_dataset
):

    pipeline = load_clustering_model(
        saved_kmeans
    )

    X = clustering_dataset.head(10)

    predictions = predict_clusters(
        pipeline,
        X,
        batch_size=3
    )

    assert len(predictions) == 10

    assert predictions.notna().all()

    assert set(predictions).issubset(
        {0, 1, 2}
    )


def test_batch_prediction_consistency(
    saved_kmeans,
    clustering_dataset
):

    pipeline = load_clustering_model(
        saved_kmeans
    )

    small_batch = predict_clusters(
        pipeline,
        clustering_dataset,
        batch_size=7
    )

    large_batch = predict_clusters(
        pipeline,
        clustering_dataset,
        batch_size=150
    )

    np.testing.assert_array_equal(
        small_batch.to_numpy(),
        large_batch.to_numpy()
    )


def test_reordered_features(
    saved_kmeans,
    clustering_dataset
):

    pipeline = load_clustering_model(
        saved_kmeans
    )

    original = predict_clusters(
        pipeline,
        clustering_dataset
    )

    reordered = predict_clusters(
        pipeline,
        clustering_dataset[
            [
                "Feature_C",
                "Feature_A",
                "Feature_B"
            ]
        ]
    )

    np.testing.assert_array_equal(
        original.to_numpy(),
        reordered.to_numpy()
    )


def test_missing_feature(
    saved_kmeans,
    clustering_dataset
):

    pipeline = load_clustering_model(
        saved_kmeans
    )

    with pytest.raises(ValueError):

        predict_clusters(
            pipeline,
            clustering_dataset.drop(
                columns=["Feature_A"]
            )
        )


def test_extra_feature(
    saved_kmeans,
    clustering_dataset
):

    pipeline = load_clustering_model(
        saved_kmeans
    )

    X = clustering_dataset.assign(
        Unexpected_Feature=1
    )

    with pytest.raises(ValueError):

        predict_clusters(pipeline, X)


def test_empty_prediction_data(
    saved_kmeans,
    clustering_dataset
):

    pipeline = load_clustering_model(
        saved_kmeans
    )

    with pytest.raises(ValueError):

        predict_clusters(
            pipeline,
            clustering_dataset.iloc[:0]
        )


def test_insufficient_clustering_records(
    clustering_dataset
):

    with pytest.raises(ValueError):

        run_clustering_workflow(
            X=clustering_dataset.head(5)
        )


def test_duplicate_clustering_columns(
    clustering_dataset
):

    X = clustering_dataset.copy()

    X.columns = ["A", "A", "B"]

    with pytest.raises(ValueError):

        run_clustering_workflow(X=X)

