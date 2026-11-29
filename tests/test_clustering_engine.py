import pandas as pd

from sklearn.datasets import make_blobs

from core.clustering_engine import (
    train_clustering_models
)


def test_clustering_engine():

    X, _ = make_blobs(
        n_samples=300,
        centers=[
            [-5, -5],
            [0, 5],
            [5, -2]
        ],
        cluster_std=0.35,
        random_state=42
    )

    X = pd.DataFrame(
        X,
        columns=["Feature_1", "Feature_2"]
    )

    result = train_clustering_models(
        X,
        feature_mode="none",
        n_clusters=3
    )

    assert len(result["leaderboard"]) == 3

    assert not result["failed_models"]

    assert len(result["trained_models"]) == 3

    for labels in result["cluster_labels"].values():

        assert len(labels) == 300

    assert result["best_model_name"] is not None

    valid_scores = (
        result["leaderboard"]["Silhouette"]
        .dropna()
    )

    assert valid_scores.between(-1, 1).all()

    assert result["leaderboard"]["Coverage"].between(
        0, 1
    ).all()

    print("\n===== CLUSTERING LEADERBOARD =====")

    print(
        result["leaderboard"]
        .round(4)
        .to_string(index=False)
    )

    print("\nBest Model:")
    print(result["best_model_name"])

    print("\nTop Two Models:")
    print(result["top_two_models"])

    print("\nAll clustering engine tests passed!")


if __name__ == "__main__":

    test_clustering_engine()