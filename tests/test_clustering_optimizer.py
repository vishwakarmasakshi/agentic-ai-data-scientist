import pandas as pd

from sklearn.datasets import make_blobs

from core.clustering_optimizer import (
    optimize_clustering
)


def test_clustering_optimizer():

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

    result = optimize_clustering(
        X,
        feature_mode="none",
        max_clusters=8
    )

    assert result["total_trials"] == 40

    assert len(result["leaderboard"]) == 40

    assert not result["failed_trials"]

    assert result["best_model"] is not None

    assert result["best_result"]["Quality_Eligible"]

    assert len(result["best_labels"]) == len(X)

    assert result["best_labels"].index.equals(X.index)

    print("\n===== TOP 10 CONFIGURATIONS =====")

    columns = [
        "Trial",
        "Model",
        "Parameters",
        "Clusters",
        "Coverage",
        "Quality_Eligible",
        "Silhouette",
        "Selection_Score"
    ]

    print(
        result["leaderboard"][columns]
        .head(10)
        .round(4)
        .to_string(index=False)
    )

    print("\nBest Model:")
    print(result["best_model_name"])

    print("\nBest Parameters:")
    print(result["best_parameters"])

    print("\nBest Cluster Distribution:")

    print(
        result["best_labels"]
        .value_counts()
        .sort_index()
    )

    print(
        "\nEligible Configurations:",
        result["eligible_configurations"]
    )

    print(
        "\nAll clustering optimizer tests passed!"
    )


if __name__ == "__main__":

    test_clustering_optimizer()