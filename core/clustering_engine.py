import time
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline

from sklearn.cluster import (
    KMeans,
    DBSCAN,
    AgglomerativeClustering
)

from sklearn.neighbors import NearestNeighbors

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

from core.preprocessing import build_preprocessor
from core.feature_engineering import FeatureEngineer


def estimate_eps(X, min_samples=5):

    neighbors = NearestNeighbors(
        n_neighbors=min_samples,
        n_jobs=1
    )

    neighbors.fit(X)

    distances, _ = neighbors.kneighbors(X)

    kth_distances = distances[:, -1]

    eps = np.percentile(kth_distances, 85)

    return max(float(eps), 1e-6)


def get_clustering_models(X, n_clusters=3):

    min_samples = 5

    eps = estimate_eps(X, min_samples)

    models = {

        "K-Means": KMeans(
            n_clusters=n_clusters,
            n_init=10,
            random_state=42
        ),

        "DBSCAN": DBSCAN(
            eps=eps,
            min_samples=min_samples,
            n_jobs=1
        ),

        "Hierarchical": AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage="ward"
        )
    }

    return models


def evaluate_clustering(
    X,
    labels,
    min_cluster_fraction=0.01,
    min_coverage=0.80
):

    labels = np.asarray(labels)

    valid_mask = labels != -1
    valid_labels = labels[valid_mask]
    valid_data = X[valid_mask]

    unique_labels, cluster_counts = np.unique(
        valid_labels,
        return_counts=True
    )

    n_clusters = len(unique_labels)

    noise_count = int(np.sum(labels == -1))
    coverage = float(np.mean(valid_mask))

    minimum_required = max(
        2,
        int(np.ceil(len(labels) * min_cluster_fraction))
    )

    smallest_cluster = (
        int(cluster_counts.min())
        if n_clusters > 0 else 0
    )

    largest_cluster = (
        int(cluster_counts.max())
        if n_clusters > 0 else 0
    )

    report = {
        "Clusters": n_clusters,
        "Noise_Points": noise_count,
        "Coverage": coverage,
        "Smallest_Cluster": smallest_cluster,
        "Largest_Cluster": largest_cluster,
        "Minimum_Required": minimum_required,
        "Quality_Eligible": False,
        "Silhouette": np.nan,
        "Davies_Bouldin": np.nan,
        "Calinski_Harabasz": np.nan,
        "Selection_Score": np.nan
    }

    if 2 <= n_clusters < len(valid_labels):

        silhouette = silhouette_score(
            valid_data,
            valid_labels
        )

        report["Silhouette"] = silhouette

        report["Davies_Bouldin"] = davies_bouldin_score(
            valid_data,
            valid_labels
        )

        report["Calinski_Harabasz"] = calinski_harabasz_score(
            valid_data,
            valid_labels
        )

        eligible = bool(
            smallest_cluster >= minimum_required
            and coverage >= min_coverage
            and np.isfinite(silhouette)
        )

        report["Quality_Eligible"] = eligible

        if eligible:
            report["Selection_Score"] = (
                coverage * (silhouette + 1) - 1
            )

    return report


def train_clustering_models(
    X,
    feature_mode="none",
    n_clusters=3
):

    if not isinstance(X, pd.DataFrame):
        raise TypeError("Input must be a DataFrame")

    if len(X) < 10:
        raise ValueError(
            "At least 10 records are required"
        )

    if X.shape[1] == 0:
        raise ValueError("No input features available")

    if len(X) > 2000:
        raise ValueError(
            "Initial clustering engine supports "
            "up to 2000 rows. Select a sample first."
        )

    if X.shape[1] > 100:
        raise ValueError(
            "Too many input features for initial engine"
        )

    if not 2 <= n_clusters < len(X):
        raise ValueError("Invalid number of clusters")

    preprocessing_pipeline = Pipeline([

        (
            "features",
            FeatureEngineer(mode=feature_mode)
        ),

        (
            "preprocessor",
            build_preprocessor(
                model_family="scaled"
            )
        )
    ])

    X_processed = (
        preprocessing_pipeline.fit_transform(X)
    )

    if X_processed.shape[1] > 250:
        raise ValueError(
            "Too many transformed features"
        )

    if hasattr(X_processed, "toarray"):
        X_processed = X_processed.toarray()

    if not np.isfinite(X_processed).all():
        raise ValueError(
            "Processed data contains invalid values"
        )

    models = get_clustering_models(
        X_processed,
        n_clusters
    )

    results = []

    trained_models = {}

    cluster_labels = {}

    failed_models = {}

    for name, estimator in models.items():

        print("\n" + "=" * 50)
        print(f"Training: {name}")

        try:

            start_time = time.perf_counter()

            labels = estimator.fit_predict(
                X_processed
            )

            training_time = (
                time.perf_counter() - start_time
            )

            metrics = evaluate_clustering(
                X_processed,
                labels
            )

            trained_models[name] = estimator

            cluster_labels[name] = pd.Series(
                labels,
                index=X.index,
                name="Cluster"
            )

            results.append({
                "Model": name,
                **metrics,
                "Training_Time": training_time
            })

            for metric, value in metrics.items():
                print(f"{metric}: {value:.4f}")

            print(
                "Training Time:",
                round(training_time, 4),
                "seconds"
            )

            print("\nCluster Distribution:")

            print(
                cluster_labels[name]
                .value_counts()
                .sort_index()
            )

        except Exception as error:

            failed_models[name] = str(error)

            print(f"Model failed: {error}")

    if not results:
        raise RuntimeError(
            "All clustering models failed"
        )

    leaderboard = pd.DataFrame(results)

    leaderboard = leaderboard.sort_values(
        by=["Selection_Score", "Silhouette"],
        ascending=False,
        na_position="last"
    ).reset_index(drop=True)

    candidates = leaderboard.dropna(
        subset=["Selection_Score"]
    )

    if candidates.empty:

        best_model_name = None
        best_model = None

    else:

        best_model_name = candidates.iloc[0]["Model"]

        best_model = trained_models[
            best_model_name
        ]

    return {

        "leaderboard": leaderboard,

        "trained_models": trained_models,

        "best_model_name": best_model_name,

        "best_model": best_model,

        "top_two_models": (
            candidates["Model"].head(2).tolist()
        ),

        "cluster_labels": cluster_labels,

        "preprocessing_pipeline": (
            preprocessing_pipeline
        ),

        "failed_models": failed_models

    }