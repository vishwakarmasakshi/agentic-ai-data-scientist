import time
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.base import clone

from sklearn.cluster import (
    KMeans,
    DBSCAN,
    AgglomerativeClustering
)

from sklearn.neighbors import NearestNeighbors

from core.preprocessing import build_preprocessor
from core.feature_engineering import FeatureEngineer
from core.clustering_engine import evaluate_clustering


def generate_configurations(X, max_clusters=8):

    configurations = []

    upper_limit = min(max_clusters, len(X) - 1)

    for k in range(2, upper_limit + 1):

        configurations.append((
            "K-Means",
            {"n_clusters": k},
            KMeans(
                n_clusters=k,
                n_init=10,
                random_state=42
            )
        ))

    for min_samples in [5, 10, 15]:

        if min_samples > len(X):
            continue

        neighbors = NearestNeighbors(
            n_neighbors=min_samples,
            n_jobs=1
        )

        neighbors.fit(X)

        distances, _ = neighbors.kneighbors(X)

        kth_distances = distances[:, -1]

        for percentile in [60, 75, 85, 95]:

            eps = max(
                float(
                    np.percentile(
                        kth_distances,
                        percentile
                    )
                ),
                1e-6
            )

            configurations.append((
                "DBSCAN",
                {
                    "eps": eps,
                    "min_samples": min_samples,
                    "percentile": percentile
                },
                DBSCAN(
                    eps=eps,
                    min_samples=min_samples,
                    n_jobs=1
                )
            ))

    for k in range(2, upper_limit + 1):

        for linkage in ["ward", "complete", "average"]:

            configurations.append((
                "Hierarchical",
                {
                    "n_clusters": k,
                    "linkage": linkage
                },
                AgglomerativeClustering(
                    n_clusters=k,
                    linkage=linkage
                )
            ))

    return configurations


def optimize_clustering(
    X,
    feature_mode="none",
    max_clusters=8
):

    if not isinstance(X, pd.DataFrame):
        raise TypeError("Input must be a DataFrame")

    if not 10 <= len(X) <= 2000:
        raise ValueError(
            "Optimizer supports 10 to 2000 records"
        )

    if not 1 <= X.shape[1] <= 100:
        raise ValueError("Invalid number of input features")

    if not 2 <= max_clusters <= 15:
        raise ValueError("Invalid maximum cluster count")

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

    if not 1 <= X_processed.shape[1] <= 250:
        raise ValueError(
            "Invalid number of transformed features"
        )

    if hasattr(X_processed, "toarray"):

        X_processed = X_processed.toarray()

    if not np.isfinite(X_processed).all():

        raise ValueError(
            "Processed data contains invalid values"
        )

    configurations = generate_configurations(
        X_processed,
        max_clusters
    )

    results = []

    failed_trials = {}

    best_model = None

    best_model_name = None

    best_parameters = None

    best_labels = None

    best_rank = None

    total_trials = len(configurations)

    print("\nTotal configurations:", total_trials)

    for trial, (name, params, estimator) in enumerate(
        configurations,
        start=1
    ):

        print("\n" + "=" * 50)

        print(f"Trial {trial}/{total_trials}")

        print("Model:", name)
        print("Parameters:", params)

        try:

            start_time = time.perf_counter()

            estimator = clone(estimator)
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

            results.append({
                "Trial": trial,
                "Model": name,
                "Parameters": params,
                **metrics,
                "Training_Time": training_time
            })

            print(
                "Silhouette:",
                round(metrics["Silhouette"], 4)
            )

            print(
                "Coverage:",
                round(metrics["Coverage"], 4)
            )

            print(
                "Quality Eligible:",
                metrics["Quality_Eligible"]
            )

            print(
                "Selection Score:",
                round(metrics["Selection_Score"], 4)
            )

            if (
                metrics["Quality_Eligible"]
                and np.isfinite(metrics["Selection_Score"])
            ):

                rank = (
                    metrics["Selection_Score"],
                    metrics["Silhouette"],
                    -trial
                )

                if best_rank is None or rank > best_rank:

                    best_rank = rank

                    best_model = estimator

                    best_model_name = name

                    best_parameters = params.copy()

                    best_labels = pd.Series(
                        labels.copy(),
                        index=X.index,
                        name="Cluster"
                    )

        except Exception as error:

            failed_trials[trial] = str(error)

            print("Trial failed:", error)

    if not results:

        raise RuntimeError(
            "All clustering configurations failed"
        )

    leaderboard = pd.DataFrame(results)

    leaderboard = leaderboard.sort_values(
        by=[
            "Selection_Score",
            "Silhouette",
            "Trial"
        ],
        ascending=[False, False, True],
        na_position="last"
    ).reset_index(drop=True)

    eligible = leaderboard[
        leaderboard["Quality_Eligible"]
        & leaderboard["Selection_Score"].notna()
    ]

    return {
        "leaderboard": leaderboard,

        "best_model": best_model,

        "best_model_name": best_model_name,

        "best_parameters": best_parameters,

        "best_labels": best_labels,

        "best_result": (
            eligible.iloc[0].to_dict()
            if not eligible.empty else None
        ),

        "eligible_configurations": len(eligible),

        "total_trials": total_trials,

        "preprocessing_pipeline": (
            preprocessing_pipeline
        ),

        "failed_trials": failed_trials
    }