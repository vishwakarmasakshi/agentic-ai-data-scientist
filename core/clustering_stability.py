import numpy as np
import pandas as pd

from itertools import combinations
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import train_test_split

from core.preprocessing import build_preprocessor
from core.feature_engineering import FeatureEngineer


def evaluate_kmeans_stability(
    X,
    n_clusters,
    feature_mode="none",
    seeds=(42, 52, 62, 72, 82)
):

    X_pool, X_probe = train_test_split(
        X,
        test_size=0.20,
        random_state=42
    )

    predictions = []

    distributions = {}

    for seed in seeds:

        X_sample = X_pool.sample(
            frac=0.80,
            random_state=seed
        )

        pipeline = Pipeline([

            (
                "features",
                FeatureEngineer(mode=feature_mode)
            ),

            (
                "preprocessor",
                build_preprocessor(
                    model_family="scaled"
                )
            ),

            (
                "model",
                KMeans(
                    n_clusters=n_clusters,
                    n_init=10,
                    random_state=seed
                )
            )

        ])

        pipeline.fit(X_sample)

        labels = pipeline.predict(X_probe)

        predictions.append(labels)

        distributions[seed] = np.bincount(
            labels,
            minlength=n_clusters
        ).tolist()

    ari_scores = [

        adjusted_rand_score(first, second)

        for first, second in combinations(
            predictions, 2
        )

    ]

    return {
        "Clusters": n_clusters,
        "Mean_ARI": float(np.mean(ari_scores)),
        "Minimum_ARI": float(np.min(ari_scores)),
        "Maximum_ARI": float(np.max(ari_scores)),
        "Std_ARI": float(np.std(ari_scores)),
        "Number_of_Runs": len(seeds),
        "ARI_Scores": ari_scores,
        "Cluster_Distributions": distributions
    }