import pandas as pd

from sklearn.pipeline import Pipeline

from core.clustering_optimizer import (
    optimize_clustering
)

from core.clustering_stability import (
    evaluate_kmeans_stability
)

from core.clustering_profiling import (
    profile_clusters
)

from core.clustering_prediction import (
    save_clustering_model,
    predict_clusters
)


def run_clustering_workflow(
    X,
    feature_mode="none",
    max_clusters=8,
    model_path=None,
    batch_size=1000
):

    if not isinstance(X, pd.DataFrame):
        raise TypeError("Input must be a DataFrame")

    if len(X) < 10:
        raise ValueError("At least 10 records are required")

    if X.columns.duplicated().any():
        raise ValueError("Duplicate columns detected")

    if "Cluster" in X.columns:
        raise ValueError("Remove existing Cluster column")

    print("\n===== CLUSTERING WORKFLOW STARTED =====")

    X_training = X.copy() if len(X) <= 2000 else X.sample(
        n=2000,
        random_state=42
    )

    print("Total Records:", len(X))
    print("Training Records:", len(X_training))

    print("\n===== MODEL OPTIMIZATION =====")

    optimization = optimize_clustering(
        X=X_training,
        feature_mode=feature_mode,
        max_clusters=max_clusters
    )

    best_model = optimization["best_model"]

    best_name = optimization["best_model_name"]

    best_parameters = optimization["best_parameters"]

    if best_model is None:

        return {
            "status": "no_eligible_model",
            "optimization": optimization,
            "stability": None,
            "profile": None,
            "pipeline": None,
            "model_path": None
        }

    print("\n===== SELECTED MODEL =====")

    print("Model:", best_name)
    print("Parameters:", best_parameters)

    stability = None
    pipeline = None
    saved_path = None

    if best_name == "K-Means":

        if len(X_training) >= 50:

            print("\n===== STABILITY EVALUATION =====")

            stability = evaluate_kmeans_stability(
                X=X_training,
                n_clusters=best_parameters["n_clusters"],
                feature_mode=feature_mode
            )

            print(
                "Mean ARI:",
                round(stability["Mean_ARI"], 4)
            )

            print(
                "Minimum ARI:",
                round(stability["Minimum_ARI"], 4)
            )

    if callable(getattr(best_model, "predict", None)):

        preprocessing = optimization[
            "preprocessing_pipeline"
        ]

        pipeline = Pipeline([
            *preprocessing.steps,
            ("model", best_model)
        ])

        print("\n===== BATCH PREDICTION =====")

        labels = predict_clusters(
            pipeline=pipeline,
            X=X,
            batch_size=batch_size
        )

        profiling_data = X

        if model_path is not None:

            saved_path = save_clustering_model(
                pipeline,
                model_path
            )

            print("Model saved:", saved_path)

    else:

        print(
            "\nSelected model does not support "
            "prediction for new records."
        )

        labels = optimization["best_labels"]

        profiling_data = X_training

    print("\n===== AUTOMATED CLUSTER PROFILING =====")

    profile = profile_clusters(
        profiling_data,
        labels
    )

    print(profile["cluster_summary"].round(2))

    print("\nClustering workflow completed!")

    return {
        "status": "completed",
        "best_model_name": best_name,
        "best_parameters": best_parameters,
        "optimization": optimization,
        "stability": stability,
        "profile": profile,
        "pipeline": pipeline,
        "model_path": saved_path,
        "training_records": len(X_training),
        "processed_records": len(profiling_data)
    }
