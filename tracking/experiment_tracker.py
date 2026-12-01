import argparse
import json
import math
import os
import re

from pathlib import Path

from mlflow.tracking import MlflowClient


BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUTS_DIR = BASE_DIR / "outputs"

TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5001"
)

EXPERIMENT_NAMES = {
    "agentic": "Agentic AI - Automated ML",
    "supervised": "Standard Machine Learning",
    "clustering": "Unsupervised Clustering"
}

ALLOWED_REPORTS = {
    "summary.json",
    "configuration.json",
    "validation.json",
    "final_test.json",
    "experiment_history.json",
    "report.md",
    "leaderboard.csv",
    "cluster_summary.csv",
    "feature_importance.csv",
    "shap_importance.png",
    "shap_summary.png"
}


def create_client():

    return MlflowClient(
        tracking_uri=TRACKING_URI
    )


def read_json(path):

    if not path.is_file():
        return {}

    with path.open(
        encoding="utf-8"
    ) as file:

        return json.load(file)


def get_experiment_id(client, category):

    experiment_name = EXPERIMENT_NAMES[
        category
    ]

    experiment = client.get_experiment_by_name(
        experiment_name
    )

    if experiment is not None:

        return experiment.experiment_id

    return client.create_experiment(
        experiment_name
    )


def discover_saved_runs():

    runs = []

    for category in EXPERIMENT_NAMES:

        category_dir = OUTPUTS_DIR / category

        if not category_dir.is_dir():
            continue

        for run_dir in category_dir.glob(
            "run_*"
        ):

            if not run_dir.is_dir():
                continue

            if not re.fullmatch(
                r"run_[0-9a-f]{12}",
                run_dir.name
            ):
                continue

            if not run_dir.resolve().is_relative_to(
                category_dir.resolve()
            ):
                continue

            if not (
                (run_dir / "summary.json").is_file()
                or
                (run_dir / "model.joblib").is_file()
            ):
                continue

            runs.append(
                (category, run_dir)
            )

    return sorted(
        runs,
        key=lambda item: item[1].stat().st_mtime
    )


def sanitize_key(key):

    return re.sub(
        r"[^a-zA-Z0-9_.-]",
        "_",
        str(key)
    )


def flatten_dictionary(data, prefix=""):

    flattened = {}

    if not isinstance(data, dict):
        return flattened

    for key, value in data.items():

        key = sanitize_key(key)

        full_key = (
            f"{prefix}.{key}"
            if prefix
            else key
        )

        if isinstance(value, dict):

            flattened.update(
                flatten_dictionary(
                    value,
                    full_key
                )
            )

        else:

            flattened[full_key] = value

    return flattened


def log_parameters(client, run_id, data):

    flattened = flatten_dictionary(data)

    for key, value in flattened.items():

        if value is None:
            continue

        if isinstance(value, list):

            value = json.dumps(value)

        client.log_param(
            run_id,
            key,
            str(value)[:500]
        )


def log_numeric_metrics(
    client,
    run_id,
    data,
    prefix,
    step=0
):

    flattened = flatten_dictionary(
        data,
        prefix
    )

    for key, value in flattened.items():

        if isinstance(value, bool):
            continue

        if not isinstance(
            value,
            (int, float)
        ):
            continue

        if not math.isfinite(value):
            continue

        client.log_metric(
            run_id,
            key,
            float(value),
            step=step
        )


def find_existing_run(
    client,
    experiment_id,
    project_run_id
):

    runs = client.search_runs(
        experiment_ids=[
            experiment_id
        ],

        filter_string=(
            "tags.project_run_id = "
            f"'{project_run_id}'"
        ),

        max_results=100
    )

    for run in runs:

        if (
            run.info.status == "FINISHED"
            and
            run.data.tags.get(
                "import_complete"
            ) == "true"
        ):

            return run.info.run_id

    return None


def log_agentic_history(
    client,
    mlflow_run_id,
    run_dir
):

    history = read_json(
        run_dir / "experiment_history.json"
    )

    if not isinstance(history, list):
        return

    for index, iteration in enumerate(
        history,
        start=1
    ):

        if not isinstance(iteration, dict):
            continue

        step = iteration.get(
            "iteration",
            index
        )

        if not isinstance(step, int):
            step = index

        score = iteration.get(
            "selection_score"
        )

        if (
            isinstance(score, (int, float))
            and not isinstance(score, bool)
            and math.isfinite(score)
        ):

            client.log_metric(
                mlflow_run_id,
                "optimization.selection_score",
                float(score),
                step=step
            )

        validation_metrics = iteration.get(
            "validation_metrics",
            {}
        )

        log_numeric_metrics(
            client=client,

            run_id=mlflow_run_id,

            data=validation_metrics,

            prefix="optimization.validation",

            step=step
        )


def log_saved_artifacts(
    client,
    mlflow_run_id,
    run_dir,
    include_model=False
):

    for path in run_dir.rglob("*"):

        if not path.is_file():
            continue

        if not path.resolve().is_relative_to(
            run_dir.resolve()
        ):
            continue

        if path.name not in ALLOWED_REPORTS:
            continue

        if path.stat().st_size > 20 * 1024 ** 2:
            continue

        relative_parent = path.relative_to(
            run_dir
        ).parent

        artifact_path = (
            "reports"
            if str(relative_parent) == "."
            else f"reports/{relative_parent.as_posix()}"
        )

        client.log_artifact(
            mlflow_run_id,

            str(path),

            artifact_path=artifact_path
        )

    model_path = run_dir / "model.joblib"

    if (
        include_model
        and model_path.is_file()
        and model_path.resolve().is_relative_to(
            run_dir.resolve()
        )
    ):

        client.log_artifact(
            mlflow_run_id,

            str(model_path),

            artifact_path="saved_model"
        )


def track_saved_run(
    category,
    run_dir,
    client=None,
    include_model=False
):

    if category not in EXPERIMENT_NAMES:

        raise ValueError(
            "Unsupported experiment category"
        )

    run_dir = Path(run_dir).resolve()

    category_dir = (
        OUTPUTS_DIR / category
    ).resolve()

    if not run_dir.is_relative_to(
        category_dir
    ):

        raise ValueError(
            "Invalid experiment directory"
        )

    if not re.fullmatch(
        r"run_[0-9a-f]{12}",
        run_dir.name
    ):

        raise ValueError(
            "Invalid project run ID"
        )

    if client is None:

        client = create_client()

    experiment_id = get_experiment_id(
        client,
        category
    )

    existing_run = find_existing_run(
        client,

        experiment_id,

        run_dir.name
    )

    if existing_run is not None:

        print(
            f"SKIPPED: {run_dir.name} "
            "- already imported"
        )

        return {
            "status": "skipped",
            "mlflow_run_id": existing_run
        }

    summary = read_json(
        run_dir / "summary.json"
    )

    configuration = read_json(
        run_dir / "configuration.json"
    )

    validation = read_json(
        run_dir / "validation.json"
    )

    final_test = read_json(
        run_dir / "final_test.json"
    )

    if category == "supervised" and not configuration:

        from core.supervised_prediction import (
            load_supervised_model
        )

        bundle = load_supervised_model(
            run_dir / "model.joblib"
        )

        configuration = bundle["configuration"]

    model_name = (
        configuration.get("model")
        or summary.get("best_model")
        or "Unknown Model"
    )

    model_name = str(model_name)

    mlflow_run = client.create_run(
        experiment_id=experiment_id,

        run_name=(
            f"{model_name} | {run_dir.name}"
        ),

        tags={
            "project": "Agentic AI Data Scientist V2",

            "project_run_id": run_dir.name,

            "workflow": category,

            "model": model_name,

            "tracking_mode": "saved_experiment_import",

            "model_retrained": "false",

            "import_complete": "false"
        }
    )

    mlflow_run_id = mlflow_run.info.run_id

    try:

        log_parameters(
            client,

            mlflow_run_id,

            configuration
        )

        if category == "clustering":

            log_parameters(
                client,

                mlflow_run_id,

                {
                    "clustering_parameters":
                        summary.get(
                            "best_parameters",
                            {}
                        )
                }
            )

        summary_metrics = {
            key: summary[key]
            for key in [
                "best_score",
                "iterations",
                "training_records",
                "processed_records",
                "number_of_clusters",
                "noise_records"
            ]
            if key in summary
        }

        log_numeric_metrics(
            client,

            mlflow_run_id,

            summary_metrics,

            prefix="summary"
        )

        log_numeric_metrics(
            client,

            mlflow_run_id,

            validation,

            prefix="validation"
        )

        log_numeric_metrics(
            client,

            mlflow_run_id,

            final_test,

            prefix="test"
        )

        if category == "clustering":

            log_numeric_metrics(
                client,

                mlflow_run_id,

                summary.get(
                    "best_metrics",
                    {}
                ),

                prefix="clustering"
            )

            log_numeric_metrics(
                client,

                mlflow_run_id,

                summary.get(
                    "stability"
                ) or {},

                prefix="stability"
            )

        if category == "agentic":

            log_agentic_history(
                client,

                mlflow_run_id,

                run_dir
            )

        log_saved_artifacts(
            client,

            mlflow_run_id,

            run_dir,

            include_model=include_model
        )

        client.set_tag(
            mlflow_run_id,

            "import_complete",

            "true"
        )

        client.set_terminated(
            mlflow_run_id,

            status="FINISHED"
        )

        print(
            f"IMPORTED: {run_dir.name} "
            f"| {model_name}"
        )

        return {
            "status": "completed",

            "mlflow_run_id": mlflow_run_id
        }

    except Exception:

        client.set_terminated(
            mlflow_run_id,

            status="FAILED"
        )

        raise


def sync_all_experiments(
    include_model=False
):

    client = create_client()

    runs = discover_saved_runs()

    imported = 0
    skipped = 0
    failed = 0

    print("\n===== MLFLOW EXPERIMENT TRACKING =====")

    print("Tracking URI:", TRACKING_URI)

    print("Saved Runs Found:", len(runs))

    for category, run_dir in runs:

        try:

            result = track_saved_run(
                category=category,

                run_dir=run_dir,

                client=client,

                include_model=include_model
            )

            if result["status"] == "completed":

                imported += 1

            else:

                skipped += 1

        except Exception as error:

            failed += 1

            print(
                f"FAILED: {run_dir.name}"
            )

            print("Reason:", error)

    print("\n===== IMPORT SUMMARY =====")

    print("Imported:", imported)

    print("Skipped:", skipped)

    print("Failed:", failed)

    return {
        "imported": imported,
        "skipped": skipped,
        "failed": failed
    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Import saved ML experiments"
    )

    parser.add_argument(
        "--include-models",
        action="store_true"
    )

    args = parser.parse_args()

    result = sync_all_experiments(
        include_model=args.include_models
    )

    if result["failed"] > 0:

        raise SystemExit(1)
