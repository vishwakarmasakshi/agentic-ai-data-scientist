import os

from pathlib import Path
from urllib.request import urlopen


def auto_track_run(category, run_dir):

    if run_dir is None:

        return "MLflow tracking skipped: no saved run."

    enabled = os.environ.get(
        "ENABLE_MLFLOW_TRACKING",
        "true"
    ).lower()

    if enabled in ["false", "0", "no"]:

        return "MLflow tracking disabled."

    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI",
        "http://127.0.0.1:5001"
    )

    try:

        with urlopen(
            tracking_uri.rstrip("/") + "/health",
            timeout=2
        ) as response:

            if response.status != 200:

                return (
                    "MLflow server unavailable. "
                    "Local results remain saved."
                )

    except Exception:

        return (
            "MLflow server unavailable. "
            "Local results remain saved. "
            "Import the experiment later."
        )

    try:

        os.environ.setdefault(
            "MLFLOW_HTTP_REQUEST_TIMEOUT",
            "5"
        )

        os.environ.setdefault(
            "MLFLOW_HTTP_REQUEST_MAX_RETRIES",
            "0"
        )

        from tracking.experiment_tracker import (
            track_saved_run
        )

        result = track_saved_run(
            category=category,
            run_dir=Path(run_dir),
            include_model=False
        )

        if result["status"] == "completed":

            return (
                "Experiment automatically recorded "
                "in MLflow."
            )

        if result["status"] == "skipped":

            return (
                "Experiment already recorded "
                "in MLflow."
            )

        return "MLflow tracking was not completed."

    except Exception as error:

        print("MLflow tracking warning:", error)

        return (
            "MLflow tracking failed. "
            "Your trained model and reports "
            "remain saved locally."
        )


def track_supervised_result(category, result):

    if not isinstance(result, dict):

        return "MLflow tracking skipped."

    model_path = result.get("model_path")

    if not model_path:

        return "MLflow tracking skipped: no saved model."

    return auto_track_run(
        category=category,
        run_dir=Path(model_path).parent
    )
