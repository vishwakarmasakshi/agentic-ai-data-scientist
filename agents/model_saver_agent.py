import json
import numpy as np

from pathlib import Path
from uuid import uuid4

from agents.agent_state import AgentState
from core.supervised_prediction import save_supervised_model


def json_converter(value):

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, Path):
        return str(value)

    raise TypeError(
        f"Unsupported type: {type(value).__name__}"
    )


def model_saver_agent(
    state: AgentState,
    output_root="outputs/agentic"
) -> dict:

    print("\n===== MODEL SAVER AGENT =====")

    if state.get("status") != "optimization_completed":

        raise ValueError(
            "Optimization is not completed"
        )

    bundle = dict(state["best_model"])

    bundle["target_column"] = state.get(
        "target_column"
    )

    bundle["excluded_columns"] = state.get(
        "excluded_columns", []
    )

    baseline = state.get("best_beats_dummy")

    bundle["beats_dummy"] = (
        bool(baseline) if baseline is not None else None
    )

    run_id = "run_" + uuid4().hex[:12]

    output_dir = Path(output_root) / run_id

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    model_path = output_dir / "model.joblib"

    save_supervised_model(
        bundle,
        model_path
    )

    reports = {
        "validation.json": state["best_metrics"],

        "experiment_history.json":
            state["experiment_history"],

        "configuration.json":
            state["best_configuration"],

        "summary.json": {
            "best_score": state["best_score"],
            "objective": state["objective"],
            "iterations": state["iteration"],
            "stop_reason": state["stop_reason"],
            "beats_dummy": bundle["beats_dummy"]
        }
    }

    for filename, report in reports.items():

        with (output_dir / filename).open("w") as file:

            json.dump(
                report,
                file,
                indent=4,
                allow_nan=False,
                default=json_converter
            )

    print("Model Saved:", model_path)
    print("Reports Saved:", output_dir)

    return {
        "model_path": str(model_path),
        "status": "model_saved"
    }