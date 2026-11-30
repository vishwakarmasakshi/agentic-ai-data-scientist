import json

from pathlib import Path

from agents.agent_state import AgentState
from agents.model_saver_agent import json_converter

from core.supervised_workflow import evaluate_bundle

from core.supervised_prediction import (
    load_supervised_model
)


def final_evaluation_agent(
    state: AgentState,
    test_data: dict,
    confirmed: bool = False
) -> dict:

    print("\n===== FINAL EVALUATION AGENT =====")

    if not confirmed:

        raise ValueError(
            "Final evaluation requires user confirmation"
        )

    if state.get("status") != "model_saved":

        raise ValueError(
            "Save the best model before final evaluation"
        )

    model_path = Path(state["model_path"])

    if not model_path.is_file():

        raise FileNotFoundError(
            f"Saved model not found: {model_path}"
        )

    report_path = model_path.parent / "final_test.json"

    if report_path.exists():

        raise ValueError(
            "Final evaluation already completed for this run"
        )

    bundle = load_supervised_model(model_path)

    if bundle.get("beats_dummy") is not True:

        raise ValueError(
            "Model improvement over dummy baseline "
            "has not been established"
        )

    X_test = test_data["X_test"]

    y_test = test_data["y_test"]

    if len(X_test) == 0:

        raise ValueError("Test dataset is empty")

    if len(X_test) != len(y_test):

        raise ValueError("Test data length mismatch")

    print("Test Records:", len(X_test))

    report = evaluate_bundle(
        bundle,
        X_test,
        y_test
    )

    with report_path.open("x") as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
            default=json_converter
        )

    for key, value in report.items():

        if key != "Classification_Report":

            print(f"{key}: {value}")

    print("\nFinal Report Saved:", report_path)

    return report