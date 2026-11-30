import math

from agents.agent_state import AgentState
from core.supervised_workflow import run_supervised_workflow


def model_training_agent(state: AgentState) -> dict:

    print("\n===== MODEL TRAINING AGENT =====")

    problem_type = state["problem_type"]

    iteration = state.get("iteration", 0) + 1

    budget = state.get(
        "configurations_per_algorithm", 1
    )

    default_objective = (
        "RMSE" if problem_type == "regression" else "F1"
    )

    objective = state.get(
        "objective", default_objective
    )

    print("Iteration:", iteration)
    print("Problem Type:", problem_type)
    print("Objective:", objective)
    print("Configuration Budget:", budget)

    result = run_supervised_workflow(
        X_train=state["X_train"],
        y_train=state["y_train"],
        X_val=state["X_val"],
        y_val=state["y_val"],
        problem_type=problem_type,
        feature_mode=state.get("feature_mode", "none"),
        n_splits=5,
        max_configs_per_model=budget,
        positive_label=state.get("positive_label"),
        objective=objective
    )

    bundle = result["bundle"]

    configuration = bundle["configuration"]

    score = float(
        result["best_configuration"]["Selection_Score"]
    )

    if not math.isfinite(score):
        raise ValueError("Invalid model selection score")

    print("\nSelected Model:", configuration["model"])
    print("Selection Score:", score)
    print("Validation Results:", result["validation_results"])
    print("Beats Dummy Baseline:", result["beats_dummy"])

    return {
        "current_model": bundle,
        "current_configuration": configuration,
        "current_metrics": result["validation_results"],
        "current_score": score,
        "current_beats_dummy": result["beats_dummy"],
        "iteration": iteration,
        "objective": objective,
        "status": "training_completed"
    }