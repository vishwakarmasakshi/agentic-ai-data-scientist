import math

from agents.agent_state import AgentState


def evaluation_agent(state: AgentState) -> dict:

    print("\n===== EVALUATION AGENT =====")

    objective = state["objective"].upper()

    current_score = float(state["current_score"])

    best_score = state.get("best_score")

    if not math.isfinite(current_score):
        raise ValueError("Invalid current score")

    if objective in ["F1", "F2"]:

        higher_is_better = True

    elif objective in ["RMSE", "MAE"]:

        higher_is_better = False

    else:

        raise ValueError("Unsupported objective")

    if best_score is None:

        improved = True
        improvement = None

    else:

        if higher_is_better:

            improvement = current_score - best_score

        else:

            improvement = best_score - current_score

        improved = improvement > 0

    history = list(
        state.get("experiment_history", [])
    )

    experiment = {
        "iteration": state["iteration"],
        "objective": objective,
        "model": state["current_configuration"]["model"],
        "configuration": state["current_configuration"],
        "selection_score": current_score,
        "validation_metrics": state["current_metrics"],
        "beats_dummy": state.get("current_beats_dummy"),
        "improvement": improvement,
        "improved": improved
    }

    history.append(experiment)

    updates = {
        "experiment_history": history,
        "status": "evaluation_completed"
    }

    if improved:

        updates.update({
            "best_model": state["current_model"],
            "best_configuration": state["current_configuration"],
            "best_metrics": state["current_metrics"],
            "best_score": current_score,
            "best_beats_dummy": state.get("current_beats_dummy")
        })

        print("Decision: Update best model")

    else:

        print("Decision: Retain previous best model")

    print("Objective:", objective)
    print("Current Score:", current_score)
    print("Previous Best Score:", best_score)
    print("Improvement:", improvement)
    print("Experiments Recorded:", len(history))

    return updates