from agents.agent_state import AgentState


def decision_agent(state: AgentState) -> dict:

    print("\n===== DECISION AGENT =====")

    iteration = state["iteration"]

    max_iterations = state.get(
        "max_iterations", 3
    )

    min_improvement = state.get(
        "min_improvement", 0.005
    )

    budget = state.get(
        "configurations_per_algorithm", 1
    )

    max_budget = state.get(
        "max_configurations_per_algorithm", 4
    )

    history = state.get(
        "experiment_history", []
    )

    if not history:
        raise ValueError("No experiment history available")

    improvement = history[-1]["improvement"]

    if max_iterations < 1:
        raise ValueError("Invalid iteration limit")

    if min_improvement < 0:
        raise ValueError("Invalid minimum improvement")

    if not 1 <= budget <= max_budget:
        raise ValueError("Invalid configuration budget")

    decision = "improve"
    strategy = "expand_search_budget"

    if iteration >= max_iterations:

        decision = "stop"
        reason = "Maximum iterations reached"

    elif budget >= max_budget:

        decision = "stop"
        reason = "Maximum configuration budget reached"

    elif improvement is None:

        reason = "First experiment completed"

    elif improvement <= 0:

        decision = "stop"
        reason = "No performance improvement"

    elif improvement < min_improvement:

        decision = "stop"
        reason = "Improvement below minimum requirement"

    else:

        reason = "Meaningful improvement detected"

    if decision == "stop":
        strategy = "none"

    print("Iteration:", iteration)
    print("Current Budget:", budget)
    print("Best Score:", state["best_score"])
    print("Improvement:", improvement)
    print("Decision:", decision)
    print("Reason:", reason)
    print("Strategy:", strategy)

    return {
        "decision": decision,
        "decision_reason": reason,
        "improvement_strategy": strategy,
        "stop_reason": reason if decision == "stop" else "",
        "status": "decision_completed"
    }
