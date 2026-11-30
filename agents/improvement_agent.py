from agents.agent_state import AgentState


def improvement_agent(state: AgentState) -> dict:

    print("\n===== IMPROVEMENT AGENT =====")

    if state["decision"] != "improve":
        raise ValueError("Improvement not authorized")

    strategy = state["improvement_strategy"]

    if strategy != "expand_search_budget":
        raise ValueError("Unsupported improvement strategy")

    current_budget = state.get(
        "configurations_per_algorithm", 1
    )

    max_budget = state.get(
        "max_configurations_per_algorithm", 4
    )

    new_budget = min(
        current_budget * 2,
        max_budget
    )

    if new_budget <= current_budget:
        raise ValueError("Cannot expand search budget")

    print("Strategy:", strategy)
    print("Previous Budget:", current_budget)
    print("New Budget:", new_budget)
    print("Next Iteration:", state["iteration"] + 1)

    return {
        "configurations_per_algorithm": new_budget,
        "status": "improvement_configured"
    }