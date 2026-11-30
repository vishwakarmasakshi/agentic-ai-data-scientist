from agents.agent_state import AgentState
from core.problem_analyzer import identify_problem


def problem_analyzer_agent(state: AgentState) -> dict:

    print("\n===== PROBLEM ANALYZER AGENT =====")

    df = state["prepared_dataset"]
    target = state.get("target_column")

    report = identify_problem(
        df,
        target=target,
        objective="prediction"
    )

    suggested_type = report["problem_type"]

    problem_type = state.get(
        "problem_type",
        suggested_type
    )

    print("Target Column:", target)
    print("Suggested Problem:", suggested_type)
    print("Confirmed Problem:", problem_type)
    print("Reason:", report["reason"])

    return {
        "problem_type": problem_type,
        "target_column": target,
        "status": "problem_identified"
    }