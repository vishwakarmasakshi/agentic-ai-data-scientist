from agents.agent_state import AgentState
from core.eda import perform_eda


def eda_agent(state: AgentState) -> dict:

    print("\n===== TRAINING-ONLY EDA AGENT =====")

    X_train = state["X_train"]

    if X_train.empty:
        raise ValueError("Training dataset is empty")

    report = perform_eda(X_train)

    print("Training Records:", len(X_train))
    print("Training Features:", X_train.shape[1])

    for key, value in report.items():

        print(f"\n{key}:")
        print(value)

    return {
        "eda_report": report,
        "status": "eda_completed"
    }