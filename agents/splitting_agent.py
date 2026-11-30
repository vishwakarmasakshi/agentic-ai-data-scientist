from agents.agent_state import AgentState
from core.data_splitter import split_dataset


def prepare_agent_partitions(state: AgentState):

    print("\n===== DATA SPLITTING =====")

    result = split_dataset(
        df=state["prepared_dataset"],
        target=state["target_column"],
        problem_type=state["problem_type"],
        excluded_columns=state.get(
            "excluded_columns", []
        )
    )

    optimization_state = {
        "problem_type": state["problem_type"],
        "target_column": state["target_column"],
        "excluded_columns": state.get(
            "excluded_columns", []
        ),
        "feature_mode": state.get(
            "feature_mode", "none"
        ),
        "X_train": result["X_train"],
        "X_val": result["X_val"],
        "y_train": result["y_train"],
        "y_val": result["y_val"],
        "status": "data_split_completed"
    }

    held_out_test = {
        "X_test": result["X_test"],
        "y_test": result["y_test"]
    }

    print("Training Shape:", result["X_train"].shape)
    print("Validation Shape:", result["X_val"].shape)
    print("Testing Shape:", result["X_test"].shape)

    return optimization_state, held_out_test