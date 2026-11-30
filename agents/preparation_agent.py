from agents.agent_state import AgentState
from core.data_validator import validate_data


def data_preparation_agent(state: AgentState) -> dict:

    print("\n===== DATA PREPARATION AGENT =====")

    df = state["dataset"].copy()

    original_rows = len(df)
    duplicate_count = int(df.duplicated().sum())

    removed_duplicates = 0
    removed_missing_targets = 0

    if duplicate_count > 0:

        if state.get("remove_duplicates", False):
            df = df.drop_duplicates().copy()
            removed_duplicates = duplicate_count

        else:
            raise ValueError(
                "Duplicate records require user review"
            )

    target = state.get("target_column")

    if target is not None:

        if target not in df.columns:
            raise ValueError("Invalid target column")

        removed_missing_targets = int(
            df[target].isna().sum()
        )

        df = df.dropna(subset=[target]).copy()

    if df.empty:
        raise ValueError(
            "No records remaining after preparation"
        )

    df = df.reset_index(drop=True)

    report = validate_data(df)

    cleaning_report = {
        "original_rows": original_rows,
        "remaining_rows": len(df),
        "removed_duplicates": removed_duplicates,
        "removed_missing_targets": removed_missing_targets,
        "total_removed_rows": original_rows - len(df),
        "remaining_missing_values": report["total_missing"],
        "remaining_infinite_values": report["infinite_values"]
    }

    for key, value in cleaning_report.items():
        print(f"{key}: {value}")

    return {
        "prepared_dataset": df,
        "cleaning_report": cleaning_report,
        "status": "prepared"
    }