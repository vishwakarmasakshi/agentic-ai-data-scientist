from agents.agent_state import AgentState
from core.data_validator import validate_data


def data_validation_agent(state: AgentState) -> dict:

    print("\n===== DATA VALIDATION AGENT =====")

    dataset = state.get("dataset")

    if dataset is None:
        raise ValueError("No dataset provided")

    report = validate_data(dataset)

    print("Total Records:", report["rows"])
    print("Total Columns:", report["columns"])
    print("Missing Values:", report["total_missing"])
    print("Duplicate Rows:", report["duplicate_rows"])
    print("Memory Usage (MB):", report["memory_mb"])
    print("Available RAM (GB):", report["available_ram_gb"])

    return {
        "validation_report": report,
        "status": "validated"
    }