from typing import TypedDict, Any
import pandas as pd


class AgentState(TypedDict, total=False):

    dataset: pd.DataFrame
    prepared_dataset: pd.DataFrame

    target_column: str
    problem_type: str
    excluded_columns: list[str]
    feature_mode: str
    positive_label: Any
    objective: str

    validation_report: dict
    eda_report: dict
    cleaning_report: dict
    remove_duplicates: bool

    X_train: pd.DataFrame
    X_val: pd.DataFrame

    y_train: pd.Series
    y_val: pd.Series

    current_model: Any
    current_configuration: dict
    current_metrics: dict
    current_beats_dummy: bool | None

    best_model: Any
    best_configuration: dict
    best_metrics: dict
    best_beats_dummy: bool | None

    current_score: float
    best_score: float

    iteration: int
    max_iterations: int
    min_improvement: float

    configurations_per_algorithm: int
    max_configurations_per_algorithm: int

    decision: str
    decision_reason: str
    improvement_strategy: str
    stop_reason: str

    experiment_history: list[dict]

    model_path: str
    status: str
    error: str