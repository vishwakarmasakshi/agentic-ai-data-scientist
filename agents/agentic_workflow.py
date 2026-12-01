from langgraph.graph import StateGraph, START, END

from agents.agent_state import AgentState
from agents.validation_agent import data_validation_agent
from agents.preparation_agent import data_preparation_agent
from agents.problem_analyzer_agent import problem_analyzer_agent
from agents.splitting_agent import prepare_agent_partitions
from agents.eda_agent import eda_agent
from agents.optimization_graph import build_optimization_graph
from agents.model_saver_agent import model_saver_agent
from agents.final_evaluation_agent import final_evaluation_agent


def build_preparation_graph():

    builder = StateGraph(AgentState)

    builder.add_node(
        "validation",
        data_validation_agent
    )

    builder.add_node(
        "preparation",
        data_preparation_agent
    )

    builder.add_node(
        "problem_analyzer",
        problem_analyzer_agent
    )

    builder.add_edge(START, "validation")

    builder.add_edge("validation", "preparation")

    builder.add_edge("preparation", "problem_analyzer")

    builder.add_edge("problem_analyzer", END)

    return builder.compile()


def run_agentic_workflow(
    dataset,
    target_column,
    problem_type,
    excluded_columns=None,
    feature_mode="none",
    positive_label=None,
    objective=None,
    remove_duplicates=False,
    max_iterations=3,
    min_improvement=None,
    initial_budget=1,
    max_budget=4,
    output_root="outputs/agentic",
    evaluate_test=False
):

    print("\n===== AGENTIC AI WORKFLOW STARTED =====")

    supported_problems = [
        "binary_classification",
        "multiclass_classification",
        "regression"
    ]

    if problem_type not in supported_problems:

        raise ValueError(
            "Unsupported supervised problem type"
        )

    if not 1 <= initial_budget <= max_budget <= 8:

        raise ValueError("Invalid search budget")

    if max_iterations < 1:

        raise ValueError("Invalid iteration limit")

    if objective is None:

        objective = (
            "RMSE"
            if problem_type == "regression"
            else "F1"
        )

    objective = objective.upper()

    if problem_type == "regression":

        allowed_objectives = ["RMSE", "MAE"]

    elif problem_type == "binary_classification":

        allowed_objectives = ["F1", "F2"]

    else:

        allowed_objectives = ["F1"]

    if objective not in allowed_objectives:

        raise ValueError(
            "Invalid optimization objective"
        )

    if min_improvement is None:

        min_improvement = (
            0.1
            if problem_type == "regression"
            else 0.005
        )

    if min_improvement < 0:

        raise ValueError(
            "Invalid minimum improvement"
        )

    initial_state = {
        "dataset": dataset,
        "target_column": target_column,
        "problem_type": problem_type,
        "excluded_columns": excluded_columns or [],
        "feature_mode": feature_mode,
        "remove_duplicates": remove_duplicates,
        "status": "initialized"
    }

    preparation_graph = build_preparation_graph()

    prepared_state = preparation_graph.invoke(
        initial_state
    )

    state, test_data = prepare_agent_partitions(
        prepared_state
    )

    validation_report = prepared_state[
        "validation_report"
    ]

    cleaning_report = prepared_state[
        "cleaning_report"
    ]

    del prepared_state

    state.update({
        "positive_label": positive_label,
        "objective": objective,

        "iteration": 0,
        "max_iterations": max_iterations,
        "min_improvement": min_improvement,

        "configurations_per_algorithm":
            initial_budget,

        "max_configurations_per_algorithm":
            max_budget,

        "experiment_history": []
    })

    state.update(
        eda_agent(state)
    )

    optimization_graph = build_optimization_graph()

    state = optimization_graph.invoke(
        state,
        config={
            "recursion_limit": 5 * max_iterations + 10
        }
    )

    state.update(
        model_saver_agent(
            state,
            output_root=output_root
        )
    )

    final_report = None

    if not bool(state.get("best_beats_dummy")):

        print(
            "Final test skipped: model did not "
            "demonstrate improvement over baseline."
        )

    else:

        confirmed = (
            evaluate_test()
            if callable(evaluate_test)
            else evaluate_test
        )

        if confirmed:

            final_report = final_evaluation_agent(
                state,
                test_data,
                confirmed=True
            )

        else:

            print("Final test was not evaluated.")

    print("\n===== AGENTIC WORKFLOW COMPLETED =====")

    print(
        "Best Model:",
        state["best_configuration"]["model"]
    )

    print(
        "Best Score:",
        state["best_score"]
    )

    print(
        "Iterations:",
        state["iteration"]
    )

    print(
        "Stop Reason:",
        state["stop_reason"]
    )

    print(
        "Model Path:",
        state["model_path"]
    )

    return {
        "status": "completed",

        "best_model":
            state["best_model"],

        "best_configuration":
            state["best_configuration"],

        "best_score":
            state["best_score"],

        "validation_results":
            state["best_metrics"],

        "beats_dummy":
            state.get("best_beats_dummy"),

        "experiment_history":
            state["experiment_history"],

        "iterations":
            state["iteration"],

        "stop_reason":
            state["stop_reason"],

        "model_path":
            state["model_path"],

        "validation_report":
            validation_report,

        "cleaning_report":
            cleaning_report,

        "eda_report":
            state["eda_report"],

        "final_test_results":
            final_report
    }