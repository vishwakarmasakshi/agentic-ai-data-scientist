from langgraph.graph import StateGraph, START, END

from agents.agent_state import AgentState
from agents.training_agent import model_training_agent
from agents.evaluation_agent import evaluation_agent
from agents.decision_agent import decision_agent
from agents.improvement_agent import improvement_agent


def route_decision(state: AgentState) -> str:

    return state["decision"]


def finalize_optimization(state: AgentState) -> dict:

    print("\n===== OPTIMIZATION COMPLETED =====")

    print("Best Model:",
          state["best_configuration"]["model"])

    print("Best Score:", state["best_score"])
    print("Total Iterations:", state["iteration"])
    print("Stop Reason:", state["stop_reason"])

    return {
        "status": "optimization_completed"
    }


def build_optimization_graph(
    training_node=model_training_agent
):

    builder = StateGraph(AgentState)

    builder.add_node(
        "training", training_node
    )

    builder.add_node(
        "evaluation", evaluation_agent
    )

    builder.add_node(
        "decision", decision_agent
    )

    builder.add_node(
        "improvement", improvement_agent
    )

    builder.add_node(
        "finalize", finalize_optimization
    )

    builder.add_edge(START, "training")

    builder.add_edge("training", "evaluation")

    builder.add_edge("evaluation", "decision")

    builder.add_conditional_edges(
        "decision",
        route_decision,
        {
            "improve": "improvement",
            "stop": "finalize"
        }
    )

    builder.add_edge("improvement", "training")

    builder.add_edge("finalize", END)

    return builder.compile()