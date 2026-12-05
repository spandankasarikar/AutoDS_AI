import pandas as pd

from typing import TypedDict, NotRequired
from langgraph.graph import StateGraph, START, END
from agents.decision_agent import decide_action

from utils.data_cleaning import clean_dataset

from utils.eda import (
    get_dataset_summary,
    get_missing_values
)

from utils.ml_model import (
    train_classification_model,
    train_regression_model
)

# Define Agent State
class AgentState(TypedDict):

    df: pd.DataFrame
    user_request: str

    decision: NotRequired[dict]
    result: NotRequired[dict]


# AI Decision Node
def decision_node(state: AgentState):

    print("AI Decision Node is running...")

    decision = decide_action(
        state["user_request"],
        state["df"].columns.tolist()
    )

    return {"decision": decision}


# Conditional Router
def route_action(state: AgentState):

    action = state["decision"]["action"]

    print(f"Selected action: {action}")

    return action


# Cleaning Node
def cleaning_node(state: AgentState):

    print("Cleaning Node is running...")

    df = state["df"].copy()

    missing_before = int(df.isnull().sum().sum())
    rows_before = len(df)

    cleaned_df = clean_dataset(df)

    return {
        "result": {
            "message": "Dataset cleaned successfully.",
            "cleaned_df": cleaned_df,
            "missing_before": missing_before,
            "missing_after": int(
                cleaned_df.isnull().sum().sum()
            ),
            "rows_before": rows_before,
            "rows_after": len(cleaned_df)
        }
    }

# EDA Node
def eda_node(state: AgentState):

    print("EDA Node is running...")

    df = state["df"].copy()

    return {
        "result": {
            "message": "EDA completed successfully.",
            "rows": df.shape[0],
            "columns": df.shape[1],
            "summary": get_dataset_summary(df),
            "missing_values": get_missing_values(df)
        }
    }


# Machine Learning Node
def ml_node(state: AgentState):

    print("Machine Learning Node is running...")

    df = state["df"].copy()

    problem_type = state["decision"]["problem_type"]

    target_column = state["decision"]["target_column"]

    if target_column not in df.columns:
        raise ValueError("Target column not found.")

    if problem_type == "Classification":

        ml_result = train_classification_model(
            df,
            target_column
        )

    elif problem_type == "Regression":

        ml_result = train_regression_model(
            df,
            target_column
        )

    else:
        raise ValueError("Invalid ML problem type.")

    return {
        "result": {
            "message": "Model trained successfully.",
            "problem_type": problem_type,
            "target_column": target_column,
            "ml_result": ml_result
        }
    }
# Clarification Node
def clarification_node(state: AgentState):

    print("Clarification Node is running...")

    return {
        "result": {
            "message": "Please provide a more specific request.",
            "reason": state["decision"].get("reason", "")
        }
    }


# Create LangGraph Workflow
workflow = StateGraph(AgentState)


# Add Nodes
workflow.add_node("decision", decision_node)
workflow.add_node("cleaning", cleaning_node)
workflow.add_node("eda", eda_node)
workflow.add_node("machine_learning", ml_node)
workflow.add_node("clarification", clarification_node)


# Connect START to Decision Node
workflow.add_edge(START, "decision")


# Conditional Routing
workflow.add_conditional_edges(
    "decision",
    route_action,
    {
        "cleaning": "cleaning",
        "eda": "eda",
        "machine_learning": "machine_learning",
        "clarification": "clarification"
    }
)


# Connect all nodes to END
workflow.add_edge("cleaning", END)
workflow.add_edge("eda", END)
workflow.add_edge("machine_learning", END)
workflow.add_edge("clarification", END)


# Compile Workflow
agentic_app = workflow.compile()