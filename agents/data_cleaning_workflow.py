
import pandas as pd
from typing import TypedDict, NotRequired
from utils.ml_model import (
    train_classification_model,
    train_regression_model
)
from langgraph.graph import StateGraph, START, END
from utils.data_cleaning import clean_dataset
from utils.eda import get_dataset_summary, get_missing_values

# Define the shared state
class CleaningState(TypedDict):
    df: pd.DataFrame
    cleaned_df: pd.DataFrame
    summary: dict
    eda_summary: pd.DataFrame
    missing_by_column: pd.Series

    # Machine Learning inputs
    problem_type: NotRequired[str]
    target_column: NotRequired[str]

    # Machine Learning output
    ml_result: NotRequired[dict]


# Node 1: Clean the dataset
def cleaning_node(state: CleaningState):

    print("Cleaning dataset...")

    cleaned_df = clean_dataset(state["df"])

    return {
        "cleaned_df": cleaned_df
    }


# Node 2: Generate a summary
def summary_node(state: CleaningState):

    print("Generating summary...")

    df = state["cleaned_df"]

    summary = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing_values": int(df.isnull().sum().sum())
    }

    return {
        "summary": summary
    }



# Node 3: Analyze the cleaned dataset eda node
def eda_node(state: CleaningState):

    print("Running EDA node...")

    df = state["cleaned_df"]

    eda_summary = get_dataset_summary(df)
    missing_values = get_missing_values(df)

    return {
        "eda_summary": eda_summary,
        "missing_by_column": missing_values
    }



# Node 4: Train Machine Learning Model
def ml_node(state: CleaningState):

    print("Running Machine Learning node...")

    problem_type = state.get("problem_type")
    target_column = state.get("target_column")

    # Skip training if no ML task is selected
    if not problem_type or not target_column:
        print("No ML task selected. Skipping training.")
        return {}

    df = state["df"].copy()

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    if problem_type == "Classification":
        result = train_classification_model(
            df, target_column
        )

    elif problem_type == "Regression":
        result = train_regression_model(
            df, target_column
        )

    else:
        raise ValueError(
            "Invalid Machine Learning task."
        )

    return {
        "ml_result": result
    }




# Create LangGraph workflow
workflow = StateGraph(CleaningState)

workflow.add_node("cleaning", cleaning_node)
workflow.add_node("summary", summary_node)

workflow.add_edge(START, "cleaning")
workflow.add_edge("cleaning", "summary")
workflow.add_node("eda", eda_node)

workflow.add_node("ml", ml_node)

workflow.add_edge("summary", "eda")
workflow.add_edge("eda", "ml")
workflow.add_edge("ml", END)




# Compile workflow
cleaning_app = workflow.compile()
