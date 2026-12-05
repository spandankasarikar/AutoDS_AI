import pandas as pd

from agents.agentic_workflow import agentic_app


# Load Titanic dataset
df = pd.read_csv("titanic.csv")


# User request
user_request = """
Do something with my dataset.
"""


# Execute AI workflow
result = agentic_app.invoke({
    "df": df,
    "user_request": user_request
})


print("\nAI Decision:")
print(result["decision"])


print("\nWorkflow Result:")

workflow_result = result["result"]

print(workflow_result["message"])


if result["decision"]["action"] == "machine_learning":

    ml_result = workflow_result["ml_result"]

    print("Problem Type:", workflow_result["problem_type"])
    print("Target Column:", workflow_result["target_column"])

    if workflow_result["problem_type"] == "Classification":

        print("Accuracy:", ml_result["accuracy"])
        print("F1 Score:", ml_result["f1_score"])

    else:

        print("MAE:", ml_result["mae"])
        print("R2 Score:", ml_result["r2_score"])

if result["decision"]["action"] == "cleaning":

    print("Rows Before:", workflow_result["rows_before"])
    print("Rows After:", workflow_result["rows_after"])

    print("Missing Values Before:",
          workflow_result["missing_before"])

    print("Missing Values After:",
          workflow_result["missing_after"])

    print("\nCleaned Dataset Preview:")
    print(workflow_result["cleaned_df"].head())
if result["decision"]["action"] == "eda":

    print("Total Rows:", workflow_result["rows"])

    print("Total Columns:", workflow_result["columns"])

    print("\nDataset Summary:")
    print(workflow_result["summary"])

    print("\nMissing Values by Column:")
    print(workflow_result["missing_values"])

if result["decision"]["action"] == "clarification":

    print("Clarification Required")

    print("Reason:", workflow_result["reason"])
print("\nAgentic Workflow Completed!")