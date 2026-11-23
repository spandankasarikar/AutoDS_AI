
import pandas as pd
from agents.data_cleaning_workflow import cleaning_app

# Load the Titanic dataset
df = pd.read_csv("titanic.csv")

print("Original Dataset:", df.shape)

# Run the complete LangGraph workflow
result = cleaning_app.invoke({
    "df": df,
    "problem_type": "Classification",
    "target_column": "Survived"
})

print("\nCleaned Dataset:", result["cleaned_df"].shape)

print("\nDataset Summary:")
print(result["summary"])

print("\nEDA Summary:")
print(result["eda_summary"].head())

print("\nMachine Learning Results:")
print("Accuracy:", result["ml_result"]["accuracy"])
print("F1 Score:", result["ml_result"]["f1_score"])

print("\nLangGraph ML Workflow Completed!")
