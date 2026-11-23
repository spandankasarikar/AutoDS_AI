
import pandas as pd
from agents.data_cleaning_workflow import cleaning_app

# Create a small sample dataset
df = pd.DataFrame({
    "Age": [20, 25, None, 30],
    "Salary": [20000, None, 30000, 40000],
    "City": ["Surat", "Ahmedabad", "Surat", None]
})

print("Original Dataset:")
print(df)

# Run LangGraph
result = cleaning_app.invoke({
    "df": df
})

print("\nCleaned Dataset:")
print(result["cleaned_df"])

print("\nDataset Summary:")
print(result["summary"])


print("\nEDA Summary:")
print(result["eda_summary"])

print("\nMissing Values by Column:")
print(result["missing_by_column"])