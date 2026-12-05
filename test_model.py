import pandas as pd
from utils.ml_model import train_classification_model

# Create a sample dataset
df = pd.read_csv("demo.csv")

print(df.columns.tolist())

result = train_classification_model(df, "Purchased")

print("Accuracy:", result["accuracy"])
print("F1 Score:", result["f1_score"])