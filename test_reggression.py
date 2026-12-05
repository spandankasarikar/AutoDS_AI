import pandas as pd
from utils.ml_model import train_regression_model

df = pd.DataFrame({
    "Experience": list(range(1, 21)),
    "Age": list(range(22, 42)),
    "Salary": [25000 + i * 4000 for i in range(20)]
})

result = train_regression_model(df, "Salary")

print("MAE:", result["mae"])
print("R2 Score:", result["r2_score"])