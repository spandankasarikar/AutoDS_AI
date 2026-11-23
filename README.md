# AutoDS AI

**Status: In Progress**

AutoDS AI is a Streamlit app for exploring datasets, training machine learning models, and generating plain-language explanations of model performance.

## Features

- Upload CSV or Excel files and preview the dataset.
- Clean data and inspect missing values, distributions, and correlations.
- Choose a target column and train a classification or regression model.
- Generate an AI explanation of the model results. When the dataset, target, or task changes, the app prompts you to retrain.

## Run locally

From the project folder, install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

For AI-generated explanations, create a local `.env` file beside `app.py` and add your own Gemini API key:

```dotenv
GEMINI_API_KEY=your_key_here
```

Keep `.env` out of Git. Then start the app:

```powershell
python -m streamlit run app.py
```

## Run the workflow checks

Run these from the project folder:

```powershell
python test_cleaning_workflow.py
python test_ml_workflow.py
```

The cleaning check uses a small dataset created in the script and prints the cleaned data and missing-value counts. The ML check uses `titanic.csv` and prints classification accuracy and F1 score.