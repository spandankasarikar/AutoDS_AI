
# AutoDS AI — AI-Powered Data Science Platform

## Project Overview

AutoDS AI is an interactive data science application that
simplifies data cleaning, exploratory data analysis, and
machine learning using Artificial Intelligence.

The application integrates Google Gemini and LangGraph
to understand natural-language requests, select appropriate
data science operations, and execute them automatically.

It is built using Python and Streamlit.

## Problem Statement

Data science involves several repetitive tasks, including
data preprocessing, exploratory data analysis, model training,
and performance evaluation.

AutoDS AI aims to simplify these tasks through an interactive
interface and an AI-powered decision-making workflow.

## Key Features

### Dataset Management
- Upload CSV and Excel datasets.
- Preview uploaded datasets.
- View dataset dimensions, data types, and missing values.

### Automated Data Cleaning
- Remove duplicate records.
- Handle missing numerical and categorical values.
- Display cleaning results.
- Download cleaned datasets.

### Exploratory Data Analysis (EDA)
- Generate descriptive statistics.
- Analyze missing values.
- Visualize numerical distributions.
- Generate correlation heatmaps.

### Automated Machine Learning
- Classification using Random Forest Classifier.
- Regression using Random Forest Regressor.
- Automated numerical and categorical preprocessing.
- Train-test splitting.
- Model performance evaluation.

### AI-Powered Insights
- Generate dataset insights using Google Gemini.
- Explain machine learning evaluation results
  in natural language.

### Agentic AI
- Understand natural-language user requests.
- Automatically select appropriate data science operations.
- Execute tasks using LangGraph conditional routing.
- Handle unclear requests through clarification.
- Validate AI-generated decisions.
- Retry temporary API failures and support fallback models.
- Preserve AI agent results using Streamlit session state.

## Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning |
| Streamlit | Interactive user interface |
| Google Gemini API | AI insights and decision-making |
| LangGraph | Workflow orchestration and conditional routing |
| Python-dotenv | Environment variable management |
| OpenPyXL | Excel file support |
| Git and GitHub | Version control |

## Project Architecture

User Request
    |
    v
Streamlit Interface
    |
    v
Gemini Decision Agent
    |
    v
LangGraph Conditional Routing
    |
    +-- Data Cleaning
    +-- Exploratory Data Analysis
    +-- Machine Learning
    +-- Clarification
    |
    v
Results Displayed in Streamlit

Gemini interprets the user's request and selects an action.
LangGraph routes the request to the appropriate function.
Scikit-learn performs the actual machine learning operations.

## Project Structure

AutoDS_AI/
├── agents/
│   ├── agentic_workflow.py
│   ├── data_analyst_agent.py
│   ├── data_cleaning_workflow.py
│   ├── decision_agent.py
│   ├── gemini_workflow.py
│   └── model_explanation_agent.py
├── utils/
│   ├── ai_insights.py
│   ├── data_cleaning.py
│   ├── eda.py
│   └── ml_model.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore

Additional sample datasets and development testing scripts
are included in the project.

## Installation and Setup

### 1. Clone the repository

Clone this repository using its GitHub URL and navigate
to the project directory.

### 2. Create a virtual environment

    python -m venv venv

### 3. Activate the virtual environment

Windows PowerShell:

    .\venv\Scripts\Activate.ps1

### 4. Install dependencies

    python -m pip install -r requirements.txt

### 5. Configure the Gemini API key

Create a .env file in the root directory and add:

    GEMINI_API_KEY=your_api_key_here

Never share or commit your actual API key to GitHub.

### 6. Run the application

    streamlit run app.py

Open the local URL displayed in the terminal.

## Example AI Agent Requests

- Clean my dataset.
- Perform exploratory data analysis.
- Train a classification model to predict Survived.
- Train a regression model to predict Fare.

The available target columns depend on the uploaded dataset.

## Model Evaluation

The application was tested using the Titanic dataset.

### Classification

Target column: Survived

Algorithm: Random Forest Classifier

| Metric | Result |
|--------|--------|
| Accuracy | 81.01% |
| Weighted F1 Score | 80.30% |

### Regression

Target column: Fare

Algorithm: Random Forest Regressor

| Metric | Result |
|--------|--------|
| Mean Absolute Error | 8.2984 |
| R2 Score | 0.6747 |

These results are specific to the tested dataset,
train-test split, and model configuration.

## Current Limitations

- The AI agent performs one operation per request.
- Gemini features require an internet connection and API key.
- Temporary API failures may occur.
- Machine learning currently uses Random Forest algorithms.
- Model performance depends on dataset quality.
- Session state does not provide permanent result storage.

## Future Improvements

- Support additional machine learning algorithms.
- Add model comparison and selection.
- Improve automated dataset validation.
- Support multiple operations in a single AI workflow.
- Add model export functionality.
- Deploy the application to a cloud platform.

## Learning Outcomes

This project provides practical experience in:

- Python programming
- Data preprocessing
- Exploratory data analysis
- Machine learning pipelines
- Model evaluation
- Generative AI integration
- Prompt engineering
- Agentic AI
- LangGraph workflows
- Exception handling
- Streamlit application development
- Git and GitHub

## Author

Spandan Kasarikar

Computer Engineering Student

Interests: Data Science, Machine Learning and Artificial Intelligence
