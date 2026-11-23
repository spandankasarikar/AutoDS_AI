
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

def generate_ai_insights(df):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key not found!")

    client = genai.Client(api_key=api_key)

    # Create a summary of the uploaded dataset
    dataset_info = f"""
    Dataset shape: {df.shape}

    Columns and data types:
    {df.dtypes.to_string()}

    Missing values:
    {df.isnull().sum().to_string()}

    Summary statistics:
    {df.describe(include='all').fillna('N/A').to_string()}
    """

    prompt = f"""
    You are a professional Data Scientist.

    Analyze the following dataset summary:

    {dataset_info}

    Explain in beginner-friendly English:

    1. What this dataset appears to contain.
    2. Important observations from the statistics.
    3. Missing-value problems.
    4. Possible data preprocessing steps.
    5. Suitable machine learning tasks.

    Do not invent findings that are not supported
    by the provided summary.
    """

    response = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=prompt
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    return response.text



def explain_model_results(problem_type, result):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key not found!")

    client = genai.Client(api_key=api_key)

    if problem_type == "Classification":
        metrics = f"""
        Accuracy: {result['accuracy']:.4f}
        F1 Score: {result['f1_score']:.4f}
        Confusion Matrix: {result['confusion_matrix']}
        """

    else:
        metrics = f"""
        Mean Absolute Error: {result['mae']:.4f}
        R2 Score: {result['r2_score']:.4f}
        """

    prompt = f"""
    You are a professional Data Scientist.

    Explain these {problem_type} model results:

    {metrics}

    Explain in simple English:

    1. What each metric means.
    2. What these results tell us about the model.
    3. Possible limitations of the evaluation.
    4. How to improve the model.
    5. Whether the model needs further testing.

    Do not assume the model performs well on unseen data
    solely because its scores are high.
    """

    response = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=prompt
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    return response.text
