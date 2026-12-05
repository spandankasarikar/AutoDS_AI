import os
from dotenv import load_dotenv
from google import genai


load_dotenv()


api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found!")


client = genai.Client(api_key = api_key)


def explain_dataset(df):
    #collect data information
    rows , columns = df.shape


    column_types = df.dtypes.astype(str).to_dict()

    missing_values = df.isnull().sum().to_dict()

    numeric_summary = df.describe().to_string() if len(
        df.select_dtypes(include="number").columns
        ) > 0 else "No numeric columns available."

    #Prepare promt for Gimini
    promt = f"""
You are a helpful Data Science assistant.

    Explain the following dataset in simple English.

    Dataset rows: {rows}
    Dataset columns: {columns}

    Column types:
    {column_types}

    Missing values:
    {missing_values}

    Numerical summary:
    {numeric_summary}

    Provide:
    1. A short dataset overview.
    2. Important observations supported by the statistics.
    3. Data quality issues.
    4. Suggested next steps.

    Do not invent statistics or claim to have analyzed
    individual rows that were not provided.
    """

    # Generate AI explanation
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text

