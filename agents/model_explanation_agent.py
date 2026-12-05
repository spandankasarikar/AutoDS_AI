
import os
from dotenv import load_dotenv
from google import genai

import time
from google.genai.errors import ServerError
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(
        timeout=30000
    )
)

def explain_model(problem_type, target_column, result):

    if problem_type == "Classification":
        metrics = (
            f"Accuracy: {result['accuracy']:.3f}\n"
            f"Weighted F1 Score: {result['f1_score']:.3f}"
        )

    else:
        metrics = (
            f"Mean Absolute Error: {result['mae']:.3f}\n"
            f"R2 Score: {result['r2_score']:.3f}"
        )

    prompt = f"""
    You are an experienced Machine Learning tutor.

    Explain the following model evaluation results
    in simple English for a beginner.

    Problem type: {problem_type}
    Target column: {target_column}

    Model: Random Forest

    Evaluation results:
    {metrics}

    Explain:
    1. What the model is predicting.
    2. What each evaluation metric means.
    3. What these results suggest.
    4. Possible limitations.
    5. Three practical improvements.

    Do not invent dataset details or claim that
    the model performs well on unseen real-world data.
    """

    
    # Retry if Gemini is temporarily unavailable
    for attempt in range(3):
        try:
            response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
)

            return response.text

        except ServerError as e:
            if e.code not in (503, 504):
                raise

            if attempt == 2:
                raise RuntimeError(
                    "Gemini is busy or taking too long to respond. "
                    "Please try again later."
) from e

            # Wait longer after each failed attempt
            time.sleep(2 ** (attempt + 1))

