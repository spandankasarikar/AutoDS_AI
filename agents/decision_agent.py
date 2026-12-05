import os
import json
import time
from google.genai import errors

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


def decide_action(user_request, columns):
    if not isinstance(user_request, str) or not user_request.strip():
        raise ValueError("Please enter a valid request.")

    if not columns:
        raise ValueError("The dataset has no available columns.")

    prompt = f"""
    You are an intelligent Data Science AI Agent.

    Your job is to understand the user's request
    and decide which operation should be performed.

    Available actions:
    1. cleaning
    2. eda
    3. machine_learning
    4. clarification

    Available dataset columns:
    {json.dumps(columns)}

    User request:
    {user_request}

    Rules:
    - Select cleaning for data cleaning requests.
    - Select eda for data analysis requests.
    - Select machine_learning for prediction requests.
    - For machine learning, identify Classification
      or Regression and the target column.
    - Never invent a target column.
    - If the request is unclear or contains multiple
      operations, select clarification.
    - Use null when a field is not applicable.

    Return only a JSON object in this format:

    {{
        "action": "cleaning",
        "problem_type": null,
        "target_column": null,
        "reason": "Reason for selecting this action"
    }}
    """
    models = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash"
]

    response = None

    for model in models:

        for attempt in range(2):

            try:
                print(f"Trying model: {model}")
                print(f"Attempt: {attempt + 1}")

                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0
                    )
                )

                if not response.text:
                    raise ValueError("Empty AI response.")

                print(f"Successful model: {model}")
                break

            except errors.APIError as e:

                if e.code in [429, 500, 503, 504]:
                    print(f"Temporary API error: {e.code}")
                    response = None
                    time.sleep(3)

                elif e.code == 404:
                    print(f"Model unavailable: {model}")
                    response = None
                    break

                else:
                    raise

        if response is not None:
            break

        if response is None:
            raise RuntimeError(
            "All Gemini models are currently unavailable. Please try again later."
        )

    try:
        decision = json.loads(response.text)

    except (json.JSONDecodeError, TypeError) as e:
        raise ValueError(
            "AI returned an invalid response. Please try again."
        ) from e

    if not isinstance(decision, dict):
        raise ValueError(
            "AI returned an unexpected response format."
        )

    valid_actions = [
        "cleaning",
        "eda",
        "machine_learning",
        "clarification"
    ]

    if decision.get("action") not in valid_actions:
        raise ValueError("Invalid AI action.")

    if decision["action"] == "machine_learning":

        if decision.get("target_column") not in columns:
            return {
                "action": "clarification",
                "problem_type": None,
                "target_column": None,
                "reason": "Please specify a valid target column from your dataset."
            }

        if decision.get("problem_type") not in [
            "Classification",
            "Regression"
        ]:
            return {
                "action": "clarification",
                "problem_type": None,
                "target_column": None,
                "reason": "Please specify Classification or Regression."
            }

    return decision