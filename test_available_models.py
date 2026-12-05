import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(timeout=30000)
)

models = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.7-flash"
]

for model in models:

    print(f"\nTesting: {model}")

    try:
        response = client.models.generate_content(
            model=model,
            contents="Reply with only the word SUCCESS."
        )

        if not response.text:
            print("Empty response. Trying next model...")
            continue

        print("Response:", response.text)
        print(f"\nWorking model: {model}")

        break

    except Exception as e:
        print(f"Failed: {e}")
        print("Trying next model...")

else:
    print("\nNone of the tested models responded successfully.")