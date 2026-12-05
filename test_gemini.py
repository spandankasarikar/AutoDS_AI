
import os
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

# Get Gemini API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

# Connect to Gemini
client = genai.Client(api_key=api_key)


print("Sending request to Gemini...", flush=True)
# Ask Gemini a question
response = client.models.generate_content(
    model="gemini-3.1-flash-lite",
    contents="Explain Data Science in 3 simple sentences."
)



# Add your two lines HERE
print("Response received!", flush=True)
print(response.text, flush=True)

