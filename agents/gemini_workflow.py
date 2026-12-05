import os
from typing import TypedDict, NotRequired
from dotenv import load_dotenv
from google import genai
from langgraph.graph import StateGraph, START, END

# Load environment variables
load_dotenv()

# Connect to Gemini
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


# Define workflow state
class GeminiState(TypedDict):
    user_request: str
    ai_response: NotRequired[str]


# Create Gemini node
def gemini_node(state: GeminiState):

    print("Gemini node is running...")

    response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=state["user_request"]
)

    return {
        "ai_response": response.text
    }


# Create LangGraph workflow
workflow = StateGraph(GeminiState)

# Add node
workflow.add_node("gemini", gemini_node)

# Connect nodes
workflow.add_edge(START, "gemini")
workflow.add_edge("gemini", END)

# Compile workflow
gemini_app = workflow.compile()