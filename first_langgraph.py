
from typing import TypedDict
from langgraph.graph import StateGraph, START, END


# Step 1: Define the shared state
class AgentState(TypedDict):
    message: str


# Step 2: Create the first node
def greeting_node(state: AgentState):
    print("Greeting node is running...")

    return {
        "message": "Hello! " + state["message"]
    }


# Step 3: Create the second node
def analysis_node(state: AgentState):
    print("Analysis node is running...")

    return {
        "message": state["message"] +
        " I am ready to analyze your dataset."
    }


# Step 4: Create the graph
workflow = StateGraph(AgentState)

# Step 5: Add nodes
workflow.add_node("greeting", greeting_node)
workflow.add_node("analysis", analysis_node)

# Step 6: Connect the nodes
workflow.add_edge(START, "greeting")
workflow.add_edge("greeting", "analysis")
workflow.add_edge("analysis", END)

# Step 7: Compile the graph
app = workflow.compile()

# Step 8: Run the workflow
result = app.invoke({
    "message": "Welcome to AutoDS AI!"
})

print("\nFinal Result:")
print(result["message"])
