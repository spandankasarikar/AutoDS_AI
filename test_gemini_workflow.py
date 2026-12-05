from agents.gemini_workflow import gemini_app

result = gemini_app.invoke({
    "user_request": "Explain data cleaning in 3 simple sentences."
})

print("\nGemini Response:")
print(result["ai_response"])

print("\nGemini LangGraph Workflow Completed!")