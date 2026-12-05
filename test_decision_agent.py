from agents.decision_agent import decide_action

columns = [
    "Age",
    "Fare",
    "Sex",
    "Pclass",
    "Survived"
]

requests = [
    "",
    "Predict EmployeeSalary using classification",
    "Do something with my dataset",
    "Train a classification model to predict Survived"
]

for request in requests:

    print("\n" + "=" * 50)

    print("User Request:", repr(request))

    try:
        decision = decide_action(request, columns)

        print("AI Decision:", decision)

    except Exception as e:
        print("Handled Error:", str(e))

print("\nError Handling Tests Completed!")