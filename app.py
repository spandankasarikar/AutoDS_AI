

from utils.ai_insights import generate_ai_insights


from agents.agentic_workflow import agentic_app
from agents.model_explanation_agent import explain_model

from agents.data_cleaning_workflow import cleaning_app
import streamlit as st
import pandas as pd
from utils.eda import(
    get_dataset_summary,
    get_missing_values,
    plot_distribution,
    plot_correlation
)



from utils.ml_model import (
    train_classification_model,
    train_regression_model
)

import matplotlib.pyplot as plt

st.set_page_config(
    page_title="AutoDS AI",
    page_icon="🤖",
    layout="wide"
)

# Store AI agent results
if "agent_result" not in st.session_state:
    st.session_state["agent_result"] = None

if "agent_file" not in st.session_state:
    st.session_state["agent_file"] = None

if "agent_request" not in st.session_state:
    st.session_state["agent_request"] = None

st.title("🤖 AutoDS AI")
st.subheader("AI-Powered Data Science Platform")

uploaded_file = st.file_uploader(
    "Upload your dataset",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:
    try:
        if uploaded_file.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.success("Dataset uploaded successfully!")

        st.subheader("Dataset Preview")
        st.dataframe(df.head(10))

        col1, col2, col3 = st.columns(3)

        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])
        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

        st.subheader("Column Information")

        column_info = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values
        })

        st.dataframe(column_info)

        #Automated Data Cleaning
        st.subheader("Automated Data Cleaning")
        
        if st.button("Clean Dataset"):
            with st.spinner("LangGraph is cleaning your dataset..."):
                result = cleaning_app.invoke({"df": df})

            cleaned_df = result["cleaned_df"]

            st.success("Dataset cleaned successfully!")

            # Display LangGraph Cleaning Summary
            st.write("### LangGraph Cleaning Summary")

            summary = result["summary"]

            col1, col2, col3 = st.columns(3)

            col1.metric("Rows", summary["rows"])
            col2.metric("Columns", summary["columns"])
            col3.metric(
                "Missing Values",
                summary["missing_values"]
            )

            st.write("Cleaned Dataset Preview")
            st.dataframe(cleaned_df.head(10))
            col1, col2 = st.columns(2)
            col1.metric(
                "Rows After Cleaning",
                cleaned_df.shape[0]

            )

            col2.metric(
                "Remaining Missing Values",
                int(cleaned_df.isnull().sum().sum())
            )
            csv_data = cleaned_df.to_csv(index=False)

            st.download_button(
                label = "Download Cleaned Dataset",
                data = csv_data,
                file_name= "cleaned_dataset.csv",
                mime = "text/csv"
            )

        #automated exploratory Data analysis
        st.subheader("Exploratory Data Anlysis (EDA)")


        #Summary Statistics
        st.write("Dataset Summary")
        st.dataframe(get_dataset_summary(df))

        #missing values
        st.write("Missing values by Column")
        st.dataframe(
            get_missing_values(df).rename("Missing Count")
            )


        #Numerical column selection
        numeric_columns = df.select_dtypes(
            include = "number"
        ).columns.tolist()


        if numeric_columns:
            selected_column = st.selectbox(
            "Select A Numerical column",
            numeric_columns

            )
            fig = plot_distribution(df,selected_column)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No Numerical columns available.")


        #correlation heatmap
        st.write("Corelation Heatmap")

        fig = plot_correlation(df)

        if fig is not None:
            st.pyplot(fig)
            plt.close(fig)

        else:
            st.info(
                 "At least two numerical columns are "
                "required for a correlation heatmap."
            )

        
        # AI-Powered Dataset Insights

        st.subheader("🤖 AI-Powered Dataset Insights")

        st.write(
            "Use Gemini AI to understand your dataset "
            "and discover useful insights."
        )

        if st.button("Generate AI Insights"):

            try:
                with st.spinner(
                    "Gemini is analyzing your dataset..."
                ):
                    insights = generate_ai_insights(df)

                st.success("AI analysis completed!")

                st.markdown(insights)

            except Exception as e:
                st.error(
                    f"AI insights generation failed: {e}"
                )




       



        # Automated Machine Learning

        st.subheader("Automated Machine Learning")

        # Select the type of ML problem
        problem_type = st.radio(
            "Select Machine Learning Task",
            ["Classification", "Regression"]
        )

        # Select the target column
        target_column = st.selectbox(
            "Select the column you want to predict",
            df.columns.tolist()
        )

        # Train model
        if st.button("Train Model"):

            try:
                with st.spinner("Training your model..."):

                    if problem_type == "Classification":
                        result = train_classification_model(
                            df, target_column
                        )

                    else:
                        result = train_regression_model(
                            df, target_column
                        )

                st.success("Model trained successfully!")

                st.session_state["model_result"] = result
                st.session_state["model_problem_type"] = problem_type
                st.session_state["model_target"] = target_column
                st.session_state["model_file"] = uploaded_file.getvalue()
                # Display results
                if problem_type == "Classification":

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Accuracy",
                        f"{result['accuracy']:.2%}"
                    )

                    col2.metric(
                        "F1 Score",
                        f"{result['f1_score']:.2%}"
                    )


                    # Display Confusion Matrix
                    st.write("### Confusion Matrix")

                    labels = result["class_labels"]

                    cm_df = pd.DataFrame(
                        result["confusion_matrix"],
                        index=[f"Actual: {x}" for x in labels],
                        columns=[f"Predicted: {x}" for x in labels]
                    )

                    st.dataframe(cm_df)

                    # Display Classification Report
                    st.write("### Classification Report")

                    report_df = pd.DataFrame(
                        result["classification_report"]
                    ).transpose()

                    st.dataframe(report_df)


                else:

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Mean Absolute Error (MAE)",
                        f"{result['mae']:.2f}"
                    )

                    col2.metric(
                        "R² Score",
                        f"{result['r2_score']:.3f}"
                    )

            except Exception as e:
                st.error(f"Model training failed: {e}")




        # LangGraph Machine Learning Workflow
        st.subheader("🤖 LangGraph ML Workflow")

        if st.button("Run LangGraph ML Workflow"):

            try:
                with st.spinner("Running LangGraph workflow..."):

                    workflow_result = cleaning_app.invoke({
                        "df": df,
                        "problem_type": problem_type,
                        "target_column": target_column
                    })

                st.success("LangGraph ML Workflow Completed!")


                # Save LangGraph model results for AI explanation
                st.session_state["model_result"] = workflow_result["ml_result"]
                st.session_state["model_problem_type"] = problem_type
                st.session_state["model_target"] = target_column
                st.session_state["model_file"] = uploaded_file.getvalue()


                # Display dataset summary
                summary = workflow_result["summary"]

                st.subheader("LangGraph Dataset Summary")

                col1, col2, col3 = st.columns(3)

                col1.metric("Rows", summary["rows"])
                col2.metric("Columns", summary["columns"])
                col3.metric(
                    "Missing Values",
                    summary["missing_values"]
                )

                # Display ML results
                ml_result = workflow_result["ml_result"]

                st.subheader("LangGraph ML Results")

                if problem_type == "Classification":

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Accuracy",
                        f"{ml_result['accuracy']:.2%}"
                    )

                    col2.metric(
                        "Weighted F1 Score",
                        f"{ml_result['f1_score']:.2%}"
                    )

                    labels = ml_result["class_labels"]

                    cm_df = pd.DataFrame(
                        ml_result["confusion_matrix"],
                        index=[f"Actual: {x}" for x in labels],
                        columns=[f"Predicted: {x}" for x in labels]
                    )

                    st.write("Confusion Matrix")
                    st.dataframe(cm_df)

                else:

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Mean Absolute Error",
                        f"{ml_result['mae']:.4f}"
                    )

                    col2.metric(
                        "R² Score",
                        f"{ml_result['r2_score']:.4f}"
                    )

            except Exception as e:
                st.error(f"LangGraph workflow failed: {e}")


        
        # AI-Powered Model Explanation
        st.subheader("AI-Powered Model Explanation")

        if "model_result" in st.session_state:

            # Check whether the stored model is still current
            model_is_current = (
                st.session_state["model_problem_type"] == problem_type
                and st.session_state["model_target"] == target_column
                and st.session_state["model_file"] == uploaded_file.getvalue()
            )

            if model_is_current:

                if st.button(
                    "Explain Model with AI",
                    key="explain_model_ai_btn"
                ):
                    try:
                        with st.spinner(
                            "Gemini is explaining the model..."
                        ):
                            explanation = explain_model(
                                st.session_state["model_problem_type"],
                                st.session_state["model_target"],
                                st.session_state["model_result"]
                            )

                        st.success("Model explanation generated!")
                        st.markdown(explanation)

                    except Exception as e:
                        st.error(f"AI explanation failed: {e}")

            else:
                st.info(
                    "Dataset, target, or ML task changed. "
                    "Please train the model again."
                )

        else:
            st.info(
                "Train a model first to generate an AI explanation."
            )

        
        # AI Data Science Agent
        st.divider()
        st.subheader("🤖 AI Data Science Agent")

        st.write(
            "Tell the AI agent what you want to do "
            "with your dataset."
        )

        st.caption(
            "Examples: Clean my dataset, Perform EDA, "
            "Train a classification model to predict Survived."
        )

        user_request = st.text_area(
            "Enter your request",
            placeholder="What would you like to do with your dataset?",
            key="agent_user_request"
        )

        if st.button("Run AI Agent", key="run_ai_agent"):

            st.session_state["agent_result"] = None

            if not user_request.strip():
                st.warning("Please enter a request.")

            else:
                try:
                    with st.spinner("AI agent is analyzing your request..."):

                        agent_result = agentic_app.invoke({
                            "df": df.copy(),
                            "user_request": user_request
                        })

                    st.session_state["agent_result"] = agent_result
                    st.session_state["agent_file"] = uploaded_file.getvalue()
                    st.session_state["agent_request"] = user_request

                except Exception as e:
                    st.error(f"AI Agent failed: {e}")

        # Display stored AI agent results
        if (
            st.session_state["agent_result"] is not None
            and st.session_state["agent_file"] == uploaded_file.getvalue()
            and st.session_state["agent_request"] == user_request
        ):

            agent_result = st.session_state["agent_result"]

            decision = agent_result["decision"]
            workflow_result = agent_result["result"]
            action = decision["action"]

            st.subheader("AI Decision")
            st.write("Selected Action:", action)
            st.write("Reason:", decision.get("reason", ""))

            # Data Cleaning
            if action == "cleaning":

                st.success(workflow_result["message"])

                col1, col2 = st.columns(2)

                col1.metric(
                    "Missing Values Before",
                    workflow_result["missing_before"]
                )

                col2.metric(
                    "Missing Values After",
                    workflow_result["missing_after"]
                )

                cleaned_df = workflow_result["cleaned_df"]

                st.subheader("Cleaned Dataset")
                st.dataframe(cleaned_df.head(10))

                st.download_button(
                    label="Download AI Cleaned Dataset",
                    data=cleaned_df.to_csv(index=False),
                    file_name="ai_cleaned_dataset.csv",
                    mime="text/csv",
                    key="agent_cleaned_download"
                )

            # Exploratory Data Analysis
            elif action == "eda":

                st.success(workflow_result["message"])

                col1, col2 = st.columns(2)

                col1.metric("Rows", workflow_result["rows"])
                col2.metric("Columns", workflow_result["columns"])

                st.subheader("Dataset Summary")
                st.dataframe(workflow_result["summary"])

                st.subheader("Missing Values by Column")
                st.dataframe(workflow_result["missing_values"])

            # Machine Learning
            elif action == "machine_learning":

                st.success(workflow_result["message"])

                agent_problem_type = workflow_result["problem_type"]
                agent_target = workflow_result["target_column"]
                ml_result = workflow_result["ml_result"]

                st.write("Problem Type:", agent_problem_type)
                st.write("Target Column:", agent_target)

                if agent_problem_type == "Classification":

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Accuracy",
                        f"{ml_result['accuracy']:.2%}"
                    )

                    col2.metric(
                        "Weighted F1 Score",
                        f"{ml_result['f1_score']:.2%}"
                    )

                    labels = ml_result["class_labels"]

                    cm_df = pd.DataFrame(
                        ml_result["confusion_matrix"],
                        index=[f"Actual: {x}" for x in labels],
                        columns=[f"Predicted: {x}" for x in labels]
                    )

                    st.subheader("Confusion Matrix")
                    st.dataframe(cm_df)

                else:

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Mean Absolute Error",
                        f"{ml_result['mae']:.4f}"
                    )

                    col2.metric(
                        "R² Score",
                        f"{ml_result['r2_score']:.4f}"
                    )

            # Clarification
            elif action == "clarification":

                st.warning(workflow_result["message"])

      

        
    except Exception as e:
        st.error(f"Unable to read dataset: {e}")
else:
    st.info("Upload a CSV or Excel dataset to begin.")
