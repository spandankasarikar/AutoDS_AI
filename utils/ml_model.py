
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score



#train classification model
def train_classification_model(df, target_column):

    # Separate features and target
    data = df.dropna(subset=[target_column]).copy()

    X = data.drop(columns=[target_column])
    y = data[target_column]
    if X.shape[1] == 0:
        raise ValueError("No feature columns available.")

    # Check dataset
    if len(data) < 10:
        raise ValueError("At least 10 rows are required.")

    if y.nunique() < 2:
        raise ValueError("Target needs at least 2 classes.")

    # Identify column types
    numeric_columns = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Preprocessing for numerical features
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    # Preprocessing for categorical features
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_transformer, numeric_columns),
        ("categorical", categorical_transformer, categorical_columns)
    ])

    # Split before fitting preprocessing
    
    # Check whether stratification is possible
    class_counts = y.value_counts()

    test_size = max(
        int(__import__("math").ceil(len(y) * 0.2)),
        y.nunique()
    )
    if test_size >= len(y):
        raise ValueError(
            "Too many unique target values for classification. "
            "Choose a categorical target such as Survived."
        )

    train_size = len(y) - test_size

    can_stratify = (
        class_counts.min() >= 2
        and test_size >= y.nunique()
        and train_size >= y.nunique()
    )

    if can_stratify:
        stratify_target = y
    else:
        stratify_target = None

    # Split training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=stratify_target
    )



    # Create ML pipeline
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    # Train model
    model.fit(X_train, y_train)

    # Make predictions
    predictions = model.predict(X_test)

    # Evaluate
    accuracy = accuracy_score(y_test, predictions)

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    
    # Calculate additional evaluation metrics
    class_labels = model.classes_

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=class_labels
    )

    report = classification_report(
        y_test,
        predictions,
        labels=class_labels,
        output_dict=True,
        zero_division=0
    )

    return {
        "model": model,
        "accuracy": accuracy,
        "f1_score": f1,
        "confusion_matrix": cm,
        "classification_report": report,
        "class_labels": class_labels
    }




#train regression model
def train_regression_model(df, target_column):

    # Remove rows with missing target values
    data = df.dropna(subset=[target_column]).copy()

    X = data.drop(columns=[target_column])
    y = pd.to_numeric(data[target_column], errors="coerce")

    # Keep rows with valid numerical targets
    valid_rows = y.notna()
    X = X.loc[valid_rows]
    y = y.loc[valid_rows]

    if len(y) < 10:
        raise ValueError("At least 10 valid rows are required.")

    if X.shape[1] == 0:
        raise ValueError("No feature columns available.")

    # Identify numerical and categorical columns
    numeric_columns = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    if not numeric_columns and not categorical_columns:
        raise ValueError("No supported feature columns found.")

    # Preprocessing
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_transformer, numeric_columns),
        ("categorical", categorical_transformer, categorical_columns)
    ])

    # Split data for regression
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )
    


    # Build regression pipeline
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            random_state=42
        ))
    ])

    # Train and predict
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    # Evaluate
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    return {
        "model": model,
        "mae": mae,
        "r2_score": r2
    }

