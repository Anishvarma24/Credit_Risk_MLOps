
import os
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

# Load synthetic Indian dataset
df = pd.read_csv("data/indian/indian_credit_data.csv")

X = df.drop("credit_risk", axis=1)
y = df["credit_risk"]

categorical_features = ["employment_type", "credit_history"]

numerical_features = [
    "monthly_income",
    "loan_amount",
    "loan_duration",
    "monthly_emi",
    "age",
    "existing_loans",
]

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
])

# Model pipeline
max_iter = 1000
class_weight = "balanced"

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=max_iter,
        class_weight=class_weight
    )),
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

acc = accuracy_score(y_test, predictions)
prec_0 = precision_score(y_test, predictions, pos_label=0)
rec_0 = recall_score(y_test, predictions, pos_label=0)
f1_0 = f1_score(y_test, predictions, pos_label=0)

prec_1 = precision_score(y_test, predictions, pos_label=1)
rec_1 = recall_score(y_test, predictions, pos_label=1)
f1_1 = f1_score(y_test, predictions, pos_label=1)

print("Model Training Completed!")
print("Accuracy (Synthetic Data):", acc)
print(classification_report(y_test, predictions))

# Optional MLflow tracking
if os.getenv("CI") != "true":
    mlflow.set_experiment("Indian_Credit_Risk_Prediction")

    with mlflow.start_run(run_name="LogisticRegression_INR_Baseline"):
        mlflow.log_param("dataset_source", "synthetic_indian_rupee_dataset")
        mlflow.log_param("total_records", len(df))
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("max_iter", max_iter)
        mlflow.log_param("class_weight", class_weight)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)

        mlflow.log_metric("test_accuracy", round(acc, 4))
        mlflow.log_metric("low_risk_precision", round(prec_0, 4))
        mlflow.log_metric("low_risk_recall", round(rec_0, 4))
        mlflow.log_metric("low_risk_f1", round(f1_0, 4))
        mlflow.log_metric("high_risk_precision", round(prec_1, 4))
        mlflow.log_metric("high_risk_recall", round(rec_1, 4))
        mlflow.log_metric("high_risk_f1", round(f1_1, 4))

        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name="IndianCreditRiskModel",
        )

# Save model locally for FastAPI and CI
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/indian_credit_risk_model.pkl")

print("Indian Credit Risk Model Saved Successfully!")
