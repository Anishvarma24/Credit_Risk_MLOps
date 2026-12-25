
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
from sklearn.metrics import accuracy_score, classification_report


# 1. Load Indian dataset
DATA_PATH = "data/indian/indian_credit_data.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

# 2. Separate features and target
X = df.drop("credit_risk", axis=1)
y = df["credit_risk"]

categorical_features = [
    "employment_type",
    "credit_history"
]

numerical_features = [
    "monthly_income",
    "loan_amount",
    "loan_duration",
    "monthly_emi",
    "age",
    "existing_loans"
]

# 3. Preprocessing
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
])

# 4. Model pipeline (same as training script)
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# 5. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 6. Train
print("Retraining Indian Credit Risk Model...")

model.fit(X_train, y_train)

# 7. Evaluate
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("\nRetraining Results")
print("Dataset records:", len(df))
print("Accuracy:", round(accuracy, 4))
print(classification_report(
    y_test,
    predictions,
    target_names=["Low Risk", "High Risk"]
))

# 8. MLflow tracking
if os.getenv("CI") != "true":
    mlflow.set_experiment("Indian_Credit_Risk_Prediction")

    with mlflow.start_run(run_name="Indian_Credit_Risk_Retraining"):
        mlflow.log_param("dataset", "Indian Synthetic Credit Dataset")
        mlflow.log_param("records", len(df))
        mlflow.log_param("model", "Logistic Regression")
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)

        mlflow.log_metric("accuracy", accuracy)

        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name="IndianCreditRiskModel"
        )

# 9. Save updated model
os.makedirs("models", exist_ok=True)

MODEL_PATH = "models/indian_credit_risk_model.pkl"
joblib.dump(model, MODEL_PATH)

print("\nIndian Credit Risk Model saved successfully!")
print("Model path:", MODEL_PATH)
print("Retraining completed!")
