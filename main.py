
from pathlib import Path
import joblib

MODEL_PATH = Path("models/indian_credit_risk_model.pkl")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Indian Credit Risk model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

print("Indian Credit Risk Prediction System")
print("Model loaded successfully!")
print("Model:", MODEL_PATH)
print("Ready for predictions through FastAPI.")
