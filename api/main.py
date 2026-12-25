
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import joblib

app = FastAPI(
    title="Indian Credit Risk Prediction API",
    description="Indian Rupee Based Credit Risk Assessment System",
    version="2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "models/indian_credit_risk_model.pkl"

try:
    model = joblib.load(MODEL_PATH)
    print("Indian Credit Risk Model loaded successfully.")
except Exception as e:
    model = None
    print("Model loading error:", e)


class ApplicantData(BaseModel):
    monthly_income: float = Field(gt=0)
    loan_amount: float = Field(gt=0)
    loan_duration: int = Field(gt=0)
    monthly_emi: float = Field(gt=0)
    age: int = Field(ge=18, le=100)
    employment_type: str
    credit_history: str
    existing_loans: int = Field(ge=0)


@app.get("/")
def home():
    return {
        "message": "Indian Credit Risk Prediction API is running",
        "model_loaded": model is not None
    }


@app.post("/predict")
def predict(data: ApplicantData):

    if model is None:
        raise HTTPException(
            status_code=500,
            detail="Model could not be loaded."
        )

    if data.employment_type not in ["Salaried", "Self-Employed"]:
        raise HTTPException(status_code=400, detail="Invalid employment type")

    if data.credit_history not in ["Good", "Average", "Poor"]:
        raise HTTPException(status_code=400, detail="Invalid credit history")

    input_data = pd.DataFrame([data.model_dump()])

    prediction = int(model.predict(input_data)[0])
    probabilities = model.predict_proba(input_data)[0]

    risk = "High Risk" if prediction == 1 else "Low Risk"

    return {
        "prediction": prediction,
        "credit_risk": risk,
        "low_risk_probability": round(float(probabilities[0]) * 100, 2),
        "high_risk_probability": round(float(probabilities[1]) * 100, 2),
        "monthly_income": data.monthly_income,
        "loan_amount": data.loan_amount,
        "currency": "INR"
    }
