
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200


def test_low_risk_prediction():
    response = client.post("/predict", json={
        "monthly_income": 50000,
        "loan_amount": 300000,
        "loan_duration": 24,
        "monthly_emi": 15000,
        "age": 28,
        "employment_type": "Salaried",
        "credit_history": "Good",
        "existing_loans": 1
    })

    assert response.status_code == 200
    assert response.json()["credit_risk"] == "Low Risk"


def test_high_risk_prediction():
    response = client.post("/predict", json={
        "monthly_income": 20000,
        "loan_amount": 500000,
        "loan_duration": 24,
        "monthly_emi": 12000,
        "age": 28,
        "employment_type": "Self-Employed",
        "credit_history": "Poor",
        "existing_loans": 4
    })

    assert response.status_code == 200
    assert response.json()["credit_risk"] == "High Risk"


def test_invalid_employment_type():
    response = client.post("/predict", json={
        "monthly_income": 50000,
        "loan_amount": 300000,
        "loan_duration": 24,
        "monthly_emi": 15000,
        "age": 28,
        "employment_type": "Unknown",
        "credit_history": "Good",
        "existing_loans": 1
    })

    assert response.status_code == 400
