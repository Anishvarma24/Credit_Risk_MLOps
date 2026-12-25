# Indian Credit Risk Prediction System

## Project Overview
An end-to-end Machine Learning and MLOps application that predicts the credit risk of Indian loan applicants.

## Team Member
- KUTCHARLAPATI ANISH VARMA

## Dataset
Synthetic Indian Credit Risk Dataset
- Total records: 2,000
- Input features: 8
- Target: credit_risk
- 0 = Low Risk
- 1 = High Risk

## Machine Learning Model
- Algorithm: Logistic Regression
- Numerical preprocessing: StandardScaler
- Categorical preprocessing: OneHotEncoder
- Training: 80%
- Testing: 20%
- Random State: 42
- Class Weight: Balanced

## Model Performance

| Metric | Result |
|---|---:|
| Dataset Records | 2,000 |
| Test Records | 400 |
| Accuracy | 88% |
| Low Risk Precision | 92% |
| High Risk Precision | 83% |
| Low Risk Recall | 88% |
| High Risk Recall | 88% |

## Technologies
- Python 3.11
- Pandas and NumPy
- Scikit-learn
- MLflow
- DVC and DagsHub
- FastAPI
- Docker
- Evidently AI
- Git and GitHub Actions
- HTML, CSS and JavaScript

## MLOps Architecture

```text
Indian Credit Dataset
        |
        v
    DVC / DagsHub
        |
        v
  Data Processing
        |
        v
  Model Training
        |
        v
  Model Evaluation
        |
        v
      MLflow
        |
        v
  Model Registry
        |
        v
     FastAPI
        |
        v
  Web Frontend
  ```
### Additional Components
- Data Drift Monitoring
- Model Retraining
- Docker Containerization
- GitHub Actions CI

## Model Management
- MLflow Experiment: Indian_Credit_Risk_Prediction
- Registered Model: IndianCreditRiskModel
- Latest registered version: 3
- Model file: models/indian_credit_risk_model.pkl

## Testing
- Home endpoint: Passed
- Low Risk prediction: Passed
- High Risk prediction: Passed
- Invalid employment type: Passed

**Total: 4/4 tests passed.**

## Conclusion
This project demonstrates an end-to-end MLOps workflow for Indian credit risk prediction, including dataset versioning, model training, experiment tracking, model registry, API deployment, monitoring, retraining and automated testing.