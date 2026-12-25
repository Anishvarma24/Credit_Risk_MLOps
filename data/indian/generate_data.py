
import pandas as pd
import numpy as np

np.random.seed(42)

n = 2000

data = {
    "monthly_income": np.random.randint(15000, 150001, n),
    "loan_amount": np.random.randint(50000, 1500001, n),
    "loan_duration": np.random.randint(6, 61, n),
    "monthly_emi": np.random.randint(2000, 50001, n),
    "age": np.random.randint(21, 61, n),
    "employment_type": np.random.choice(
        ["Salaried", "Self-Employed"], n
    ),
    "credit_history": np.random.choice(
        ["Good", "Average", "Poor"], n
    ),
    "existing_loans": np.random.randint(0, 5, n)
}

df = pd.DataFrame(data)

risk_score = (
    (df["loan_amount"] > df["monthly_income"] * 15).astype(int)
    + (df["monthly_emi"] > df["monthly_income"] * 0.4).astype(int)
    + (df["credit_history"] == "Poor").astype(int)
    + (df["existing_loans"] >= 3).astype(int)
)

df["credit_risk"] = (risk_score >= 2).astype(int)

df.to_csv("data/indian/indian_credit_data.csv", index=False)

print("Indian Credit Dataset created successfully!")
print(df.head())
print("Dataset Shape:", df.shape)
