
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

# Load Indian synthetic credit-risk dataset
file_path = "data/indian/indian_credit_data.csv"
df = pd.read_csv(file_path)

# Remove target column for feature drift analysis
X = df.drop(columns=["credit_risk"])

# Split data into reference and current datasets
reference_data, current_data = train_test_split(
    X,
    test_size=0.2,
    random_state=42
)

# Create Evidently data drift report
report = Report(
    metrics=[
        DataDriftPreset()
    ]
)

# Run drift analysis
report.run(
    reference_data=reference_data,
    current_data=current_data
)

# Create monitoring folder if it does not exist
os.makedirs("monitoring", exist_ok=True)

# Save HTML report
report.save_html("monitoring/data_drift_report.html")

print("Evidently monitoring report generated successfully!")
print("Report saved at: monitoring/data_drift_report.html")