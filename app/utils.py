from typing import Dict, Any
import pandas as pd

EXPECTED_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "tenure_years", "spend_per_month"
]

def customer_to_dataframe(customer: Dict[str, Any]) -> pd.DataFrame:
    missing = [c for c in EXPECTED_COLUMNS if c not in customer]
    if missing:
        raise ValueError(f"Missing customer fields: {missing}")
    row = {c: customer[c] for c in EXPECTED_COLUMNS}
    df = pd.DataFrame([row])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df
