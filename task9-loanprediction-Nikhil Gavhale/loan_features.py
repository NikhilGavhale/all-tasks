"""Feature engineering shared by training (03_train_model.py) and the deployed app.

Keeping this logic in one place means the app turns form inputs into features
exactly the way the model was trained.
"""
import numpy as np
import pandas as pd

NUM_COLS = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term",
            "Credit_History", "Dependents", "credit_history_missing",
            "log_total_income", "loan_to_income"]
CAT_COLS = ["Gender", "Married", "Education", "Self_Employed", "Property_Area"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw application fields into model features. Does not impute; the model pipeline does."""
    out = df.copy()
    out["Dependents"] = out["Dependents"].replace("3+", "3").astype(float)
    out["credit_history_missing"] = out["Credit_History"].isna().astype(int)
    total_income = out["ApplicantIncome"] + out["CoapplicantIncome"]
    out["log_total_income"] = np.log1p(total_income)
    out["loan_to_income"] = (out["LoanAmount"] / total_income).replace([np.inf, -np.inf], np.nan)
    return out
