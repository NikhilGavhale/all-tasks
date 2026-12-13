"""Step 5: Deployment - Streamlit app. Enter an applicant's details, get an approval estimate.

Run locally:  streamlit run app.py
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from loan_features import build_features  # noqa: E402  (needed so the saved pipeline can be loaded)

MODEL_PATH = Path(__file__).parent / "model" / "loan_model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="centered")
st.title("Loan Approval Predictor")
st.write("Enter an applicant's details to estimate how likely a loan is to be approved. "
         "This is a model estimate learned from historical applications, not a credit decision.")

model = load_model()

with st.form("applicant"):
    left, right = st.columns(2)
    with left:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self-employed", ["No", "Yes"])
        property_area = st.selectbox("Property area", ["Urban", "Semiurban", "Rural"])
    with right:
        applicant_income = st.number_input("Applicant monthly income ($)", min_value=0, value=5000, step=100)
        coapplicant_income = st.number_input("Co-applicant monthly income ($)", min_value=0, value=0, step=100)
        loan_amount = st.number_input("Loan amount (thousands $)", min_value=1, value=150, step=10)
        loan_term = st.selectbox("Loan term (months)", [360, 300, 240, 180, 120, 84, 60, 36, 12], index=0)
        credit_history = st.radio("Credit history meets guidelines?", ["Yes", "No"], horizontal=True)
    submitted = st.form_submit_button("Check approval", type="primary")

if submitted:
    applicant = pd.DataFrame([{
        "Gender": gender, "Married": married, "Dependents": dependents, "Education": education,
        "Self_Employed": self_employed, "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income, "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term, "Credit_History": 1.0 if credit_history == "Yes" else 0.0,
        "Property_Area": property_area,
    }])
    probability = float(model.predict_proba(applicant)[0, 1])
    if probability >= 0.5:
        st.success(f"Likely approved: estimated probability {probability:.0%}")
    else:
        st.error(f"Likely not approved: estimated probability {probability:.0%}")
    st.progress(probability, text=f"Approval probability: {probability:.0%}")
    with st.expander("Inputs the model received"):
        st.table(applicant.astype(str).T.rename(columns={0: "value"}))
