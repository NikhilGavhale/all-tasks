# Task 9: End-to-End Data Science Project (Loan Approval Predictor)

**Synent Technologies – Data Science Internship** · **Candidate:** Your Name · **Level:** Advanced

## Problem Statement
Loan decisions take time, and applicants often do not know their odds. This project builds a model that estimates the chance of a loan being approved from an application's details, and deploys it as a simple web app.

## Dataset
| Item | Detail |
|---|---|
| Name | Loan approval dataset (Analytics Vidhya training file) |
| Source | GitHub mirror: smit-V/Loan-Status-Prediction |
| File | `data/raw/loan_train.csv` (downloaded by `01_collect.py`) |
| Size | 614 applications × 13 columns |
| Target | `Loan_Status` (Y = approved, N = rejected). 422 approved (69%), 192 rejected |
| Missing values | Credit_History 50 · Self_Employed 32 · LoanAmount 22 · Dependents 15 · Gender 13 · Loan_Amount_Term 14 · Married 3 |
| Fingerprint | SHA-256 `8c2cc67a…c80ca8` (printed by `01_collect.py`) |

## Workflow

**1. Data collection** (`01_collect.py`). Downloads the file and records its SHA-256 fingerprint, so the exact data version can be verified.

**2. Cleaning** (`02_clean_and_eda.py`). Removes duplicates (none found), drops the `Loan_ID` identifier, converts the target to 1/0, and turns "3+" dependents into 3. Missing values are **not** filled here. They are imputed inside the model pipeline, using training data only, so no test information leaks into training.

**3. EDA** (`02_clean_and_eda.py`). Charts of approval rates by credit history, property area, education and marital status, plus income and loan distributions.

**4. Model building** (`03_train_model.py`). A stratified 80/20 split. Logistic Regression, Random Forest and a majority-class baseline are compared with 5-fold cross-validation on the training data. The Random Forest is selected on ROC-AUC, and the test set is used once for the final scores.

**5. Deployment** (`app.py`). A Streamlit form takes an applicant's details and returns an approval probability. Feature engineering is shared with training through `loan_features.py`, so the app processes inputs exactly as the model was trained.

## Key Findings
- **Credit history dominates.** Applicants who meet credit guidelines are approved 80% of the time, against 8% for those who do not.
- **Property area matters somewhat.** Semiurban areas have the highest approval rate (77%), Rural the lowest (61%).
- **Income and loan amount on their own** barely predict approval. Their correlations with approval are close to zero.

## Model Results

Cross-validation (training data only):

| Model | CV accuracy | CV F1 | CV ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.733 | 0.810 | 0.728 ± 0.096 |
| **Random Forest (selected)** | **0.739** | **0.818** | **0.768 ± 0.074** |
| Majority-class baseline | 0.686 | 0.814 | 0.500 |

Final test set (123 applications, untouched until the final evaluation):

| Metric | Score |
|---|---|
| Accuracy | 0.846 (baseline 0.691) |
| Precision (approved) | 0.912 |
| Recall (approved) | 0.859 |
| F1 | 0.885 |
| ROC-AUC | 0.868 |

The model beats the baseline by about 15 points on accuracy. Its most important input is credit history, followed by co-applicant income and loan amount.

![Model evaluation](outputs/06_model_evaluation.png)

## Responsible Use
- **Gender and marital status are model inputs.** In real lending, using them to decide loans is discriminatory and often illegal. Remove them and audit the model for fairness before any real use.
- **This is a learned pattern, not a credit decision.** The dataset has only 614 applications, and the cross-validation scores vary widely (ROC-AUC ± 0.07). The probabilities are not calibrated for real decisions.
- **The model reproduces past decisions.** If past decisions were biased, the model learns the bias.

## Limitations
- The dataset is small, and the test set has only 123 rows, so test scores carry noise.
- The app runs locally. To host it publicly, deploy the repository on Streamlit Community Cloud.
- The 50 applications with unknown credit history are used in training but left out of the EDA charts.

## Project Structure
```
synent-task9-loanprediction-yourname/
├── README.md
├── requirements.txt
├── 01_collect.py          # Step 1: data collection
├── 02_clean_and_eda.py    # Steps 2-3: cleaning and EDA
├── 03_train_model.py      # Step 4: model building and evaluation
├── loan_features.py       # shared feature engineering
├── app.py                 # Step 5: Streamlit deployment
├── test_app.py            # automated tests for the app
├── data/
│   ├── raw/loan_train.csv
│   └── processed/loan_clean.csv
├── model/loan_model.joblib
└── outputs/*.png and *.json / *.csv
```

## How to Run
```bash
pip install -r requirements.txt
python 01_collect.py
python 02_clean_and_eda.py
python 03_train_model.py
streamlit run app.py          # opens at http://localhost:8501
python test_app.py            # automated checks for the app
```

## Requirements Checklist
- [x] Data collection
- [x] Data cleaning
- [x] EDA
- [x] Feature selection and train/test split
- [x] Model training and evaluation (accuracy, F1, ROC-AUC)
- [x] Fully deployed project with user input → prediction output
- [x] Simple UI
