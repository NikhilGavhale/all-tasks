# Steps 2-3: Data cleaning and exploratory data analysis
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

# %% Step 2a: profile the raw file
raw = pd.read_csv("data/raw/loan_train.csv")
print("Raw shape:", raw.shape, "| duplicates:", raw.duplicated().sum())
missing = raw.isna().sum()
print("Missing values:\n", missing[missing > 0].to_string())

fig, ax = plt.subplots(figsize=(9, 5))
missing[missing > 0].sort_values().plot.barh(ax=ax, color="#C44E52")
ax.set_title("Missing values per column (raw data)"); ax.set_xlabel("Rows missing")
plt.tight_layout(); plt.savefig(OUT / "01_missing_values.png", dpi=150); plt.close()

# %% Step 2b: clean
clean = raw.drop_duplicates().drop(columns="Loan_ID")
clean["Dependents"] = clean["Dependents"].replace("3+", "3").astype(float)
clean["Loan_Status"] = clean["Loan_Status"].map({"Y": 1, "N": 0}).astype(int)
# Missing values are NOT filled here: imputation happens inside the model pipeline,
# fitted on training data only, so test-set information cannot leak into training.
clean.to_csv("data/processed/loan_clean.csv", index=False)
print("\nClean shape:", clean.shape, "| target balance:", clean["Loan_Status"].value_counts().to_dict())
print("Baseline accuracy (always predict approved):", round(clean["Loan_Status"].mean() * 100, 1), "%")

# %% Step 3: EDA - who gets approved?
def rate_chart(ax, col, title, labels=None):
    rates = clean.groupby(col)["Loan_Status"].agg(["mean", "size"])
    idx = [labels.get(i, i) for i in rates.index] if labels else rates.index.astype(str)
    ax.bar(idx, rates["mean"] * 100, color="#4C72B0")
    for i, (r, n) in enumerate(zip(rates["mean"], rates["size"])):
        ax.text(i, r * 100 + 1, f"{r:.0%}\n(n={n})", ha="center", fontsize=9)
    ax.set_ylim(0, 110); ax.set_ylabel("Approval rate (%)"); ax.set_title(title)

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
rate_chart(axes[0, 0], "Credit_History", "Approval rate by credit history", {1.0: "Meets guidelines", 0.0: "Does not"})
rate_chart(axes[0, 1], "Property_Area", "Approval rate by property area")
rate_chart(axes[1, 0], "Education", "Approval rate by education")
rate_chart(axes[1, 1], "Married", "Approval rate by marital status")
plt.tight_layout(); plt.savefig(OUT / "02_approval_rates.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(9, 6))
sns.scatterplot(data=clean, x="ApplicantIncome", y="LoanAmount", hue="Loan_Status",
                palette={1: "#55A868", 0: "#C44E52"}, alpha=0.7, s=45, ax=ax)
ax.set_xscale("log"); ax.set_title("Applicant income vs loan amount (green = approved)")
ax.legend(title="Approved", labels=["No", "Yes"])
plt.tight_layout(); plt.savefig(OUT / "03_income_vs_loan.png", dpi=150); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.histplot(np.log1p(clean["ApplicantIncome"]), bins=40, ax=axes[0], color="#4C72B0")
axes[0].set_title("Applicant income (log scale): right-skewed")
sns.histplot(clean["LoanAmount"].dropna(), bins=40, ax=axes[1], color="#DD8452")
axes[1].set_title("Loan amount (thousands $)")
plt.tight_layout(); plt.savefig(OUT / "04_distributions.png", dpi=150); plt.close()

num = clean[["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History", "Loan_Status"]]
corr = num.corr(min_periods=100)["Loan_Status"].drop("Loan_Status").sort_values()
print("\nCorrelation of numeric features with approval:\n", corr.round(3).to_string())
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(corr.index, corr.values, color=["#C44E52" if v < 0 else "#55A868" for v in corr.values])
ax.set_title("Correlation of numeric features with loan approval"); ax.set_xlabel("Pearson r")
plt.tight_layout(); plt.savefig(OUT / "05_correlation_with_approval.png", dpi=150); plt.close()

print("\nApproval rate by credit history:\n", clean.groupby("Credit_History")["Loan_Status"].mean().round(3).to_string())
print("Approval rate by property area:\n", clean.groupby("Property_Area")["Loan_Status"].mean().round(3).to_string())
