# Step 4: Model building - compare candidates with cross-validation, test once, save the best
import warnings
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             classification_report, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from loan_features import CAT_COLS, NUM_COLS, build_features

warnings.filterwarnings("ignore")
OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
Path("model").mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

# %% Data and split (stratified so both classes appear in the same proportions)
data = pd.read_csv("data/processed/loan_clean.csv")
X, y = data.drop(columns="Loan_Status"), data["Loan_Status"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print(f"Train: {len(X_train)} | Test: {len(X_test)} | approval rate (train): {y_train.mean():.2f}")

# %% Preprocessing lives inside the pipeline, so imputation is fitted on training folds only
preprocess = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM_COLS),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore")), CAT_COLS),
])


def make_pipe(model):
    return Pipeline([("features", FunctionTransformer(build_features)),
                     ("prep", preprocess),
                     ("model", model)])


candidates = {
    "Logistic Regression": make_pipe(LogisticRegression(max_iter=1000, class_weight="balanced")),
    "Random Forest": make_pipe(RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                      class_weight="balanced", n_jobs=-1, random_state=42)),
    "Majority-class baseline": make_pipe(DummyClassifier(strategy="most_frequent")),
}

# %% Model selection with 5-fold stratified cross-validation on the training set only
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for name, pipe in candidates.items():
    scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["accuracy", "f1", "roc_auc"], n_jobs=-1)
    rows.append({"model": name,
                 "CV accuracy": scores["test_accuracy"].mean(),
                 "CV F1": scores["test_f1"].mean(),
                 "CV ROC-AUC": scores["test_roc_auc"].mean(),
                 "CV ROC-AUC std": scores["test_roc_auc"].std()})
cv_table = pd.DataFrame(rows).set_index("model").round(3)
print("\nCross-validation (train only):\n", cv_table.to_string())
best_name = cv_table.drop("Majority-class baseline")["CV ROC-AUC"].idxmax()
print("Selected model:", best_name)

# %% One final evaluation on the untouched test set
final = candidates[best_name].fit(X_train, y_train)
pred = final.predict(X_test)
prob = final.predict_proba(X_test)[:, 1]
test_metrics = {
    "accuracy": accuracy_score(y_test, pred),
    "precision (approved)": precision_score(y_test, pred),
    "recall (approved)": recall_score(y_test, pred),
    "F1": f1_score(y_test, pred),
    "ROC-AUC": roc_auc_score(y_test, prob),
}
baseline_acc = accuracy_score(y_test, candidates["Majority-class baseline"].fit(X_train, y_train).predict(X_test))
print(f"\nTest metrics for {best_name}:")
for k, v in test_metrics.items():
    print(f"  {k:>22}: {v:.3f}")
print(f"  {'baseline accuracy':>22}: {baseline_acc:.3f}")
print("\n" + classification_report(y_test, pred, target_names=["Rejected", "Approved"]))

# Charts
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Rejected", "Approved"],
                                        cmap="Blues", ax=axes[0])
axes[0].set_title(f"Confusion matrix (test set): {best_name}")
RocCurveDisplay.from_predictions(y_test, prob, ax=axes[1], name=best_name)
axes[1].plot([0, 1], [0, 1], "k--", lw=1)
axes[1].set_title("ROC curve (test set)")
plt.tight_layout(); plt.savefig(OUT / "06_model_evaluation.png", dpi=150); plt.close()

perm = permutation_importance(final, X_test, y_test, n_repeats=10, random_state=42,
                              scoring="roc_auc", n_jobs=-1)
imp = pd.Series(perm.importances_mean, index=X_test.columns).sort_values()
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.barh(imp.index, imp.values, color="#4C72B0")
ax.set_title(f"Which inputs matter most? Permutation importance ({best_name})")
ax.set_xlabel("Drop in ROC-AUC when the input is shuffled")
plt.tight_layout(); plt.savefig(OUT / "07_feature_importance.png", dpi=150); plt.close()
print("\nTop inputs by permutation importance:\n", imp.sort_values(ascending=False).head(6).round(3).to_string())

# %% Save the model and metrics for deployment
cv_table.to_csv(OUT / "cv_model_comparison.csv")
joblib.dump(final, "model/loan_model.joblib", compress=3)
with open(OUT / "test_metrics.json", "w") as f:
    json.dump({"model": best_name, **{k: round(v, 4) for k, v in test_metrics.items()},
               "baseline_accuracy": round(baseline_acc, 4)}, f, indent=2)
print("\nSaved model to model/loan_model.joblib:", round(Path("model/loan_model.joblib").stat().st_size / 1024), "KB")
