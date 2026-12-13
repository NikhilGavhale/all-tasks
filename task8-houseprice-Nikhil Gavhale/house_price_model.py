# Task 8: Machine Learning Model - California house prices (regression)
# Input : data/housing.csv (20,640 California districts, 1990 census)
# Output: outputs/*.png and outputs/model_results.csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")
TARGET = "median_house_value"
BASE_NUM = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms",
            "population", "households", "median_income"]
ENGINEERED = ["rooms_per_household", "bedrooms_per_room", "population_per_household"]
ALL_NUM = BASE_NUM + ENGINEERED
CAT = ["ocean_proximity"]

# %% 1. Load and check
df = pd.read_csv("data/housing.csv")
print("Shape:", df.shape, "| duplicates:", df.duplicated().sum())
print("Missing values:", df.isna().sum()[lambda s: s > 0].to_dict())
print("Ocean proximity:", df["ocean_proximity"].value_counts().to_dict())
print("Rows with price capped at $500,001:", int((df[TARGET] >= 500001).sum()))

# %% 2. Feature engineering: ratios describe districts better than raw counts
df["rooms_per_household"] = df["total_rooms"] / df["households"]
df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]  # NaN where bedrooms are missing; imputed in pipeline
df["population_per_household"] = df["population"] / df["households"]

X = df[ALL_NUM + CAT]
y = df[TARGET]

# %% 3. Feature selection check: correlation of each numeric feature with the target
corr = df[ALL_NUM].corrwith(y).sort_values()
print("\nCorrelation with median house value:\n", corr.round(3).to_string())
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(corr.index, corr.values, color=["#C44E52" if v < 0 else "#4C72B0" for v in corr.values])
ax.set_title("Correlation of each feature with median house value"); ax.set_xlabel("Pearson r")
plt.tight_layout(); plt.savefig(OUT / "02_correlation_with_target.png", dpi=150); plt.close()

# %% 4. Charts of the data
fig, ax = plt.subplots(figsize=(9, 5))
sns.histplot(y, bins=60, ax=ax, color="#4C72B0")
ax.set_title("Distribution of median house value (note the spike at the $500k cap)")
ax.set_xlabel("Median house value (USD)")
plt.tight_layout(); plt.savefig(OUT / "01_target_distribution.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(9, 7))
sc = ax.scatter(df["longitude"], df["latitude"], c=y, cmap="viridis", s=4, alpha=0.6)
fig.colorbar(sc, ax=ax, label="Median house value (USD)")
ax.set_title("Where expensive houses are: price by location"); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
plt.tight_layout(); plt.savefig(OUT / "03_geo_price_map.png", dpi=150); plt.close()

# %% 5. Train / test split (test set is only used once, for final scores)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTrain rows: {len(X_train):,} | Test rows: {len(X_test):,}")


def make_preprocessor(num_cols):
    """Impute missing numbers with the training median, scale them, and one-hot encode location type."""
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])


# %% 6. Tune the decision tree depth with 5-fold cross-validation on the training set only
tree_search = GridSearchCV(
    make_pipeline(make_preprocessor(ALL_NUM), DecisionTreeRegressor(random_state=42)),
    param_grid={"decisiontreeregressor__max_depth": [4, 6, 8, 10, 12, 15, None]},
    cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1)
tree_search.fit(X_train, y_train)
best_depth = tree_search.best_params_["decisiontreeregressor__max_depth"]
print("Best decision tree max_depth:", best_depth)

# %% 7. Compare models: cross-validated RMSE on train, then one final test score
models = {
    "Linear Regression": make_pipeline(make_preprocessor(ALL_NUM), LinearRegression()),
    "Decision Tree": make_pipeline(make_preprocessor(ALL_NUM),
                                   DecisionTreeRegressor(max_depth=best_depth, random_state=42)),
    "Random Forest": make_pipeline(make_preprocessor(ALL_NUM),
                                   RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                                         n_jobs=-1, random_state=42)),
}
rows, preds = [], {}
for name, model in models.items():
    cv_rmse = -cross_val_score(model, X_train, y_train, cv=5,
                               scoring="neg_root_mean_squared_error", n_jobs=-1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    preds[name] = pred
    rows.append({
        "model": name,
        "CV RMSE (train)": round(cv_rmse.mean()),
        "CV RMSE std": round(cv_rmse.std()),
        "Test RMSE": round(np.sqrt(mean_squared_error(y_test, pred))),
        "Test MAE": round(mean_absolute_error(y_test, pred)),
        "Test R2": round(r2_score(y_test, pred), 3),
        "Within 10% of price (%)": round(np.mean(np.abs(pred - y_test) / y_test <= 0.10) * 100, 1),
    })
results = pd.DataFrame(rows).set_index("model")
print("\nModel results:\n", results.to_string())
results.to_csv(OUT / "model_results.csv")
best_name = results["Test RMSE"].idxmin()
print("Best model by test RMSE:", best_name)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
results["Test RMSE"].plot(kind="bar", ax=axes[0], rot=0, color="#4C72B0")
axes[0].set_title("Test RMSE (USD, lower is better)"); axes[0].set_xlabel("")
results["Test R2"].plot(kind="bar", ax=axes[1], rot=0, color="#55A868")
axes[1].set_title("Test R² (higher is better)"); axes[1].set_xlabel("")
plt.tight_layout(); plt.savefig(OUT / "04_model_comparison.png", dpi=150); plt.close()

# %% 8. Does feature engineering help? Random Forest with and without the three ratios
ablation = make_pipeline(make_preprocessor(BASE_NUM), RandomForestRegressor(
    n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=42))
ablation.fit(X_train[BASE_NUM + CAT], y_train)
abl_rmse = np.sqrt(mean_squared_error(y_test, ablation.predict(X_test[BASE_NUM + CAT])))
full_rmse = results.loc["Random Forest", "Test RMSE"]
print(f"\nRandom Forest test RMSE without engineered features: {abl_rmse:,.0f}")
print(f"Random Forest test RMSE with engineered features:    {full_rmse:,.0f}")

# %% 9. Diagnostics for the best model
best = models[best_name]
pred_best = preds[best_name]
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(y_test, pred_best, s=6, alpha=0.4)
lims = [0, 520000]
ax.plot(lims, lims, "r--", lw=1.5, label="Perfect prediction")
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_title(f"Actual vs predicted: {best_name}"); ax.set_xlabel("Actual (USD)"); ax.set_ylabel("Predicted (USD)")
ax.legend()
plt.tight_layout(); plt.savefig(OUT / "05_actual_vs_predicted.png", dpi=150); plt.close()

resid = y_test - pred_best
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
sns.histplot(resid, bins=60, ax=axes[0], color="#8172B2")
axes[0].set_title("Residuals (actual minus predicted)"); axes[0].set_xlabel("USD")
axes[1].scatter(pred_best, resid, s=5, alpha=0.4)
axes[1].axhline(0, color="red", ls="--")
axes[1].set_title("Residuals vs predicted"); axes[1].set_xlabel("Predicted (USD)"); axes[1].set_ylabel("Residual (USD)")
plt.tight_layout(); plt.savefig(OUT / "06_residuals.png", dpi=150); plt.close()

perm = permutation_importance(best, X_test, y_test, n_repeats=5, random_state=42,
                              n_jobs=-1, scoring="neg_root_mean_squared_error")
imp = pd.Series(perm.importances_mean, index=X_test.columns).sort_values()
print(f"\nPermutation importance ({best_name}, drop in score when feature is shuffled):\n",
      imp.sort_values(ascending=False).round(0).to_string())
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(imp.index, imp.values, color="#4C72B0")
ax.set_title(f"Feature importance: {best_name} (permutation, test set)")
ax.set_xlabel("Increase in RMSE when shuffled (USD)")
plt.tight_layout(); plt.savefig(OUT / "07_feature_importance.png", dpi=150); plt.close()

print("\nSaved:", sorted(p.name for p in OUT.iterdir()))
