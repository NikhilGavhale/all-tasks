# Task 6: Customer Segmentation - Mall Customers (K-Means)
# Input : data/mall_customers.csv
# Output: outputs/*.png and outputs/customer_segments.csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

# %% 1. Load and preprocess
raw = pd.read_csv("data/mall_customers.csv")
print("Shape:", raw.shape, "| missing:", int(raw.isna().sum().sum()), "| duplicates:", raw.duplicated().sum())
df = raw.rename(columns={"CustomerID": "customer_id", "Genre": "gender", "Age": "age",
                         "Annual Income (k$)": "income_k", "Spending Score (1-100)": "spending_score"})
df["gender_female"] = (df["gender"] == "Female").astype(int)
print(df.describe().round(1).to_string())

# K-Means uses distances, so features must be on the same scale
features = ["income_k", "spending_score"]
scaler = StandardScaler()
X = scaler.fit_transform(df[features])

# %% 2. Choose the number of clusters (elbow + silhouette)
ks = list(range(2, 11))
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X, km.labels_))
search = pd.DataFrame({"k": ks, "inertia": np.round(inertia, 1), "silhouette": np.round(sil, 3)})
print("\nK search:\n", search.to_string(index=False))
best_k = ks[int(np.argmax(sil))]
print("Best k by silhouette:", best_k)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(ks, inertia, marker="o")
ax[0].set_title("Elbow method: inertia by k"); ax[0].set_xlabel("k"); ax[0].set_ylabel("Inertia")
ax[1].plot(ks, sil, marker="o", color="darkorange")
ax[1].axvline(best_k, ls="--", color="grey")
ax[1].set_title("Silhouette score by k (higher is better)"); ax[1].set_xlabel("k")
plt.tight_layout(); plt.savefig(OUT / "01_choosing_k.png", dpi=150); plt.close()

# %% 3. Fit the final model
km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X)
df["cluster"] = km.labels_

# Profile each cluster in original units
profile = df.groupby("cluster").agg(
    customers=("customer_id", "size"),
    avg_age=("age", "mean"),
    avg_income_k=("income_k", "mean"),
    avg_spending=("spending_score", "mean"),
    pct_female=("gender_female", "mean"),
).round(1)
profile["pct_female"] = (profile["pct_female"] * 100).round(0)

# Name each cluster by where it sits relative to the overall averages
mean_inc, mean_spd = df["income_k"].mean(), df["spending_score"].mean()
std_inc, std_spd = df["income_k"].std(), df["spending_score"].std()

def label(row):
    inc_z = (row["avg_income_k"] - mean_inc) / std_inc
    spd_z = (row["avg_spending"] - mean_spd) / std_spd
    if abs(inc_z) < 0.3 and abs(spd_z) < 0.3:
        return "Average: middle income, middle spend"
    if inc_z > 0 and spd_z > 0:
        return "Target: high income, high spend"
    if inc_z > 0:
        return "Careful: high income, low spend"
    if spd_z > 0:
        return "Impulsive: low income, high spend"
    return "Disengaged: low income, low spend"

profile["segment"] = profile.apply(label, axis=1)
df["segment"] = df["cluster"].map(profile["segment"])
print("\nSegment profiles:\n", profile.to_string())

# %% 4. Visualise the clusters
centers = scaler.inverse_transform(km.cluster_centers_)
fig, ax = plt.subplots(figsize=(10, 7))
sns.scatterplot(data=df, x="income_k", y="spending_score", hue="segment", palette="Set2", s=80, ax=ax)
ax.scatter(centers[:, 0], centers[:, 1], marker="X", s=250, c="black", label="Centroid")
ax.set_title(f"Customer segments (K-Means, k={best_k})")
ax.set_xlabel("Annual income (k$)"); ax.set_ylabel("Spending score (1-100)")
ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
plt.tight_layout(); plt.savefig(OUT / "02_segments_income_vs_spending.png", dpi=150); plt.close()

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, col, title in zip(axes, ["avg_age", "avg_income_k", "avg_spending"],
                          ["Average age", "Average income (k$)", "Average spending score"]):
    sns.barplot(x=profile["segment"].str.split(":").str[0], y=profile[col],
                hue=profile["segment"].str.split(":").str[0], legend=False, palette="Set2", ax=ax)
    ax.set_title(title); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=20)
plt.tight_layout(); plt.savefig(OUT / "03_segment_profiles.png", dpi=150); plt.close()

g = sns.pairplot(df[["age", "income_k", "spending_score", "segment"]], hue="segment", palette="Set2",
                 corner=True, height=2.2)
g.savefig(OUT / "04_pairplot_by_segment.png", dpi=150)
plt.close("all")

# %% 5. Sensitivity check: add age as a third feature
X3 = StandardScaler().fit_transform(df[["age", "income_k", "spending_score"]])
km3 = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X3)
print(f"\nSilhouette with age included (k={best_k}): {silhouette_score(X3, km3.labels_):.3f}")

# %% 6. Save customer-level output
df[["customer_id", "gender", "age", "income_k", "spending_score", "segment"]].to_csv(
    OUT / "customer_segments.csv", index=False)
print("Saved:", sorted(p.name for p in OUT.iterdir()))
