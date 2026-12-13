# Task 2: Data Visualization - Iris Dataset
# Input : data/iris.csv
# Output: outputs/*.png (bar, histogram, scatter, feature comparison charts)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
sns.set_theme(style="whitegrid", palette="Set2")

# %% Load and clean
df_raw = pd.read_csv("data/iris.csv")
print("Raw shape:", df_raw.shape, "| exact duplicates:", df_raw.duplicated().sum())
df = df_raw.drop_duplicates().reset_index(drop=True)
df["species"] = df["species"].str.capitalize()
print("Shape after removing duplicate:", df.shape)
print(df["species"].value_counts().to_dict())
print(df.describe().round(2).to_string())

# %% 1. Bar chart: mean of each feature per species
means = df.groupby("species")[FEATURES].mean()
ax = means.plot(kind="bar", figsize=(9, 5), rot=0)
ax.set_title("Mean measurement by species")
ax.set_ylabel("Centimetres")
ax.legend(title="Feature", bbox_to_anchor=(1.01, 1), loc="upper left")
plt.tight_layout()
plt.savefig(OUT / "01_bar_mean_by_species.png", dpi=150)
plt.close()

# %% 2. Histograms: distribution of each feature, coloured by species
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, f in zip(axes.ravel(), FEATURES):
    sns.histplot(data=df, x=f, hue="species", multiple="stack", bins=15, ax=ax)
    ax.set_title(f"Distribution of {f}")
plt.tight_layout()
plt.savefig(OUT / "02_histograms.png", dpi=150)
plt.close()

# %% 3. Scatter plots: pairs of features that separate species
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.scatterplot(data=df, x="petal_length", y="petal_width", hue="species", s=60, ax=axes[0])
axes[0].set_title("Petal length vs petal width")
sns.scatterplot(data=df, x="sepal_length", y="sepal_width", hue="species", s=60, ax=axes[1])
axes[1].set_title("Sepal length vs sepal width")
plt.tight_layout()
plt.savefig(OUT / "03_scatter_plots.png", dpi=150)
plt.close()

# %% 4. Compare features: boxplots per species
fig, axes = plt.subplots(1, 4, figsize=(15, 4.5))
for ax, f in zip(axes, FEATURES):
    sns.boxplot(data=df, x="species", y=f, hue="species", legend=False, ax=ax)
    ax.set_title(f)
    ax.set_xlabel("")
plt.tight_layout()
plt.savefig(OUT / "04_boxplots_by_species.png", dpi=150)
plt.close()

# %% 5. Correlation heatmap between features
corr = df[FEATURES].corr()
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, ax=ax)
ax.set_title("Correlation between features")
plt.tight_layout()
plt.savefig(OUT / "05_correlation_heatmap.png", dpi=150)
plt.close()
print("\nCorrelation matrix:\n", corr.round(2).to_string())

# %% 6. Pair plot for a full overview
g = sns.pairplot(df, hue="species", corner=True, height=2.2)
g.savefig(OUT / "06_pairplot.png", dpi=150)
plt.close("all")

# %% Key numbers for the write-up
petal = df.groupby("species")[["petal_length", "petal_width"]].agg(["min", "max"]).round(1)
print("\nPetal ranges by species:\n", petal.to_string())
print("\nSaved charts:", sorted(p.name for p in OUT.glob("*.png")))
