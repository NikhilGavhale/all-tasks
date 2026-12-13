# Task 3: Exploratory Data Analysis - Netflix Titles
# Input : data/netflix_titles.csv
# Output: outputs/*.png and printed summary statistics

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

# %% Load and profile
df = pd.read_csv("data/netflix_titles.csv")
print("Shape:", df.shape, "| duplicates:", df.duplicated().sum())
print("Missing values:", df.isna().sum()[lambda s: s > 0].to_dict())

# %% Light preparation for analysis (raw file is left untouched)
df["date_added"] = pd.to_datetime(df["date_added"].str.strip(), format="%B %d, %Y", errors="coerce")
df["year_added"] = df["date_added"].dt.year
df["first_country"] = df["country"].fillna("Unknown").str.split(",").str[0].str.strip()
df["n_genres"] = df["listed_in"].fillna("").str.split(",").str.len()
df["n_cast"] = df["cast"].fillna("").apply(lambda s: len([c for c in s.split(",") if c.strip()]))
df["n_directors"] = df["director"].fillna("").apply(lambda s: len([c for c in s.split(",") if c.strip()]))
num_part = df["duration"].str.extract(r"(\d+)")[0].astype(float)
is_movie = df["type"].eq("Movie")
df["duration_min"] = num_part.where(is_movie)
df["seasons"] = num_part.where(~is_movie)

# %% 1. Summary statistics
print("\nType counts:\n", df["type"].value_counts().to_string())
print("\nNumeric summary:\n",
      df[["release_year", "duration_min", "seasons", "n_cast", "n_genres"]].describe().round(2).to_string())
print("\nMedian release year by type:\n", df.groupby("type")["release_year"].median().to_string())
print("\nMissing 'date_added' after parsing:", df["date_added"].isna().sum())

# %% 2. Movies vs TV shows
fig, ax = plt.subplots(figsize=(6, 4.5))
sns.countplot(data=df, x="type", hue="type", legend=False, palette="Set2", ax=ax)
ax.set_title("Movies vs TV shows on the platform")
ax.set_xlabel("")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
plt.tight_layout(); plt.savefig(OUT / "01_movies_vs_tv.png", dpi=150); plt.close()

# %% 3. Trend: titles released per year
rel = df[df["release_year"] >= 1990].groupby(["release_year", "type"]).size().unstack(fill_value=0)
ax = rel.plot(figsize=(11, 5), marker=".", linewidth=1.8)
ax.set_title("Titles by original release year (1990 onwards)")
ax.set_ylabel("Number of titles")
plt.tight_layout(); plt.savefig(OUT / "02_release_year_trend.png", dpi=150); plt.close()

# %% 4. Trend: titles added to the platform per year
added = df.dropna(subset=["year_added"]).groupby(["year_added", "type"]).size().unstack(fill_value=0)
added = added[added.index >= 2010]
ax = added.plot(figsize=(11, 5), marker="o", linewidth=1.8)
ax.set_title("Titles added to the platform per year (2010 onwards)")
ax.set_ylabel("Titles added")
plt.tight_layout(); plt.savefig(OUT / "03_added_per_year.png", dpi=150); plt.close()
print("\nTitles added per year:\n", added.sum(axis=1).to_string())

# %% 5. Top countries
top_c = df.loc[df["first_country"] != "Unknown", "first_country"].value_counts().head(10)
fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(x=top_c.values, y=top_c.index, hue=top_c.index, legend=False, palette="Blues_r", ax=ax)
ax.set_title("Top 10 producing countries (first listed country)")
ax.set_xlabel("Titles")
plt.tight_layout(); plt.savefig(OUT / "04_top_countries.png", dpi=150); plt.close()

# %% 6. Top genres
genres = df["listed_in"].dropna().str.split(",").explode().str.strip()
top_g = genres.value_counts().head(12)
fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(x=top_g.values, y=top_g.index, hue=top_g.index, legend=False, palette="Purples_r", ax=ax)
ax.set_title("Top 12 genres")
ax.set_xlabel("Titles")
plt.tight_layout(); plt.savefig(OUT / "05_top_genres.png", dpi=150); plt.close()

# %% 7. Distributions: movie length and number of TV seasons
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.histplot(df["duration_min"].dropna(), bins=40, ax=axes[0], color="#4C72B0")
axes[0].set_title("Movie duration (minutes)")
sns.countplot(x=df["seasons"].dropna().astype(int), ax=axes[1], color="#DD8452")
axes[1].set_title("Number of seasons (TV shows)")
plt.tight_layout(); plt.savefig(OUT / "06_duration_distributions.png", dpi=150); plt.close()

# %% 8. Correlation analysis
num = df[["release_year", "year_added", "duration_min", "seasons", "n_cast", "n_genres", "n_directors"]]
corr = num.corr(min_periods=100)
fig, ax = plt.subplots(figsize=(8, 6.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, ax=ax)
ax.set_title("Correlation between numeric features (pairwise, NaNs ignored)")
plt.tight_layout(); plt.savefig(OUT / "07_correlation_heatmap.png", dpi=150); plt.close()
print("\nCorrelation matrix:\n", corr.round(2).to_string())

# %% 9. Ratings
ratings = df["rating"].value_counts().head(10)
fig, ax = plt.subplots(figsize=(9, 4.5))
sns.barplot(x=ratings.index, y=ratings.values, hue=ratings.index, legend=False, palette="Greens_r", ax=ax)
ax.set_title("Most common content ratings")
ax.set_ylabel("Titles")
plt.tight_layout(); plt.savefig(OUT / "08_ratings.png", dpi=150); plt.close()

# %% Headline numbers
share_tv = df["type"].eq("TV Show").groupby(df["release_year"]).mean()
print("\nTV show share by release year (selected):")
print(share_tv.loc[[1990, 2000, 2010, 2015, 2020]].round(3).to_string())
print("\nTop 5 genres:", top_g.head(5).to_dict())
print("Top 5 countries:", top_c.head(5).to_dict())
print("\nSaved charts:", sorted(p.name for p in OUT.glob('*.png')))
