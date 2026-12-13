# Task 1: Data Cleaning & Preprocessing - Titanic Dataset
#
# Input : data/titanic_raw.csv   (891 passengers, original Kaggle-style file)
# Output: outputs/titanic_clean.csv
#
# Cell markers (# %%) let this file run as a plain script or be opened
# as a notebook in VS Code / Jupyter.

# %% [markdown]
# ## 0. Setup and load

# %%
import pandas as pd

RAW_PATH = "data/titanic_raw.csv"
CLEAN_PATH = "outputs/titanic_clean.csv"

df_raw = pd.read_csv(RAW_PATH)
df = df_raw.copy()
print("Raw shape:", df.shape)

# %% [markdown]
# ## 1. Remove duplicates
# Check for exact duplicate rows and for repeated PassengerIds (the true row key).

# %%
exact_dups = df.duplicated().sum()
df = df.drop_duplicates()
id_dups = df["PassengerId"].duplicated().sum()
df = df.drop_duplicates(subset="PassengerId")
print(f"Exact duplicate rows removed: {exact_dups}")
print(f"Duplicate PassengerIds removed: {id_dups}")

# %% [markdown]
# ## 2. Rename columns to snake_case

# %%
df = df.rename(columns={
    "PassengerId": "passenger_id",
    "Survived": "survived",
    "Pclass": "pclass",
    "Name": "name",
    "Sex": "sex",
    "Age": "age",
    "SibSp": "sibsp",
    "Parch": "parch",
    "Ticket": "ticket",
    "Fare": "fare",
    "Cabin": "cabin",
    "Embarked": "embarked",
})
print(list(df.columns))

# %% [markdown]
# ## 3. Extract passenger title from Name
# Titles such as Mr, Mrs, Miss and Master are strongly tied to age and survival.
# Titles are used both as a feature and to impute missing ages more accurately.
# Rare titles are grouped into "Rare" and spelling variants are merged.

# %%
df["title"] = df["name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
df["title"] = df["title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
rare_titles = ["Dr", "Rev", "Col", "Major", "Capt", "Lady", "Sir",
               "Countess", "the Countess", "Jonkheer", "Don", "Dona"]
df["title"] = df["title"].where(~df["title"].isin(rare_titles), "Rare")
print(df["title"].value_counts().to_dict())

# %% [markdown]
# ## 4. Handle missing values
#
# ### 4a. Age (about 20% missing)
# Age differs a lot by title and class (e.g. "Master" boys are much younger than
# "Mr" men, and first-class passengers are older on average), so a single global
# median would be a poor guess. Missing ages are filled with the median of the
# passenger's (title, pclass) group. A flag column keeps track of imputed values
# so later analysis can account for them.

# %%
overall_age_median = df["age"].median()
df["age_missing"] = df["age"].isna().astype(int)
group_median = df.groupby(["title", "pclass"])["age"].transform("median")
df["age"] = df["age"].fillna(group_median).fillna(overall_age_median)
print("Missing ages remaining:", df["age"].isna().sum())

# %% [markdown]
# ### 4b. Cabin (about 77% missing)
# Cabin is too sparse to use directly. The two useful parts are kept:
# whether a cabin was recorded (`has_cabin`) and the deck letter (`deck`,
# e.g. "C" from "C85"). Passengers without a recorded cabin get deck "Unknown".

# %%
df["has_cabin"] = df["cabin"].notna().astype(int)
df["deck"] = df["cabin"].str[0].fillna("Unknown")
df = df.drop(columns="cabin")
print(df["deck"].value_counts().to_dict())

# %% [markdown]
# ### 4c. Embarked (2 missing)
# Only 2 rows are missing, so filling them with the most common port has
# negligible effect on the results.

# %%
n_missing_port = df["embarked"].isna().sum()
mode_port = df["embarked"].mode()[0]
df["embarked"] = df["embarked"].fillna(mode_port)
print(f"Filled {n_missing_port} missing 'embarked' values with mode: {mode_port}")

# %% [markdown]
# ## 5. Drop columns not needed for analysis
# `name` is replaced by `title` and removed to avoid keeping personal names.
# `ticket` has mixed, inconsistent formats and is not used in this analysis.

# %%
df = df.drop(columns=["name", "ticket"])

# %% [markdown]
# ## 6. Feature preparation
# Family size combines siblings/spouses and parents/children aboard, plus the passenger.

# %%
df["family_size"] = df["sibsp"] + df["parch"] + 1
df["is_alone"] = (df["family_size"] == 1).astype(int)

# %% [markdown]
# ## 7. Convert data types

# %%
df["passenger_id"] = df["passenger_id"].astype("int64")
df["survived"] = df["survived"].astype("int8")
df["pclass"] = pd.Categorical(df["pclass"], categories=[1, 2, 3], ordered=True)
for col in ["sex", "embarked", "title", "deck"]:
    df[col] = df[col].astype("category")
df["age"] = df["age"].round(1)
df["fare"] = df["fare"].round(2)
df["age_missing"] = df["age_missing"].astype("int8")
df["has_cabin"] = df["has_cabin"].astype("int8")
df["is_alone"] = df["is_alone"].astype("int8")
print(df.dtypes)

# %% [markdown]
# ## 8. Validate the cleaned dataset
# Assertions fail loudly if any cleaning rule was not applied correctly.

# %%
assert df["passenger_id"].is_unique, "PassengerId must be unique"
assert df.isna().sum().sum() == 0, "No missing values should remain"
assert set(df["survived"].unique()) <= {0, 1}, "survived must be 0 or 1"
assert df["age"].between(0, 100).all(), "age out of plausible range"
assert (df["fare"] >= 0).all(), "fare cannot be negative"
assert df["family_size"].min() >= 1, "family_size must be at least 1"
print("All validation checks passed.")

# %% [markdown]
# ## 9. Before / after summary and save

# %%
summary = pd.DataFrame({
    "raw": [df_raw.shape[0], df_raw.shape[1], int(df_raw.isna().sum().sum())],
    "clean": [df.shape[0], df.shape[1], int(df.isna().sum().sum())],
}, index=["rows", "columns", "missing_values"])
print(summary)

df.to_csv(CLEAN_PATH, index=False)
print(f"\nSaved cleaned dataset to {CLEAN_PATH}")
