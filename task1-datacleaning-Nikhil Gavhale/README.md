# Task 1: Data Cleaning & Preprocessing (Titanic Dataset)

**Synent Technologies – Data Science Internship**
**Candidate:** Your Name

---

## Problem Statement

Raw real-world data is rarely ready for analysis. The Titanic passenger file has
missing ages, a cabin column that is mostly empty, messy column names, and
unstructured text fields. This project cleans and prepares the dataset so it can
be analysed reliably. The goal is a clean, documented dataset with no missing
values and consistent data types, plus a short check that the cleaning did not
distort the underlying patterns.

## Dataset

| Item | Detail |
|---|---|
| Name | Titanic – Machine Learning from Disaster (training file) |
| Source | Original Kaggle Titanic training data, mirrored at `github.com/datasciencedojo/datasets` |
| File used | `data/titanic_raw.csv` |
| Size | 891 passengers × 12 columns |
| Target | `Survived` (0 = did not survive, 1 = survived) |

**Raw columns:** PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch,
Ticket, Fare, Cabin, Embarked

**Raw data quality issues found during profiling**

| Column | Missing values | Share |
|---|---|---|
| Age | 177 | 19.9% |
| Cabin | 687 | 77.1% |
| Embarked | 2 | 0.2% |
| Duplicate rows | 0 | – |

## Approach

The pipeline lives in `clean_titanic.py` and follows these steps in order:

1. **Remove duplicates.** Check for exact duplicate rows and repeated PassengerIds. None were found, and the check is kept so the pipeline stays valid on future data.
2. **Rename columns** to `snake_case` for consistency.
3. **Extract passenger title** from `Name` (Mr, Mrs, Miss, Master, Rare). Spelling variants such as Mlle and Mme were merged, and rare titles were grouped. Titles are informative and are used in step 4.
4. **Handle missing values**
   - *Age:* filled with the median age of the passenger's (title, class) group rather than one global median, because age varies strongly by title and class. A flag column `age_missing` records which values were imputed.
   - *Cabin:* too sparse to use directly, so it was converted into `has_cabin` (0/1) and `deck` (first letter of the cabin, or "Unknown").
   - *Embarked:* only 2 rows, filled with the most common port (S).
5. **Drop** `name` (replaced by `title`, and removes personal names) and `ticket` (inconsistent formats, not needed).
6. **Feature preparation:** `family_size` (siblings/spouses + parents/children + 1) and `is_alone`.
7. **Convert data types:** IDs and counts to integers, `pclass` as an ordered category, `sex`, `embarked`, `title`, and `deck` as categories, and binary flags as small integers.
8. **Validate** with assertions: unique IDs, no missing values, valid target values, plausible age and fare ranges, and `family_size >= 1`. The script stops if any rule fails.
9. **Save** the cleaned file to `outputs/titanic_clean.csv`.

## Results

**Before and after cleaning**

| Metric | Raw | Clean |
|---|---|---|
| Rows | 891 | 891 |
| Columns | 12 | 15 |
| Missing values | 866 | 0 |
| Duplicate rows | 0 | 0 |

The row count is unchanged because the raw file had no duplicates to remove.

**Sanity check: cleaning preserved known patterns.** These survival rates were
computed on the cleaned data and match the widely reported Titanic results,
which suggests the imputation did not distort the data:

| Group | Survival rate |
|---|---|
| Female | 74.2% |
| Male | 18.9% |
| 1st class | 63.0% |
| 2nd class | 47.3% |
| 3rd class | 24.2% |

**Key takeaways**

- Sex was the strongest signal: women were about four times as likely to survive as men.
- Passenger class mattered a lot. Survival fell with each step down in class.
- Recorded cabins were associated with higher survival (66.7% vs 30.0%). Because first-class passengers are more likely to have recorded cabins, this is partly a class effect and should not be read as causal.

## Limitations

- Imputed ages (177 rows, flagged by `age_missing`) are estimates. Models or summaries that depend heavily on age should be checked with and without these rows.
- The two missing `embarked` values were filled with the mode. This is a reasonable default for 2 rows but is not a confirmed value.
- `deck` has 77% "Unknown" values, so deck-level analysis is only meaningful for the remaining passengers.

## Project Structure

```
synent-task1-datacleaning-yourname/
├── README.md
├── clean_titanic.py          # full cleaning pipeline (cell-based, runs as a script or notebook)
├── data/
│   └── titanic_raw.csv       # original data, unchanged
└── outputs/
    └── titanic_clean.csv     # cleaned dataset (891 × 15)
```

## Data Dictionary (cleaned output)

| Column | Type | Description |
|---|---|---|
| passenger_id | int | Unique passenger identifier |
| survived | int (0/1) | Target: 1 if the passenger survived |
| pclass | ordered category (1 < 2 < 3) | Ticket class |
| sex | category | male / female |
| age | float | Age in years (imputed where `age_missing` = 1) |
| sibsp | int | Siblings/spouses aboard |
| parch | int | Parents/children aboard |
| fare | float | Passenger fare |
| embarked | category | Port of embarkation: C, Q, or S |
| title | category | Title extracted from name (Mr, Mrs, Miss, Master, Rare) |
| age_missing | int (0/1) | 1 if the age was imputed |
| has_cabin | int (0/1) | 1 if a cabin was recorded |
| deck | category | Deck letter (A–G, T) or Unknown |
| family_size | int | sibsp + parch + 1 |
| is_alone | int (0/1) | 1 if family_size = 1 |

## How to Run

```bash
pip install pandas
python clean_titanic.py
```

The script reads `data/titanic_raw.csv` and writes `outputs/titanic_clean.csv`.
It can also be opened in Jupyter or VS Code, since the `# %%` markers split it into cells.

## Requirements Checklist

- [x] Handle missing values
- [x] Remove duplicates (checked; none found)
- [x] Convert data types
- [x] Rename columns
- [x] Clean dataset ready for analysis
- [x] Documented with problem statement, dataset details, approach, and results
