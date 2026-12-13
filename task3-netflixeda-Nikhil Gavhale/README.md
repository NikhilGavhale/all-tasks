# Task 3: Exploratory Data Analysis (Netflix Titles)

**Synent Technologies – Data Science Internship** · **Candidate:** Your Name · **Level:** Basic

## Problem Statement
What does the Netflix catalogue look like, and how has it changed over time? This EDA looks at the mix of movies and TV shows, which countries and genres dominate, and how the catalogue has grown.

## Dataset
| Item | Detail |
|---|---|
| Name | Netflix titles |
| Source | GitHub mirror: Giovannelrodrigues/netflix-titles |
| File | `data/netflix_titles.csv` |
| Size | 7,787 titles × 12 columns |
| Missing values | director 2,389 · cast 718 · country 507 · date_added 10 · rating 7 |
| Duplicates | 0 |

**Note:** this mirror has 7,787 titles. The Kaggle original has 8,807, so counts will differ from Kaggle write-ups.

## Approach
`netflix_eda.py` leaves the raw file untouched and prepares copies of the columns it needs:
- Parse `date_added` into a year, take the first listed country, count genres, cast and directors, and split `duration` into minutes (movies) or seasons (TV shows).

Then it runs:
1. Summary statistics for types, years, durations and counts.
2. Movies vs TV shows breakdown.
3. Trends: titles by release year, and titles added to the platform per year.
4. Composition: top countries, top genres, content ratings, duration distributions.
5. Correlation analysis across numeric features.

## Results
- **Movies make up 69% of titles** (5,377) and TV shows 31% (2,410).
- **Titles added grew sharply from 2015**, peaking at 2,153 in 2019 and 2,009 in 2020. The 2021 figure (117) covers only part of a year.
- **TV shows' share of releases rose** from 15% of titles released in 1990, to 21% in 2010, to 53% in 2020 (by release year).
- **International Movies (2,437) and Dramas (2,106)** are the most common genres. The United States is the leading first-listed country (2,883 titles), followed by India (956).
- **A typical movie runs 98 minutes** (median). A typical TV show has one season.
- **Correlations are weak overall.** The strongest link is between movie length and number of genres (r = 0.44). Release year has little relationship with the other features.

![Titles added per year](outputs/03_added_per_year.png)

## Limitations
- Counts describe this mirror's snapshot (7,787 titles), not the full catalogue.
- Only the first listed country is used for country counts.
- Missing cast and director lists are counted as zero, which lowers those averages for affected titles.
- Correlations use pairwise comparisons with missing values dropped.

## Project Structure
```
synent-task3-netflixeda-yourname/
├── README.md
├── requirements.txt
├── netflix_eda.py
├── data/netflix_titles.csv
└── outputs/*.png
```

## How to Run
```bash
pip install -r requirements.txt
python netflix_eda.py
```

## Requirements Checklist
- [x] Summary statistics
- [x] Correlation analysis
- [x] Trend identification
- [x] Insights supported with graphs
