# Task 6: Customer Segmentation (Mall Customers, K-Means)

**Synent Technologies – Data Science Internship** · **Candidate:** Your Name · **Level:** Intermediate

## Problem Statement
A mall wants to target its marketing. Which groups of customers behave alike, based on income and spending, and what should be done for each group?

## Dataset
| Item | Detail |
|---|---|
| Name | Mall Customers |
| Source | GitHub mirror: SteffiPeTaffy/machineLearningAZ (copy of the widely used Kaggle file) |
| File | `data/mall_customers.csv` |
| Size | 200 customers × 5 columns |
| Columns | CustomerID, Genre (gender), Age, Annual Income (k$), Spending Score (1–100) |
| Missing / duplicates | 0 / 0 |

## Approach
`customer_segmentation.py`:
1. **Preprocess:** rename columns, encode gender, and standardise income and spending. K-Means uses distances, so features must share a scale.
2. **Choose k:** run K-Means for k = 2 to 10 and compare silhouette scores (higher is better) and the elbow in inertia.
3. **Fit** K-Means with the best k and **name** each segment by where its average sits relative to the overall average.
4. **Visualise** the segments and their profiles.
5. **Sensitivity check:** add age as a third feature and compare cluster quality.

## Results
The silhouette score peaks at **k = 5** (0.555), ahead of k = 4 (0.494) and k = 6 (0.540).

| Segment | Customers | Avg age | Avg income (k$) | Avg spending | Female |
|---|---|---|---|---|---|
| Target: high income, high spend | 39 | 33 | 86.5 | 82.1 | 50% |
| Careful: high income, low spend | 35 | 41 | 88.2 | 17.1 | 50% |
| Impulsive: low income, high spend | 22 | 25 | 25.7 | 79.4 | 60% |
| Average: middle income, middle spend | 81 | 43 | 55.3 | 49.5 | 60% |
| Disengaged: low income, low spend | 23 | 45 | 26.3 | 20.9 | 60% |

**Suggested actions**
- **Target** (39 customers): the most valuable group. Keep them with loyalty offers and premium ranges.
- **Careful** (35 customers): affluent but rarely spending. This is the clearest growth opportunity. Try targeted offers that show them value.
- **Impulsive** (22 customers): young, engaged and spending, but with less money. Suit them with affordable bundles and promotions.
- **Average** (81 customers): the largest group, about 40% of customers. Standard campaigns should work.
- **Disengaged** (23 customers): low spending and the oldest group. Low priority for acquisition spend.

![Segments](outputs/02_segments_income_vs_spending.png)

## Limitations
- The spending score is a score assigned by the mall, not actual spending.
- This is a small, widely used teaching dataset. The segments describe these 200 customers and should be re-checked on real transaction data.
- Adding age lowered cluster quality (silhouette 0.417, against 0.555 without it), so the segments are based on income and spending alone.

## Project Structure
```
synent-task6-customersegmentation-yourname/
├── README.md
├── requirements.txt
├── customer_segmentation.py
├── data/mall_customers.csv
└── outputs/
    ├── *.png
    └── customer_segments.csv   # each customer with their segment
```

## How to Run
```bash
pip install -r requirements.txt
python customer_segmentation.py
```

## Requirements Checklist
- [x] Data preprocessing
- [x] Apply K-Means clustering
- [x] Visualise clusters
- [x] Customer segments with insights
