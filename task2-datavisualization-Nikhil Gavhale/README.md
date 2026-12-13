# Task 2: Data Visualization (Iris Dataset)

**Synent Technologies – Data Science Internship** · **Candidate:** Your Name · **Level:** Basic

## Problem Statement
Which flower measurements tell the three iris species apart, and which features carry overlapping information? This project answers the question with clear charts rather than a predictive model.

## Dataset
| Item | Detail |
|---|---|
| Name | Iris flower dataset (Fisher, 1936) |
| Source | seaborn-data repository: github.com/mwaskom/seaborn-data |
| File | `data/iris.csv` |
| Size | 150 flowers × 5 columns (3 species, 50 each) |
| Features | sepal_length, sepal_width, petal_length, petal_width (cm), species |

**Quality check:** one exact duplicate row was found and removed, leaving 149 rows (Setosa 50, Versicolor 50, Virginica 49).

## Approach
`visualize_iris.py` produces six charts:
1. **Bar chart:** average of each feature per species.
2. **Histograms:** distribution of each feature, stacked by species.
3. **Scatter plots:** petal length vs petal width, and sepal length vs sepal width.
4. **Feature comparison:** boxplots of each feature per species.
5. **Correlation heatmap** between the four features.
6. **Pair plot** of every feature against every other.

## Results
- **Setosa is completely separable by petal size.** Its petal length is 1.0–1.9 cm; the other two species start at 3.0 cm.
- **Versicolor and Virginica overlap but are mostly separable by petal size:** petal length ranges are 3.0–5.1 cm and 4.5–6.9 cm.
- **Petal length and petal width are nearly redundant** (correlation r = 0.96), so using both adds little beyond either one.
- **Sepal width is the least correlated feature** (r between −0.12 and −0.43 with the others), so it carries information the petal measurements do not.

![Scatter plots](outputs/03_scatter_plots.png)

## Limitations
- The dataset is small (149 rows after cleaning) and classic. Findings describe this sample.
- Charts show patterns but do not test them statistically.

## Project Structure
```
synent-task2-datavisualization-yourname/
├── README.md
├── requirements.txt
├── visualize_iris.py
├── data/iris.csv
└── outputs/*.png
```

## How to Run
```bash
pip install -r requirements.txt
python visualize_iris.py
```

## Requirements Checklist
- [x] Bar chart
- [x] Histogram
- [x] Scatter plot
- [x] Compare features
- [x] Clear and meaningful visualizations
