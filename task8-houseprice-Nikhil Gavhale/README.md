# Task 8: Machine Learning Model (California House Prices)

**Synent Technologies – Data Science Internship** · **Candidate:** Your Name · **Level:** Advanced

## Problem Statement
Estimate the median house value of a California district from census-style features (income, location, housing and population). A model like this could support property valuation or pricing decisions.

## Dataset
| Item | Detail |
|---|---|
| Name | California Housing (house price dataset, 1990 census) |
| Source | handson-ml repository: github.com/ageron/handson-ml |
| File | `data/housing.csv` |
| Size | 20,640 districts × 10 columns |
| Target | `median_house_value` (USD) |
| Missing values | total_bedrooms: 207 |
| Notes | 965 districts have prices capped at $500,001 |

## Approach
`house_price_model.py` follows the required steps:
1. **Data checks and charts:** distribution of the target, location map, correlations.
2. **Feature engineering:** rooms per household, bedrooms per room, population per household.
3. **Feature selection check:** correlation of each feature with the target. Permutation importance is used later to rank features.
4. **Train/test split:** 80% training (16,512 rows), 20% test (4,128 rows). The test set is used once, for final scores.
5. **Preprocessing inside the pipeline:** median imputation for missing values, scaling, and one-hot encoding of location type. Fitting these on training data only avoids leakage.
6. **Tuning:** 5-fold cross-validation picks the decision tree depth (best: 10).
7. **Model comparison:** Linear Regression, Decision Tree and Random Forest, with cross-validated RMSE on training data and final scores on test data.
8. **Ablation:** tests whether the engineered features help the Random Forest.
9. **Diagnostics:** actual vs predicted, residuals, permutation importance.

## Results

| Model | Test RMSE | Test MAE | Test R² | Within 10% of price |
|---|---|---|---|---|
| Linear Regression | $69,127 | $49,645 | 0.635 | 25.7% |
| Decision Tree (depth 10) | $62,018 | $40,303 | 0.706 | 34.8% |
| **Random Forest** | **$49,447** | **$31,758** | **0.813** | **45.1%** |

The Random Forest is the best model. Its cross-validated RMSE on training data is $50,128 ± $591, close to the test result, so it is not overfitting badly.

**Accuracy:** regression has no accuracy score, so the table uses RMSE, MAE, R² and the share of predictions within 10% of the true price.

**What drives prices.** Median income is the strongest driver. Its correlation with house value is 0.69, and shuffling it raises the Random Forest's error by about $52k. Population per household comes next, followed by ocean proximity and location (latitude and longitude).

**Engineered features did not help.** The Random Forest without the three ratios scored RMSE $48,793, slightly better than the $49,447 with them. The difference is small, but the ratios do not improve this model, so they are not justified on this evidence.

![Model comparison](outputs/04_model_comparison.png)

## Limitations
- The data is from the 1990 census. Prices are not adjusted for inflation, so the model describes 1990 California.
- About 5% of prices are capped at $500,001, so the model underestimates very expensive areas.
- The model was not saved to the repository. A 200-tree forest on this data is large. Re-run the script to reproduce it.
- Regression has no classic accuracy measure. The within-10% figure is a practical substitute.

## Project Structure
```
synent-task8-houseprice-yourname/
├── README.md
├── requirements.txt
├── house_price_model.py
├── data/housing.csv
└── outputs/*.png and model_results.csv
```

## How to Run
```bash
pip install -r requirements.txt
python house_price_model.py      # takes about 2 minutes
```

## Requirements Checklist
- [x] Data preprocessing
- [x] Feature selection
- [x] Train/test split
- [x] Model training (Linear Regression, Decision Tree, Random Forest)
- [x] Evaluation (RMSE, MAE, R²)
- [x] Working model with evaluation
