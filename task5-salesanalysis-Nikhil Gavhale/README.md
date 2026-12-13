# Task 5: Sales Data Analysis (Superstore)

**Synent Technologies – Data Science Internship** · **Candidate:** Your Name · **Level:** Intermediate

## Problem Statement
Sales grew between 2014 and 2017, but are the growing sales profitable? Which products, sub-categories, discount levels and regions drive profit, and where does the business lose money? The full answer, with recommendations, is in **[REPORT.md](REPORT.md)**.

## Dataset
| Item | Detail |
|---|---|
| Name | Superstore sales (sample) |
| Source | GitHub mirror: cthirumalesh58-arch/superstore-csv |
| File | `data/superstore.csv` (UTF-8 copy) |
| Size | 9,994 orders, 2014-01-03 to 2017-12-30, 793 customers, 1,862 products |
| Missing / duplicates | 0 / 0 |

## Approach
`sales_analysis.py` covers the three required tasks and then more:
1. **Monthly revenue trend:** monthly sales and profit with a 3-month average, plus yearly growth.
2. **Top-selling products:** top 10 by sales.
3. **Profit analysis:** profit and margin by sub-category, and by region.
4. **Discount analysis:** profit margin by discount band, to test whether discounts erode profit.
5. **Seasonality:** total sales by calendar month.

## Results
- **Sales rose from $484k (2014) to $733k (2017)**, with a 2.8% dip in 2015.
- **Profit margin is about 13%** from 2015 onward (12.7% to 13.4%).
- **Q4 (Oct–Dec) brings in 38% of sales.**
- **Orders with discounts above 20% lose money.** The 51–80% discount band has a margin of −119%.
- **Tables lose $17.7k** on $207k of sales. Bookcases and Supplies also lose money.
- **Copiers, Phones and Accessories are the most profitable** sub-categories.

See REPORT.md for the full findings and five recommendations.

![Monthly trend](outputs/01_monthly_trend.png)

## Limitations
- The discount analysis does not control for product category, so some of the discount effect may come from which products are discounted. Check this before acting on the discount recommendation.
- The currency is not stated in the data. Values are treated as USD.
- Profit is as recorded; there is no cost breakdown to explain it.

## Project Structure
```
synent-task5-salesanalysis-yourname/
├── README.md
├── REPORT.md
├── requirements.txt
├── sales_analysis.py
├── data/superstore.csv
└── outputs/*.png
```

## How to Run
```bash
pip install -r requirements.txt
python sales_analysis.py
```

## Requirements Checklist
- [x] Monthly revenue trends
- [x] Top-selling products
- [x] Profit analysis
- [x] Business insights report (REPORT.md)
