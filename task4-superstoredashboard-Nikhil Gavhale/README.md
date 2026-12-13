# Task 4: CSV to Dashboard (Interactive Sales Dashboard)

**Synent Technologies – Data Science Internship** · **Candidate:** Your Name · **Level:** Basic

## Problem Statement
Business teams need to explore sales data without writing code, and to load their own CSV files. This project builds an interactive dashboard that does both.

## Dataset
| Item | Detail |
|---|---|
| Name | Superstore sales (sample) |
| Source | GitHub mirror: cthirumalesh58-arch/superstore-csv |
| File | `data/superstore.csv` (saved as UTF-8; the original is Latin-1) |
| Size | 9,994 orders × 21 columns, order dates 2014–2017 |

## Tool
Built with **Streamlit** (Python). Power BI was not built: Power BI Desktop runs only on Windows, so it cannot be run from this environment.

## Features
- **Upload** any CSV from the sidebar, or use the bundled data.
- **Filters** for region, category and order-date range (for sales-shaped data).
- **KPI cards:** total sales, total profit, profit margin, number of orders.
- **Monthly trend chart** of sales and profit.
- **Dynamic chart builder:** Bar, Line, Scatter or Histogram, with your choice of columns, aggregation, colour grouping, and bin count.
- **Preview and download** the filtered data as CSV.

Headline numbers across all orders: sales $2,297,201, profit $286,397, margin 12.5%, 5,009 orders, 793 customers.

## How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
The dashboard opens at http://localhost:8501.

## Testing
```bash
python test_app.py
```
Three automated checks run through Streamlit's test tool, without a browser: the app loads without errors, changing a filter changes the KPIs, and every chart type renders. All three pass.

## Limitations
- Only KPI cards and the trend chart need Superstore-style columns. Other CSV files get the chart builder only.
- The app runs locally. To host it publicly, deploy the repository with Streamlit Community Cloud.

## Project Structure
```
synent-task4-superstoredashboard-yourname/
├── README.md
├── requirements.txt
├── app.py
├── test_app.py
└── data/superstore.csv
```

## Requirements Checklist
- [x] Upload dataset
- [x] Display charts dynamically
- [x] Interactive dashboard
