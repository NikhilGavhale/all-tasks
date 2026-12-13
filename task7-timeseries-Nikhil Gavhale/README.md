# Task 7: Time Series Analysis (Stock Prices)

**Synent Technologies – Data Science Internship** · **Candidate:** Your Name · **Level:** Intermediate

## Problem Statement
Do these stocks show consistent trends and seasonal patterns over time, and can a simple model forecast the next 12 months?

## Dataset
| Item | Detail |
|---|---|
| Name | Monthly stock prices, 2000–2010 |
| Source | Bundled with the `vega_datasets` Python package (`data.stocks()`) |
| File | `data/stocks.csv` (symbol, date, price) |
| Coverage | Monthly observations, January 2000 to March 2010 |

**Stock selection:** AAPL, AMZN, IBM and MSFT have complete histories (123 months each). **GOOG is excluded.** It was listed in August 2004, so it has only 68 months. Filling its earlier months would have meant inventing prices, so it was left out.

## Approach
`time_series.py` covers the three parts of the task:
1. **Trend analysis:** prices indexed to 100, 12-month rolling averages, compound annual growth rate (CAGR), linear trend, and year-end changes.
2. **Seasonality detection:**
   - Decompose log prices into trend, seasonal and residual parts, and measure seasonal strength (0 = none, 1 = strong).
   - Test whether monthly returns differ by calendar month, with a one-way ANOVA run separately for each stock.
3. **Forecasting (optional):** a Holt damped-trend model, tested on the last 12 months against a naive baseline (repeat the last price), then refit on all data to forecast the next 12 months.

## Results

**Trends**

| Stock | CAGR | Linear trend R² | Worst year |
|---|---|---|---|
| AAPL | +23.6% | 0.75 | 2008 |
| AMZN | +7.0% | 0.55 | 2008 |
| IBM | +2.2% | 0.16 | 2002 |
| MSFT | −3.1% | 0.00 | 2008 |

Apple had the strongest and most consistent climb. Microsoft ended the period below where it started.

**Seasonality is weak.** Seasonal strength is between 0.03 and 0.11 for all four stocks. No stock's monthly returns differ significantly by calendar month (ANOVA p-values from 0.19 to 0.69). There is no reliable seasonal pattern to exploit.

**Forecasting.** The naive baseline matched or beat the Holt model on all four stocks. The two tied for AAPL and AMZN, and naive was better for IBM and MSFT. For price data this is typical: the best guess for next month is often this month's price. The forecasts are included for completeness, not as a recommendation.

![Indexed prices](outputs/01_indexed_prices.png)

## Limitations
- The data has monthly observations, not daily ones, and covers only 10 years.
- The data ends in March 2010, so the "2010" year-end change covers only January to March.
- I did not verify whether the prices are adjusted for stock splits or dividends.
- Only four stocks are analysed. GOOG could be studied separately from its listing date.
- Nothing here is investment advice.

## Project Structure
```
synent-task7-timeseries-yourname/
├── README.md
├── requirements.txt
├── time_series.py
├── data/stocks.csv
└── outputs/
    ├── *.png
    └── forecast_next_12_months.csv
```

## How to Run
```bash
pip install -r requirements.txt
python time_series.py
```

## Requirements Checklist
- [x] Trend analysis
- [x] Seasonality detection
- [x] Forecast future values (optional)
- [x] Time-based insights
