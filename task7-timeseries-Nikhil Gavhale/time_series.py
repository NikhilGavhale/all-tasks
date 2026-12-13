# Task 7: Time Series Analysis - Monthly stock prices (2000-2010)
# Input : data/stocks.csv (symbol, date, price)
# Output: outputs/*.png, outputs/forecast_next_12_months.csv
#
# GOOG is excluded: it was listed in August 2004 and has only 68 monthly prices.
# Padding its earlier months would invent prices, so it is left out instead.

import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.metrics import mean_absolute_percentage_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose

warnings.filterwarnings("ignore")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")
H = 12  # forecast horizon in months

# %% 1. Load, select complete histories, and build a monthly time index
raw = pd.read_csv("data/stocks.csv", parse_dates=["date"])
counts = raw.groupby("symbol")["date"].count()
print(raw.groupby("symbol")["date"].agg(["min", "max", "count"]).to_string())
full_history = counts[counts == counts.max()].index.tolist()
print("Kept:", full_history, "| excluded (incomplete history):", sorted(set(counts.index) - set(full_history)))
raw = raw[raw["symbol"].isin(full_history)]
wide = raw.pivot(index="date", columns="symbol", values="price").sort_index().asfreq("MS")
assert wide.notna().all().all(), "Unexpected gaps in price history"
print("Monthly observations:", len(wide), "|", wide.index[0].date(), "to", wide.index[-1].date())

# %% 2. Trend analysis
fig, ax = plt.subplots(figsize=(12, 5.5))
(wide / wide.iloc[0] * 100).plot(ax=ax, linewidth=1.6)
ax.set_title("Share price indexed to 100 at the start of the period")
ax.set_ylabel("Index (start = 100)")
plt.tight_layout(); plt.savefig(OUT / "01_indexed_prices.png", dpi=150); plt.close()

fig, axes = plt.subplots(len(wide.columns), 1, figsize=(12, 3 * len(wide.columns)), sharex=True)
for ax, s in zip(axes, wide.columns):
    ax.plot(wide.index, wide[s], alpha=0.5, label="Monthly price")
    ax.plot(wide.index, wide[s].rolling(12).mean(), lw=2.2, label="12-month average")
    ax.set_title(s); ax.legend(loc="upper left")
plt.tight_layout(); plt.savefig(OUT / "02_rolling_averages.png", dpi=150); plt.close()

years = (wide.index[-1] - wide.index[0]).days / 365.25
months = np.arange(len(wide))
trend_rows = []
for s in wide.columns:
    yearly_change = wide[s].resample("YE").last().pct_change()
    slope, intercept, r, p, se = stats.linregress(months, wide[s])
    trend_rows.append({
        "symbol": s,
        "start": round(wide[s].iloc[0], 2), "end": round(wide[s].iloc[-1], 2),
        "CAGR %": round(((wide[s].iloc[-1] / wide[s].iloc[0]) ** (1 / years) - 1) * 100, 1),
        "linear trend $/yr": round(slope * 12, 2), "trend R2": round(r ** 2, 3),
        "best year": int(yearly_change.idxmax().year), "worst year": int(yearly_change.idxmin().year),
    })
trend = pd.DataFrame(trend_rows).set_index("symbol")
print("\nTrend summary:\n", trend.to_string())

yearly_ret = (wide.resample("YE").last().pct_change() * 100).round(1)
yearly_ret.index = yearly_ret.index.year
print("\nYear-end price change (%):\n", yearly_ret.to_string())

# %% 3. Seasonality
# (a) Additive decomposition of log prices: trend + seasonal + residual.
#     Seasonal strength = 1 - Var(residual) / Var(seasonal + residual); 0 = none, 1 = strong.
strength = {}
for s in wide.columns:
    dec = seasonal_decompose(np.log(wide[s]), model="additive", period=12)
    resid = dec.resid.dropna()
    sr = (dec.seasonal + dec.resid).dropna()
    strength[s] = round(max(0.0, 1 - resid.var() / sr.var()), 3)
print("\nSeasonal strength of log prices (0 = none, 1 = strong):", strength)

dec_demo = seasonal_decompose(np.log(wide["MSFT"]), model="additive", period=12)
fig = dec_demo.plot()
fig.set_size_inches(11, 9)
fig.suptitle("Decomposition of log(MSFT price): trend, seasonal, residual", y=1.0)
fig.tight_layout(); fig.savefig(OUT / "03_decomposition_msft.png", dpi=150); plt.close(fig)

# (b) Seasonality in returns: do calendar months differ? Tested per stock, because
#     stocks move together and pooling them would overstate the evidence.
returns = wide.pct_change().dropna() * 100
anova_rows = []
for s in wide.columns:
    r = returns[s]
    groups = [r[r.index.month == m].values for m in range(1, 13)]
    f_stat, p_val = stats.f_oneway(*groups)
    anova_rows.append({"symbol": s, "F": round(f_stat, 2), "p-value": round(p_val, 3)})
anova = pd.DataFrame(anova_rows).set_index("symbol")
print("\nANOVA: do monthly returns differ by calendar month? (per stock)\n", anova.to_string())

pooled = returns.stack().rename("ret").reset_index()
by_month = pooled.assign(month=pooled["date"].dt.month).groupby("month")["ret"].mean()
labels = pd.to_datetime(by_month.index, format="%m").strftime("%b")
fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(x=labels, y=by_month.values, hue=labels, legend=False, palette="RdYlGn", ax=ax)
ax.axhline(0, color="black", lw=0.8)
ax.set_title("Average monthly return by calendar month (all stocks pooled, for illustration)")
ax.set_ylabel("Average return (%)")
plt.tight_layout(); plt.savefig(OUT / "04_returns_by_month.png", dpi=150); plt.close()

# %% 4. Forecasting: Holt damped-trend vs naive baseline, tested on the last 12 months
rows = []
for s in wide.columns:
    y = wide[s]
    train, test = y.iloc[:-H], y.iloc[-H:]
    pred_hw = ExponentialSmoothing(train, trend="add", damped_trend=True).fit().forecast(H)
    pred_naive = pd.Series(train.iloc[-1], index=test.index)
    rows.append({"symbol": s,
                 "MAPE Holt %": round(100 * mean_absolute_percentage_error(test, pred_hw), 2),
                 "MAPE naive %": round(100 * mean_absolute_percentage_error(test, pred_naive), 2)})
backtest = pd.DataFrame(rows).set_index("symbol")
backtest["better"] = np.where(backtest["MAPE Holt %"] < backtest["MAPE naive %"], "Holt", "Naive")
print("\nBacktest (last 12 months held out):\n", backtest.to_string())

fig, axes = plt.subplots(len(wide.columns), 1, figsize=(12, 3 * len(wide.columns)))
fc_frames = []
for ax, s in zip(axes, wide.columns):
    y = wide[s]
    fc = ExponentialSmoothing(y, trend="add", damped_trend=True).fit().forecast(H)
    ax.plot(y.index, y, label="History")
    ax.plot(fc.index, fc, "--", lw=2, label="Forecast (next 12 months)")
    ax.set_title(s); ax.legend(loc="upper left")
    fc_frames.append(pd.DataFrame({"symbol": s, "date": fc.index.strftime("%Y-%m"), "forecast": fc.values.round(2)}))
plt.tight_layout(); plt.savefig(OUT / "05_forecasts.png", dpi=150); plt.close()
pd.concat(fc_frames).to_csv(OUT / "forecast_next_12_months.csv", index=False)
print("\nSaved:", sorted(p.name for p in OUT.iterdir()))
