# Task 5: Sales Data Analysis - Superstore
# Input : data/superstore.csv
# Output: outputs/*.png and printed tables used in REPORT.md

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 140)

# %% Load, validate and prepare
df = pd.read_csv("data/superstore.csv")
print("Shape:", df.shape, "| duplicates:", df.duplicated().sum(), "| missing:", int(df.isna().sum().sum()))
df["Order Date"] = pd.to_datetime(df["Order Date"], format="%m/%d/%Y")  # raises if any date is malformed
df["Ship Date"] = pd.to_datetime(df["Ship Date"], format="%m/%d/%Y")
df["Year"] = df["Order Date"].dt.year
df["Month"] = df["Order Date"].dt.to_period("M").dt.to_timestamp()
print("Date range:", df["Order Date"].min().date(), "to", df["Order Date"].max().date())

# %% Headline KPIs
total_sales, total_profit = df["Sales"].sum(), df["Profit"].sum()
print(f"\nTotal sales ${total_sales:,.0f} | profit ${total_profit:,.0f} | margin {total_profit / total_sales:.1%}")
print("Orders:", df["Order ID"].nunique(), "| customers:", df["Customer ID"].nunique(),
      "| products:", df["Product ID"].nunique())

# %% 1. Monthly revenue trend
monthly = df.groupby("Month")[["Sales", "Profit"]].sum()
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(monthly.index, monthly["Sales"], alpha=0.4, label="Monthly sales")
ax.plot(monthly.index, monthly["Sales"].rolling(3, center=True).mean(), lw=2.5, label="3-month average")
ax.plot(monthly.index, monthly["Profit"], lw=1.5, color="green", label="Monthly profit")
ax.set_title("Monthly sales and profit trend")
ax.set_ylabel("USD")
ax.legend()
plt.tight_layout(); plt.savefig(OUT / "01_monthly_trend.png", dpi=150); plt.close()

# %% Yearly summary and growth
yearly = df.groupby("Year").agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"), Orders=("Order ID", "nunique"))
yearly["Margin %"] = (yearly["Profit"] / yearly["Sales"] * 100).round(1)
yearly["Sales growth %"] = (yearly["Sales"].pct_change() * 100).round(1)
print("\nYearly summary:\n", yearly.round(0).to_string())
fig, ax = plt.subplots(figsize=(9, 5))
yearly[["Sales", "Profit"]].plot(kind="bar", ax=ax, rot=0)
ax.set_title("Sales and profit by year"); ax.set_ylabel("USD"); ax.set_xlabel("")
plt.tight_layout(); plt.savefig(OUT / "02_yearly_summary.png", dpi=150); plt.close()

# %% 2. Seasonality: average monthly sales across years
season = df.groupby(df["Order Date"].dt.month)["Sales"].sum()
season.index = pd.to_datetime(season.index, format="%m").strftime("%b")
fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(x=season.index, y=season.values, hue=season.index, legend=False, palette="Blues_d", ax=ax)
ax.set_title("Total sales by calendar month (all years)"); ax.set_ylabel("USD"); ax.set_xlabel("")
plt.tight_layout(); plt.savefig(OUT / "03_seasonality_by_month.png", dpi=150); plt.close()
print("\nSales share of Q4 (Oct-Dec):", round(season.loc[["Oct", "Nov", "Dec"]].sum() / season.sum() * 100, 1), "%")

# %% 3. Top-selling products
top_prod = df.groupby("Product Name")[["Sales", "Quantity", "Profit"]].sum().nlargest(10, "Sales")
fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(x=top_prod["Sales"], y=top_prod.index, hue=top_prod.index, legend=False, palette="viridis", ax=ax)
ax.set_title("Top 10 products by sales"); ax.set_xlabel("USD"); ax.set_ylabel("")
plt.tight_layout(); plt.savefig(OUT / "04_top10_products.png", dpi=150); plt.close()
print("\nTop 10 products by sales:\n", top_prod.round(0).to_string())

# %% 4. Profit analysis by sub-category
sub = df.groupby(["Category", "Sub-Category"])[["Sales", "Profit"]].sum()
sub["Margin %"] = sub["Profit"] / sub["Sales"] * 100
sub = sub.sort_values("Profit")
sub_plot = sub.reset_index()
sub_plot["Label"] = sub_plot["Sub-Category"]
fig, ax = plt.subplots(figsize=(10, 7))
colors = ["#C44E52" if p < 0 else "#4C72B0" for p in sub_plot["Profit"]]
ax.barh(sub_plot["Label"], sub_plot["Profit"], color=colors)
ax.axvline(0, color="black", lw=0.8)
ax.set_title("Profit by sub-category (red = loss-making)"); ax.set_xlabel("USD")
plt.tight_layout(); plt.savefig(OUT / "05_profit_by_subcategory.png", dpi=150); plt.close()
print("\nProfit by sub-category:\n", sub.round(1).to_string())

# %% 5. Discount vs profitability
bins = [-0.01, 0, 0.10, 0.20, 0.30, 0.50, 0.80]
labels = ["0%", "1-10%", "11-20%", "21-30%", "31-50%", "51-80%"]
df["Discount band"] = pd.cut(df["Discount"], bins=bins, labels=labels)
disc = df.groupby("Discount band", observed=True).agg(
    Rows=("Sales", "size"), Sales=("Sales", "sum"), Profit=("Profit", "sum"))
disc["Margin %"] = disc["Profit"] / disc["Sales"] * 100
print("\nProfitability by discount band:\n", disc.round(1).to_string())
fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(x=disc.index.astype(str), y=disc["Margin %"], hue=disc.index.astype(str),
            legend=False, palette="RdYlGn", ax=ax)
ax.axhline(0, color="black", lw=0.8)
ax.set_title("Profit margin by discount band"); ax.set_ylabel("Margin %"); ax.set_xlabel("Discount")
plt.tight_layout(); plt.savefig(OUT / "06_discount_vs_margin.png", dpi=150); plt.close()

# %% 6. Region performance
region = df.groupby("Region")[["Sales", "Profit"]].sum()
region["Margin %"] = region["Profit"] / region["Sales"] * 100
print("\nBy region:\n", region.round(1).to_string())
fig, ax = plt.subplots(figsize=(8, 5))
region[["Sales", "Profit"]].plot(kind="bar", ax=ax, rot=0)
ax.set_title("Sales and profit by region"); ax.set_ylabel("USD"); ax.set_xlabel("")
plt.tight_layout(); plt.savefig(OUT / "07_region_performance.png", dpi=150); plt.close()

print("\nSaved charts:", sorted(p.name for p in OUT.glob("*.png")))
