"""Task 4: CSV to Dashboard - interactive sales dashboard built with Streamlit.

Run locally:  streamlit run app.py
Explore the bundled Superstore data, or upload any CSV from the sidebar.
"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DEFAULT_CSV = Path(__file__).parent / "data" / "superstore.csv"
SALES_COLS = {"Sales", "Profit", "Order Date", "Order ID", "Region", "Category"}


@st.cache_data
def load_default() -> pd.DataFrame:
    return pd.read_csv(DEFAULT_CSV)


def column_type(series: pd.Series) -> str:
    """Map a pandas column to an Altair data type."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return "temporal"
    if pd.api.types.is_numeric_dtype(series):
        return "quantitative"
    return "nominal"


st.set_page_config(page_title="Sales Dashboard", layout="wide")
st.title("Sales Dashboard")
st.caption("Explore the bundled Superstore data, or upload your own CSV in the sidebar.")

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload a CSV file", type="csv")

if uploaded is not None:
    df = pd.read_csv(uploaded)
    source = uploaded.name
else:
    df = load_default()
    source = "Superstore (bundled sample)"

if "Order Date" in df.columns:
    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")

has_sales = SALES_COLS.issubset(df.columns)
filtered = df

# %% Sidebar filters (only for sales-shaped data)
if has_sales:
    regions_all = sorted(df["Region"].dropna().unique())
    cats_all = sorted(df["Category"].dropna().unique())
    dmin, dmax = df["Order Date"].min().date(), df["Order Date"].max().date()
    with st.sidebar:
        st.header("Filters")
        regions = st.multiselect("Region", regions_all, default=regions_all)
        categories = st.multiselect("Category", cats_all, default=cats_all)
        date_range = st.date_input("Order date range", value=(dmin, dmax),
                                   min_value=dmin, max_value=dmax)
    mask = df["Region"].isin(regions) & df["Category"].isin(categories)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        mask &= df["Order Date"].between(pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]))
    filtered = df[mask]

if filtered.empty:
    st.warning("No rows match the current filters.")
    st.stop()

# %% KPI cards and monthly trend
if has_sales:
    sales, profit = filtered["Sales"].sum(), filtered["Profit"].sum()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total sales", f"${sales:,.0f}")
    c2.metric("Total profit", f"${profit:,.0f}")
    c3.metric("Profit margin", f"{profit / sales:.1%}" if sales else "n/a")
    c4.metric("Orders", f"{filtered['Order ID'].nunique():,}")

    st.subheader("Monthly sales and profit")
    monthly = (filtered.set_index("Order Date")[["Sales", "Profit"]]
               .resample("MS").sum().reset_index()
               .melt(id_vars="Order Date", var_name="Measure", value_name="Amount"))
    trend = alt.Chart(monthly).mark_line(point=True).encode(
        x=alt.X(field="Order Date", type="temporal", title="Month"),
        y=alt.Y(field="Amount", type="quantitative", title="USD"),
        color=alt.Color(field="Measure", type="nominal"),
        tooltip=[alt.Tooltip(field="Order Date", type="temporal", format="%b %Y"),
                 alt.Tooltip(field="Measure", type="nominal"),
                 alt.Tooltip(field="Amount", type="quantitative", format=",.0f")],
    ).properties(height=320)
    st.altair_chart(trend)

# %% Dynamic chart builder
st.subheader("Build your own chart")
numeric_cols = filtered.select_dtypes("number").columns.tolist()
text_cols = filtered.select_dtypes(exclude="number").columns.tolist()
if not numeric_cols:
    st.info("This file has no numeric columns to chart.")
    st.stop()

chart_type = st.radio("Chart type", ["Bar", "Line", "Scatter", "Histogram"], horizontal=True)

if chart_type == "Bar" and text_cols:
    x = st.selectbox("Category (x)", text_cols)
    y = st.selectbox("Value (y)", numeric_cols)
    agg = st.selectbox("Aggregation", ["sum", "mean"])
    data = filtered.groupby(x, as_index=False)[y].agg(agg)
    order = data.sort_values(y, ascending=False)[x].tolist()
    chart = alt.Chart(data).mark_bar().encode(
        x=alt.X(field=x, type="nominal", sort=order),
        y=alt.Y(field=y, type="quantitative", title=f"{agg} of {y}"),
        tooltip=[alt.Tooltip(field=x, type="nominal"),
                 alt.Tooltip(field=y, type="quantitative", format=",.2f")],
    )
elif chart_type == "Line":
    x = st.selectbox("x-axis", filtered.columns.tolist())
    y = st.selectbox("y-axis (numeric)", numeric_cols)
    data = filtered.groupby(x, as_index=False)[y].mean()
    chart = alt.Chart(data).mark_line(point=True).encode(
        x=alt.X(field=x, type=column_type(data[x])),
        y=alt.Y(field=y, type="quantitative", title=f"mean of {y}"),
        tooltip=[alt.Tooltip(field=x, type=column_type(data[x])),
                 alt.Tooltip(field=y, type="quantitative", format=",.2f")],
    )
elif chart_type == "Scatter":
    x = st.selectbox("x-axis (numeric)", numeric_cols)
    y = st.selectbox("y-axis (numeric)", numeric_cols, index=min(1, len(numeric_cols) - 1))
    color = st.selectbox("Colour by (optional)", ["None"] + text_cols)
    sample = filtered.sample(min(len(filtered), 5000), random_state=0)
    encodings = {
        "x": alt.X(field=x, type="quantitative"),
        "y": alt.Y(field=y, type="quantitative"),
        "tooltip": [alt.Tooltip(field=x, type="quantitative"), alt.Tooltip(field=y, type="quantitative")],
    }
    if color != "None":
        encodings["color"] = alt.Color(field=color, type="nominal")
    chart = alt.Chart(sample).mark_circle(opacity=0.6, size=60).encode(**encodings)
else:  # Histogram
    x = st.selectbox("Column", numeric_cols)
    bins = st.slider("Number of bins", 5, 80, 30)
    chart = alt.Chart(filtered).mark_bar().encode(
        x=alt.X(field=x, type="quantitative", bin=alt.Bin(maxbins=bins)),
        y=alt.Y("count()", title="Rows"),
    )

st.altair_chart(chart.properties(height=380))

# %% Preview and download
with st.expander("Preview and download the filtered data"):
    st.dataframe(filtered.head(200))
    st.download_button("Download filtered CSV", filtered.to_csv(index=False),
                       file_name="filtered_data.csv", mime="text/csv")
st.caption(f"Source: {source} | {len(filtered):,} rows shown")
