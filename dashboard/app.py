"""Streamlit dashboard: data funnel, SKU classification and demand explorer."""
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

DB = Path(__file__).resolve().parents[1] / "data" / "warehouse.duckdb"

st.set_page_config(page_title="Demand & Inventory", page_icon="📦", layout="wide")
st.title("📦 Demand Forecasting & Inventory – Data Foundation")
st.caption("Bronze (all source data) → Silver (typed + flagged) → Gold (weekly demand, ABC-XYZ) · DuckDB + dbt")

if not DB.exists():
    st.error("Warehouse not found. Run `make demo` (synthetic data) or `make all` first.")
    st.stop()


@st.cache_data(ttl=60)
def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    con = duckdb.connect(str(DB), read_only=True)
    try:
        return con.execute(sql, list(params)).df()
    finally:
        con.close()


# ---- 1. where did every ingested row go? ------------------------------------------
st.subheader("1. Data funnel: nothing is dropped silently")
f = query("select * from dq_row_funnel").iloc[0]
total = int(f.rows_ingested)
funnel = pd.DataFrame(
    {
        "category": ["Valid sales lines (used for demand)", "Duplicate lines", "Cancellations / returns",
                     "Non-product lines (postage, fees...)", "Other invalid (qty / price / date)"],
        "rows": [f.valid_sale_rows, f.duplicate_rows, f.cancellation_rows, f.non_product_rows, f.other_invalid_rows],
    }
)
funnel["rows"] = funnel["rows"].astype(int)
funnel["share"] = funnel["rows"] / total
c1, c2, c3 = st.columns(3)
c1.metric("Rows ingested from source", f"{total:,}")
c2.metric("Valid sales lines", f"{int(f.valid_sale_rows):,}")
c3.metric("Valid lines without customer id", f"{int(f.valid_sale_rows_without_customer):,}")
st.dataframe(funnel.style.format({"rows": "{:,}", "share": "{:.1%}"}), use_container_width=True, hide_index=True)

# ---- 2. overall demand --------------------------------------------------------------
st.subheader("2. Total weekly demand (units)")
weekly = query("select week_start, sum(units) as units from fct_sales_weekly group by 1 order by 1")
weekly["week_start"] = pd.to_datetime(weekly["week_start"])
st.line_chart(weekly.set_index("week_start")["units"])

# ---- 3. ABC / XYZ -------------------------------------------------------------------
st.subheader("3. SKU classification")
profile = query("select * from dim_sku_profile")
only_scope = st.checkbox("Only SKUs in forecasting scope", value=False)
view = profile[profile["in_scope"]] if only_scope else profile
left, right = st.columns(2)
left.markdown("**ABC (revenue) × XYZ (demand variability): number of SKUs**")
left.dataframe(pd.crosstab(view["abc_class"], view["xyz_class"]), use_container_width=True)
right.markdown("**Demand pattern (Syntetos–Boylan)**")
right.bar_chart(view["demand_pattern"].value_counts())
st.caption(f"{len(view):,} SKUs shown. Intermittent and lumpy items need special methods (Croston-type) in the forecasting phase.")

# ---- 4. SKU explorer ----------------------------------------------------------------
st.subheader("4. SKU explorer")
scope = profile[profile["in_scope"]].sort_values("total_revenue", ascending=False)
pool = scope if len(scope) else profile.sort_values("total_revenue", ascending=False).head(300)
labels = {r.stock_code: f"{r.stock_code} – {r.description}" for r in pool.itertuples()}
code = st.selectbox("SKU", list(labels), format_func=lambda c: labels[c])
series = query("select week_start, units from fct_demand_weekly where stock_code = ? order by week_start", (code,))
series["week_start"] = pd.to_datetime(series["week_start"])
info = profile[profile["stock_code"] == code].iloc[0]
m1, m2, m3, m4 = st.columns(4)
m1.metric("ABC / XYZ", f"{info.abc_class} / {info.xyz_class}")
m2.metric("Pattern", info.demand_pattern)
m3.metric("Avg units / week", f"{info.mean_units:.1f}")
m4.metric("Weeks with sales", f"{int(info.active_weeks)} / {int(info.weeks_in_range)}")
st.line_chart(series.set_index("week_start")["units"])
