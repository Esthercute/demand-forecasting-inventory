"""Inventory policy: service level vs stock value, and order-up-to levels per SKU (results of `make inventory`)."""
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

DB = Path(__file__).resolve().parents[2] / "data" / "warehouse.duckdb"

st.set_page_config(page_title="Inventory", page_icon="🏬", layout="wide")
st.title("🏬 Inventory policy – service level vs stock value")


@st.cache_data(ttl=60)
def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    con = duckdb.connect(str(DB), read_only=True)
    try:
        return con.execute(sql, list(params)).df()
    finally:
        con.close()


if not DB.exists():
    st.error("Warehouse not found. Run `make demo` or `make all` first.")
    st.stop()
try:
    info = query("select * from ml.inv_run_info").iloc[0]
except Exception:
    st.warning("No inventory results yet. Run `make inventory` in the terminal, then reload this page.")
    st.stop()

st.caption(
    f"Weekly review, supplier lead time {int(info.lead_time_weeks)} weeks, lost-sales model. "
    f"Replay of {info.sim_start.date()} to {info.sim_end.date()} ({int(info.sim_weeks)} weeks, {int(info.n_skus)} SKUs). "
    f"Safety stock is sized only from forecast errors observed in the {int(info.cal_weeks)} weeks before the replay."
)

summary = query("select * from ml.inv_summary order by avg_inventory_value")

# ---- 1. trade-off ----------------------------------------------------------------
st.subheader("1. How much stock does each level of service cost?")
plot = summary.rename(columns={"avg_inventory_value": "Average stock value", "fill_rate": "Fill rate"})
st.scatter_chart(plot, x="Average stock value", y="Fill rate", color="label", size=120)
show = summary[["label", "fill_rate", "stockout_free_weeks", "weeks_of_cover", "avg_inventory_value"]].rename(
    columns={"label": "Policy", "fill_rate": "Fill rate", "stockout_free_weeks": "Weeks without stock-out",
             "weeks_of_cover": "Weeks of cover", "avg_inventory_value": "Average stock value"})
st.dataframe(show.style.format({"Fill rate": "{:.1%}", "Weeks without stock-out": "{:.1%}",
                                "Weeks of cover": "{:.1f}", "Average stock value": "{:,.0f}"}),
             use_container_width=True, hide_index=True)
st.caption("Fill rate = units delivered ÷ units demanded. Compare policies at similar stock value: a better policy "
           "reaches a higher fill rate for the same money. Do not assume forecasting wins; the chart shows whether it does.")

# ---- 2. target vs achieved -------------------------------------------------------
st.subheader("2. Does the safety stock deliver the promised service?")
t = summary.dropna(subset=["target_service"])[["target_service", "stockout_free_weeks"]].rename(
    columns={"target_service": "Target service level", "stockout_free_weeks": "Achieved (weeks without stock-out)"})
st.dataframe(t.style.format("{:.1%}"), use_container_width=True, hide_index=True)
st.caption("Achieved service below target is common: forecast errors are correlated from week to week and demand is "
           "not normal. The replay measures it instead of assuming the formula is right.")

# ---- 3. by ABC -------------------------------------------------------------------
st.subheader("3. Differentiated service by ABC class")
abc = query("select abc_class, n_skus, fill_rate, stockout_free_weeks, weeks_of_cover, avg_inventory_value "
            "from ml.inv_summary_abc where policy = 'forecast_ss_abc' order by abc_class")
st.dataframe(abc.style.format({"fill_rate": "{:.1%}", "stockout_free_weeks": "{:.1%}",
                               "weeks_of_cover": "{:.1f}", "avg_inventory_value": "{:,.0f}"}),
             use_container_width=True, hide_index=True)

# ---- 4. order calculator ---------------------------------------------------------
st.subheader("4. Order calculator (levels for the next weekly review)")
params = query("select * from ml.reorder_params order by abc_class, order_up_to * unit_price desc")
labels = {r.stock_code: f"{r.stock_code} – {r.description}" for r in params.itertuples()}
code = st.selectbox("SKU", list(labels), format_func=lambda c: labels[c])
p = params[params["stock_code"] == code].iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Forecast, next %d weeks" % int(p.protection_weeks), f"{p.forecast_protection:.0f}")
c2.metric("Safety stock", f"{p.safety_stock:.0f}")
c3.metric("Order-up-to level", f"{p.order_up_to:.0f}")
c4.metric("Target service", f"{p.target_service:.0%}")
on_hand = st.number_input("Stock on hand now", min_value=0, value=0, step=1)
on_order = st.number_input("Already on order", min_value=0, value=0, step=1)
qty = max(0, int(p.order_up_to) - int(on_hand) - int(on_order))
st.success(f"Recommended order quantity: **{qty}** units  (order-up-to {int(p.order_up_to)} − stock {int(on_hand)} − on order {int(on_order)})")
with st.expander("All SKUs"):
    st.dataframe(params[["stock_code", "description", "abc_class", "model", "forecast_protection", "safety_stock",
                         "order_up_to", "reorder_point", "target_service"]]
                 .style.format({"forecast_protection": "{:.0f}", "safety_stock": "{:.0f}", "order_up_to": "{:.0f}",
                                "reorder_point": "{:.0f}", "target_service": "{:.0%}"}),
                 use_container_width=True, hide_index=True)
