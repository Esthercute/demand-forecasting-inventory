"""Replenishment planner: upload sales (and optionally stock) -> forecasts, safety stock and order quantities."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from planner.columns import SALES_ROLES, STOCK_ROLES, detect  # noqa: E402
from planner.engine import PlanParams  # noqa: E402
from planner.export import to_excel  # noqa: E402
from planner.load import read_table  # noqa: E402
from planner.run import run_plan  # noqa: E402
from planner.sample import make_sample  # noqa: E402

st.set_page_config(page_title="Replenishment planner", page_icon="🧮", layout="wide")
st.title("🧮 Replenishment planner")
st.caption("Upload your sales history and current stock. Get a demand forecast, safety stock and what to order this week.")

NONE = "(none)"

# ---------------------------------------------------------------- sidebar parameters
with st.sidebar:
    st.header("Settings")
    lead_time = st.slider("Supplier lead time (weeks)", 1, 8, 2)
    st.markdown("**Target service level**")
    sa = st.slider("A items (top 80% of revenue)", 0.80, 0.995, 0.98, 0.005, format="%.3f")
    sb = st.slider("B items (next 15%)", 0.80, 0.995, 0.95, 0.005, format="%.3f")
    sc = st.slider("C items (the rest)", 0.80, 0.995, 0.90, 0.005, format="%.3f")
    with st.expander("Advanced"):
        min_weeks = st.number_input("Minimum weeks with sales per SKU", 8, 80, 20)
        recent = st.number_input("SKU must have sold in the last N weeks", 1, 26, 8)
        max_skus = st.number_input("Maximum SKUs to plan (top by revenue)", 20, 5000, 500, step=20)
        drop_partial = st.checkbox("Drop partial first / last week", value=True)
        use_gbm = st.checkbox("Also compare LightGBM (slower)", value=False)
        regex = st.text_input("Keep only SKU codes matching (regex, optional)", value="")

# ---------------------------------------------------------------- inputs
st.subheader("1. Data")
c1, c2 = st.columns(2)
sales_file = c1.file_uploader("Sales history (.csv or .xlsx): date, SKU, quantity", type=["csv", "xlsx"])
stock_file = c2.file_uploader("Current stock (optional): SKU, on hand, on order, MOQ, pack size", type=["csv", "xlsx"])
use_sample = st.button("Try with sample data")
if use_sample:
    with st.spinner("Generating sample data..."):
        st.session_state["sample"] = make_sample()
if sales_file is not None:
    st.session_state.pop("sample", None)

sales_df = stock_df = None
if sales_file is not None:
    try:
        sales_df = read_table(sales_file.getvalue(), sales_file.name)
        if stock_file is not None:
            stock_df = read_table(stock_file.getvalue(), stock_file.name)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not read the file: {e}")
elif "sample" in st.session_state:
    sales_df, stock_df = st.session_state["sample"]
    st.info("Using generated sample data (a wholesaler with seasonal and intermittent products).")

if sales_df is None:
    st.stop()


def mapping_ui(df, roles, labels, key):
    guess = detect(df.columns, roles)
    cols = [NONE] + list(df.columns)
    out = {}
    grid = st.columns(len(roles))
    for g, (role, label) in zip(grid, labels.items()):
        default = cols.index(guess[role]) if guess[role] in cols else 0
        choice = g.selectbox(label, cols, index=default, key=f"{key}_{role}")
        out[role] = None if choice == NONE else choice
    return out


with st.expander("Column mapping (check that the columns were recognised)", expanded=False):
    st.markdown("**Sales file**")
    s_map = mapping_ui(sales_df, SALES_ROLES, {"date": "Date", "sku": "SKU", "qty": "Quantity",
                                               "desc": "Description", "price": "Unit price"}, "s")
    st.dataframe(sales_df.head(5), use_container_width=True)
    t_map = None
    if stock_df is not None:
        st.markdown("**Stock file**")
        t_map = mapping_ui(stock_df, STOCK_ROLES, {"sku": "SKU", "on_hand": "On hand", "on_order": "On order",
                                                   "moq": "MOQ", "pack": "Pack size", "cost": "Unit cost"}, "t")
        st.dataframe(stock_df.head(5), use_container_width=True)

# ---------------------------------------------------------------- run
st.subheader("2. Plan")
if st.button("Run plan", type="primary"):
    params = PlanParams(lead_time=lead_time, service={"A": sa, "B": sb, "C": sc}, max_skus=int(max_skus),
                        min_active_weeks=int(min_weeks), recent_weeks=int(recent), use_gbm=use_gbm)
    try:
        with st.spinner("Comparing forecasting models and computing order quantities..."):
            st.session_state["result"] = run_plan(sales_df, stock_df, params, s_map, t_map, regex or None, drop_partial)
    except ValueError as e:
        st.session_state.pop("result", None)
        st.error(str(e))

res = st.session_state.get("result")
if res is None:
    st.stop()

o = res.orders
n_urgent = int(o["status"].str.startswith("URGENT").sum())
n_order = int((o["order_qty"] > 0).sum()) if o["order_qty"].notna().any() else 0
m1, m2, m3, m4 = st.columns(4)
m1.metric("SKUs planned", f"{len(o):,}", help=f"{res.notes['skus_excluded']} SKUs were excluded (see Data & assumptions)")
m2.metric("SKUs to order", f"{n_order:,}" if o["order_qty"].notna().any() else "needs stock file")
m3.metric("Urgent", f"{n_urgent:,}" if o["order_qty"].notna().any() else "-")
total_value = o["order_value"].sum()
m4.metric("Order value", f"{total_value:,.0f}" if total_value else "-")

tab_orders, tab_sku, tab_acc, tab_data = st.tabs(["Orders", "SKU detail", "Model accuracy", "Data & assumptions"])

with tab_orders:
    statuses = sorted(o["status"].unique())
    pick = st.multiselect("Status", statuses, default=[s for s in statuses if s != "OK"] or statuses)
    abc = st.multiselect("ABC class", ["A", "B", "C"], default=["A", "B", "C"])
    view = o[o["status"].isin(pick) & o["abc_class"].isin(abc)]
    show = view[["stock_code", "description", "status", "abc_class", "demand_pattern", "on_hand", "on_order",
                 "avg_weekly_forecast", "safety_stock", "order_up_to", "order_qty", "order_value"]]
    st.dataframe(show.style.format({"on_hand": "{:,.0f}", "on_order": "{:,.0f}", "avg_weekly_forecast": "{:,.1f}",
                                    "safety_stock": "{:,.0f}", "order_up_to": "{:,.0f}", "order_qty": "{:,.0f}",
                                    "order_value": "{:,.0f}"}, na_rep=""),
                 use_container_width=True, hide_index=True)
    d1, d2 = st.columns(2)
    d1.download_button("Download full plan (Excel)", to_excel(res), "replenishment_plan.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    d2.download_button("Download this table (CSV)", show.to_csv(index=False).encode("utf-8-sig"), "orders.csv", "text/csv")
    st.caption("Order quantity = order-up-to level − (on hand + on order), raised to the MOQ and rounded up to the pack size. "
               "Urgent = stock plus on-order cannot cover the forecast demand during the lead time.")

with tab_sku:
    labels = {r.stock_code: f"{r.stock_code} – {r.description}" if r.description else r.stock_code for r in o.itertuples()}
    code = st.selectbox("SKU", list(labels), format_func=lambda c: labels[c])
    r = o[o["stock_code"] == code].iloc[0]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Class", f"{r.abc_class}{r.xyz_class}")
    k2.metric("Pattern", r.demand_pattern)
    k3.metric("Model", r.model)
    k4.metric("Safety stock", f"{r.safety_stock:,.0f}")
    k5.metric("Order-up-to", f"{r.order_up_to:,.0f}")
    i = res.panel.codes.index(code)
    hist = pd.Series(res.panel.Y[i], index=res.panel.weeks).dropna().tail(52)
    fc = res.forecast[res.forecast["stock_code"] == code].set_index("week_start")["forecast"]
    chart = pd.DataFrame({"history": hist, "forecast": fc}).sort_index()
    st.line_chart(chart)
    if r.status != "No stock data":
        st.write(f"On hand **{r.on_hand:,.0f}**, on order **{r.on_order:,.0f}** → recommended order **{r.order_qty:,.0f}** units "
                 f"(status: {r.status}).")

with tab_acc:
    st.markdown("**Backtest accuracy by model** (lower WAPE is better; bias below zero means under-forecasting)")
    acc = res.model_accuracy[["model", "n", "wape", "bias", "mae"]]
    st.dataframe(acc.style.format({"n": "{:,}", "wape": "{:.1%}", "bias": "{:+.1%}", "mae": "{:.2f}"}),
                 use_container_width=True, hide_index=True)
    st.markdown("**Model used for each demand pattern**")
    st.dataframe(res.champions.style.format({"wape": "{:.1%}", "bias": "{:+.1%}"}), use_container_width=True, hide_index=True)
    st.caption("Every model was tested on weeks it had not seen. The model with the lowest error and acceptable bias is used per demand pattern.")

with tab_data:
    st.markdown("**Assumptions**")
    st.dataframe(res.assumptions, use_container_width=True, hide_index=True)
    st.markdown("**What happened to your rows**")
    st.dataframe(pd.DataFrame([(k.replace("_", " "), v) for k, v in res.notes.items()], columns=["item", "value"]),
                 use_container_width=True, hide_index=True)
    st.markdown("**Excluded SKUs**")
    st.dataframe(res.excluded, use_container_width=True, hide_index=True)
