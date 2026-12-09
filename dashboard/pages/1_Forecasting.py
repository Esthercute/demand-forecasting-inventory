"""Forecast accuracy, champion models and per-SKU forecasts (results of `make forecast`)."""
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

DB = Path(__file__).resolve().parents[2] / "data" / "warehouse.duckdb"

st.set_page_config(page_title="Forecasting", page_icon="📈", layout="wide")
st.title("📈 Forecasting – model comparison")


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
    info = query("select * from ml.run_info").iloc[0]
except Exception:
    st.warning("No forecasting results yet. Run `make forecast` in the terminal, then reload this page.")
    st.stop()

st.caption(
    f"{int(info.n_skus)} SKUs · weekly data {info.first_week.date()} to {info.last_week.date()} · "
    f"{int(info.folds)} rolling backtest origins × {int(info.horizon)}-week horizon. "
    "Each model only saw data before its forecast origin."
)

# ---- overall comparison -------------------------------------------------------
st.subheader("1. Which model is most accurate?")
overall = query("select * from ml.metrics_overall order by wape")
best = overall.iloc[0]
c1, c2, c3 = st.columns(3)
c1.metric("Best model (lowest WAPE)", best["model"])
c2.metric("Its WAPE", f"{best.wape:.1%}")
c3.metric("Its bias", f"{best.bias:+.1%}")
left, right = st.columns(2)
left.markdown("**WAPE by model** (lower is better)")
left.bar_chart(overall.set_index("model")["wape"])
right.dataframe(
    overall[["model", "n", "wape", "bias", "mae"]].style.format(
        {"n": "{:,}", "wape": "{:.1%}", "bias": "{:+.1%}", "mae": "{:.2f}"}),
    use_container_width=True, hide_index=True)
st.caption("WAPE = total absolute error ÷ total demand. Bias = total forecast minus total demand, as a share of demand: "
           "negative means under-forecasting, which leads to stock-outs.")

# ---- by pattern ---------------------------------------------------------------
st.subheader("2. Best model depends on the demand pattern")
pat = query("select demand_pattern, model, wape, bias from ml.metrics_pattern")
st.markdown("**WAPE** by demand pattern and model")
st.dataframe(pat.pivot(index="demand_pattern", columns="model", values="wape").style.format("{:.1%}"),
             use_container_width=True)
st.markdown("**Bias** by demand pattern and model")
st.dataframe(pat.pivot(index="demand_pattern", columns="model", values="bias").style.format("{:+.1%}"),
             use_container_width=True)
champ = query("select demand_pattern, model, wape, bias, reason from ml.champions")
st.markdown("**Champion model per demand pattern** (lowest WAPE with bias inside the limit)")
st.dataframe(champ.style.format({"wape": "{:.1%}", "bias": "{:+.1%}"}), use_container_width=True, hide_index=True)

hor = query("select horizon, model, wape from ml.metrics_horizon")
st.markdown("**Error grows with the horizon**")
st.line_chart(hor.pivot(index="horizon", columns="model", values="wape"))

# ---- SKU explorer -------------------------------------------------------------
st.subheader("3. One SKU: backtest and next weeks")
skus = query(
    "select distinct b.stock_code, p.description, p.total_revenue from ml.backtest b "
    "join dim_sku_profile p using (stock_code) order by p.total_revenue desc")
labels = {r.stock_code: f"{r.stock_code} – {r.description}" for r in skus.itertuples()}
code = st.selectbox("SKU", list(labels), format_func=lambda c: labels[c])
models = sorted(overall["model"])
default = [m for m in [best["model"], "seasonal_naive"] if m in models]
chosen = st.multiselect("Models to show", models, default=default)
h1 = query("select target_week, actual, model, forecast from ml.backtest "
           "where stock_code = ? and horizon = 1 order by target_week", (code,))
if h1.empty:
    st.info("This SKU has no backtest rows.")
else:
    st.markdown("**One-week-ahead backtest vs actual demand**")
    wide = h1[h1["model"].isin(chosen)].pivot(index="target_week", columns="model", values="forecast")
    wide.insert(0, "actual", h1.drop_duplicates("target_week").set_index("target_week")["actual"])
    st.line_chart(wide)
nxt = query("select week_start, horizon, model, forecast from ml.forecast_next "
            "where stock_code = ? order by week_start", (code,))
if len(nxt):
    st.markdown(f"**Forecast for the next {len(nxt)} weeks** (champion model: {nxt['model'].iloc[0]})")
    st.dataframe(nxt.style.format({"forecast": "{:.1f}"}), use_container_width=True, hide_index=True)
