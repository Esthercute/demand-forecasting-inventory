"""Phase 4: calibrate safety stock on past errors, then replay the most recent weeks under several policies."""
from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting.panel import Panel

from .calibrate import calibrate_error_coeff
from .policy import order_up_to, z_from_service
from .rolling import rolling_forecasts
from .simulate import simulate_one

SERVICE_SWEEP = (0.80, 0.90, 0.95, 0.98, 0.99)
ABC_SERVICE = {"A": 0.98, "B": 0.95, "C": 0.90}
MIN_HISTORY_AT_FIRST_ORIGIN = 60

POLICY_LABELS = {
    "rule_of_thumb": "Rule of thumb: 13-week average + 1 week buffer",
    "forecast_only": "Forecast only (no safety stock)",
    "forecast_ss_abc": "Forecast + safety stock by ABC (A 98% / B 95% / C 90%)",
}
for _sl in SERVICE_SWEEP:
    POLICY_LABELS[f"forecast_ss_{int(round(_sl * 100))}"] = f"Forecast + safety stock at {int(round(_sl * 100))}%"


def run_inventory(panel: Panel, info: pd.DataFrame, lead_time: int = 2, sim_weeks: int = 20, cal_weeks: int = 16,
                  use_gbm: bool = True, gbm_kwargs: dict | None = None) -> dict:
    """info: stock_code, description, abc_class, demand_pattern, model, unit_price (any order of SKUs)."""
    info = info.drop_duplicates("stock_code").set_index("stock_code").reindex(panel.codes)
    m = lead_time + 1                                   # protection interval = lead time + weekly review
    T = panel.T
    S0 = T - sim_weeks                                  # first simulated week
    first_origin = S0 - 1 - cal_weeks
    if first_origin < MIN_HISTORY_AT_FIRST_ORIGIN:
        raise ValueError(f"Not enough history: need at least {MIN_HISTORY_AT_FIRST_ORIGIN + 1 + cal_weeks + sim_weeks} "
                         f"weeks, have {T}. Reduce --sim-weeks or --cal-weeks.")
    origins = list(range(first_origin, T))
    champ, base = rolling_forecasts(panel, info["model"].fillna("mean_13").to_dict(), m, origins,
                                    use_gbm=use_gbm, gbm_kwargs=gbm_kwargs)

    # safety stock coefficient, estimated only from errors known before the simulation starts
    c = calibrate_error_coeff(panel.Y, champ, origins, S0 - 1, info["demand_pattern"].fillna("na").to_numpy())

    sim = slice(cal_weeks, None)                        # origins S0-1 .. T-1  ->  W+1 reviews
    fsum = champ[sim, :, :m].sum(axis=2)
    f13 = base[sim, :, :m]
    abc = info["abc_class"].fillna("C").to_numpy()
    z_abc = np.array([z_from_service(ABC_SERVICE.get(a, 0.90)) for a in abc])

    levels = {"rule_of_thumb": np.ceil(f13.sum(axis=2) + f13[:, :, 0]), "forecast_only": np.ceil(fsum)}
    for sl in SERVICE_SWEEP:
        levels[f"forecast_ss_{int(round(sl * 100))}"] = order_up_to(fsum, c, m, z_from_service(sl))
    levels["forecast_ss_abc"] = order_up_to(fsum, c, m, z_abc)

    demand = panel.Y[:, S0:T]
    price = info["unit_price"].fillna(0.0).to_numpy()
    eligible = [i for i in range(len(panel.codes))
                if not np.isnan(panel.Y[i, S0 - 1]) and not np.isnan(demand[i]).any()
                and np.isfinite(c[i]) and not np.isnan(fsum[:, i]).any() and not np.isnan(f13[:, i]).any()]

    rows = []
    for name, lv in levels.items():
        for i in eligible:
            r = simulate_one(demand[i], lv[:, i], lead_time)
            rows.append({"stock_code": panel.codes[i], "abc_class": abc[i], "policy": name,
                         **r, "avg_value": r["avg_on_hand"] * price[i]})
    sku = pd.DataFrame(rows)
    sku["fill_rate"] = sku["sold"] / sku["demand"].where(sku["demand"] > 0)
    sku["demand_per_week"] = sku["demand"] / sku["weeks"]

    def summarize(df, by):
        g = df.groupby(by).agg(n_skus=("stock_code", "nunique"), demand=("demand", "sum"), sold=("sold", "sum"),
                               stockout_weeks=("stockout_weeks", "sum"), weeks=("weeks", "sum"),
                               avg_on_hand=("avg_on_hand", "sum"), avg_inventory_value=("avg_value", "sum"),
                               demand_per_week=("demand_per_week", "sum")).reset_index()
        g["fill_rate"] = g["sold"] / g["demand"]
        g["stockout_free_weeks"] = 1 - g["stockout_weeks"] / g["weeks"]
        g["weeks_of_cover"] = g["avg_on_hand"] / g["demand_per_week"]
        return g.drop(columns=["demand", "sold", "stockout_weeks", "weeks", "avg_on_hand", "demand_per_week"])

    summary = summarize(sku, "policy")
    summary["label"] = summary["policy"].map(POLICY_LABELS)
    summary["target_service"] = summary["policy"].map(
        lambda p: int(p.rsplit("_", 1)[1]) / 100 if p.startswith("forecast_ss_") and p[-2:].isdigit() else np.nan)
    by_abc = summarize(sku, ["policy", "abc_class"])

    # parameters to use at the next review (data up to the last week)
    now = champ[-1]                                     # origin T-1
    fs_now = now[:, :m].sum(axis=1)
    fl_now = now[:, :lead_time].sum(axis=1)
    safety = z_abc * c * fs_now / np.sqrt(m)
    params = pd.DataFrame({
        "stock_code": panel.codes, "description": info["description"].to_numpy(), "abc_class": abc,
        "demand_pattern": info["demand_pattern"].to_numpy(), "model": info["model"].to_numpy(),
        "unit_price": price, "lead_time_weeks": lead_time, "protection_weeks": m,
        "target_service": [ABC_SERVICE.get(a, 0.90) for a in abc], "error_coeff": c,
        "forecast_protection": fs_now, "safety_stock": safety,
        "order_up_to": np.ceil(fs_now + safety),
        "reorder_point": np.ceil(fl_now + z_abc * c * fl_now / np.sqrt(lead_time)),
    }).dropna(subset=["forecast_protection", "error_coeff"])

    run_info = pd.DataFrame([{"ran_at": pd.Timestamp.now(), "lead_time_weeks": lead_time, "review_weeks": 1,
                              "sim_weeks": sim_weeks, "cal_weeks": cal_weeks, "n_skus": len(eligible),
                              "sim_start": panel.weeks[S0], "sim_end": panel.weeks[-1]}])
    return {"inv_sku": sku, "inv_summary": summary, "inv_summary_abc": by_abc,
            "reorder_params": params, "inv_run_info": run_info}
