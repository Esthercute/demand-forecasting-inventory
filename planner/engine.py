"""The planning engine: classify -> backtest models -> forecast -> safety stock -> order quantities."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from forecasting.backtest import MIN_HISTORY, forecast_next, run_backtest
from forecasting.metrics import choose_champions, summarize
from forecasting.panel import Panel
from inventory.policy import z_from_service

from .classify import classify


@dataclass
class PlanParams:
    lead_time: int = 2                      # weeks between placing and receiving an order
    service: dict = field(default_factory=lambda: {"A": 0.98, "B": 0.95, "C": 0.90})
    folds: int = 6                          # backtest origins used to compare models
    max_skus: int = 500
    min_active_weeks: int = 20
    recent_weeks: int = 8                   # SKU must have sold within this many weeks
    use_gbm: bool = False                   # LightGBM is slower; statistical models are the default
    max_abs_bias: float = 0.2
    shrink: float = 0.5


@dataclass
class PlanResult:
    orders: pd.DataFrame
    forecast: pd.DataFrame
    model_accuracy: pd.DataFrame
    champions: pd.DataFrame
    excluded: pd.DataFrame
    assumptions: pd.DataFrame
    classes: pd.DataFrame
    panel: Panel
    notes: dict


def error_coefficients(bt: pd.DataFrame, champion_by_code: dict, pattern_by_code: dict,
                       shrink: float = 0.5, min_obs: int = 8) -> pd.Series:
    """RMSE of the champion model's backtest errors / mean demand, shrunk towards the pattern median."""
    champ = pd.DataFrame({"stock_code": list(champion_by_code), "model": list(champion_by_code.values())})
    d = bt.merge(champ, on=["stock_code", "model"])
    d = d.assign(sq=(d["actual"] - d["forecast"]) ** 2)
    g = d.groupby("stock_code").agg(n=("actual", "size"), sq=("sq", "sum"), a=("actual", "sum"))
    with np.errstate(all="ignore"):
        c_sku = np.sqrt(g["sq"] / g["n"]) / (g["a"] / g["n"])
    c_sku = c_sku.where((g["n"] >= min_obs) & np.isfinite(c_sku) & (g["a"] > 0))
    pattern = pd.Series(pattern_by_code)
    codes = pattern.index
    c_full = c_sku.reindex(codes)
    seg = c_full.groupby(pattern).median()
    glob = float(np.nanmedian(c_full)) if c_full.notna().any() else 1.0
    seg_c = pattern.map(seg).fillna(glob)
    return (shrink * c_full + (1 - shrink) * seg_c).fillna(seg_c)


def apply_pack_rules(qty: pd.Series, moq: pd.Series | None, pack: pd.Series | None) -> pd.Series:
    """Round an order quantity up to the minimum order quantity and to a multiple of the pack size."""
    q = qty.astype(float).copy()
    need = q > 0
    if moq is not None:
        q = q.where(~need, np.maximum(q, moq.fillna(0)))
    if pack is not None:
        p = pack.fillna(1).clip(lower=1)
        q = q.where(~need, np.ceil(q / p) * p)
    return q


def plan(panel: Panel, params: PlanParams, revenue: pd.Series | None = None, stock: pd.DataFrame | None = None,
         descriptions: pd.Series | None = None, prices: pd.Series | None = None, notes: dict | None = None) -> PlanResult:
    notes = dict(notes or {})
    L = int(params.lead_time)
    if L < 1:
        raise ValueError("Lead time must be at least 1 week.")
    m = L + 1                                   # protection interval: lead time + weekly review
    H = max(4, m)
    T = panel.T
    folds = min(params.folds, (T - 1 - MIN_HISTORY) // H)
    if folds < 1:
        raise ValueError(f"Not enough history: need at least {MIN_HISTORY + 1 + H} full weeks, found {T}.")

    cls = classify(panel, revenue)
    reason = pd.Series("", index=cls.index)
    reason[cls["active_weeks"] < params.min_active_weeks] = f"sold in fewer than {params.min_active_weeks} weeks"
    reason[(reason == "") & (cls["weeks_since_last_sale"] > params.recent_weeks)] = f"no sales in the last {params.recent_weeks} weeks"
    reason[(reason == "") & (cls["weeks_in_range"] < MIN_HISTORY)] = f"less than {MIN_HISTORY} weeks of history"
    eligible = cls[reason == ""].sort_values("revenue", ascending=False)
    if len(eligible) > params.max_skus:
        reason[eligible.index[params.max_skus:]] = f"outside the top {params.max_skus} SKUs"
        eligible = eligible.head(params.max_skus)
    if eligible.empty:
        raise ValueError("No SKU has enough recent sales history to be planned.")
    excluded = cls[reason != ""].assign(reason=reason[reason != ""])[["reason", "active_weeks", "weeks_in_range", "abc_class"]]

    idx = [panel.codes.index(c) for c in eligible.index]
    sub = Panel(codes=list(eligible.index), weeks=panel.weeks, Y=panel.Y[idx])
    gbm_kwargs = {"n_estimators": 150} if params.use_gbm else None
    bt = run_backtest(sub, horizon=H, folds=folds, use_gbm=params.use_gbm, gbm_kwargs=gbm_kwargs)
    if bt.empty:
        raise ValueError("Not enough history to compare forecasting models.")
    pattern = eligible["demand_pattern"]
    bt = bt.merge(pattern.rename("demand_pattern").reset_index(), on="stock_code", how="left")

    overall = summarize(bt, "model").sort_values("wape")
    by_pattern = summarize(bt, ["demand_pattern", "model"])
    champs = choose_champions(by_pattern, "demand_pattern", params.max_abs_bias)
    fallback = str(overall.iloc[0]["model"])
    champ_by_pattern = dict(zip(champs["demand_pattern"], champs["model"]))
    champion_by_code = {c: champ_by_pattern.get(p, fallback) for c, p in pattern.items()}

    nxt = forecast_next(sub, champion_by_code, horizon=H, use_gbm=params.use_gbm, gbm_kwargs=gbm_kwargs)
    c = error_coefficients(bt, champion_by_code, pattern.to_dict(), params.shrink)

    f_prot = nxt[nxt["horizon"] <= m].groupby("stock_code")["forecast"].sum()
    f_lead = nxt[nxt["horizon"] <= L].groupby("stock_code")["forecast"].sum()
    out = pd.DataFrame(index=eligible.index)
    out["description"] = descriptions.reindex(out.index).fillna("") if descriptions is not None else ""
    out["abc_class"], out["xyz_class"], out["demand_pattern"] = eligible["abc_class"], eligible["xyz_class"], pattern
    out["model"] = pd.Series(champion_by_code)
    out["target_service"] = out["abc_class"].map(params.service).fillna(0.90)
    z = out["target_service"].map(z_from_service)
    out["avg_weekly_forecast"] = f_prot.reindex(out.index) / m
    out["forecast_protection"] = f_prot.reindex(out.index)
    out["safety_stock"] = z * c.reindex(out.index) * out["forecast_protection"] / np.sqrt(m)
    out["order_up_to"] = np.ceil(out["forecast_protection"] + out["safety_stock"])
    fl = f_lead.reindex(out.index)
    out["reorder_point"] = np.ceil(fl + z * c.reindex(out.index) * fl / np.sqrt(L))
    out["error_coeff"] = c.reindex(out.index)

    has_stock = stock is not None and len(stock) > 0
    if has_stock:
        st = stock.copy()
        st.index = st.index.astype(str)
        for col in ("on_hand", "on_order", "moq", "pack", "cost"):
            out[col] = pd.to_numeric(st[col], errors="coerce").reindex(out.index) if col in st else np.nan
        known = out["on_hand"].notna()
        out["inventory_position"] = out["on_hand"].fillna(0) + out["on_order"].fillna(0)
        need = (out["order_up_to"] - out["inventory_position"]).clip(lower=0)
        out["order_qty"] = apply_pack_rules(need, out["moq"] if "moq" in out and out["moq"].notna().any() else None,
                                            out["pack"] if "pack" in out and out["pack"].notna().any() else None)
        out.loc[~known, "order_qty"] = np.nan
        out["weeks_of_cover"] = out["on_hand"] / out["avg_weekly_forecast"].where(out["avg_weekly_forecast"] > 0)
        out["status"] = np.select(
            [~known, out["inventory_position"] < fl, out["order_qty"] > 0],
            ["No stock data", "URGENT: stock will not last the lead time", "Order"], default="OK")  # urgent = stock + on order < demand during the lead time
        notes["skus_without_stock_row"] = int((~known).sum())
    else:
        for col in ("on_hand", "on_order", "inventory_position", "order_qty", "weeks_of_cover"):
            out[col] = np.nan
        out["status"] = "No stock data"
    price = out["cost"] if "cost" in out and out["cost"].notna().any() else None
    if price is None and prices is not None:
        price = prices.reindex(out.index)
    out["unit_value"] = price if price is not None else np.nan
    out["order_value"] = out["order_qty"] * out["unit_value"]

    cols = ["description", "status", "abc_class", "xyz_class", "demand_pattern", "model", "on_hand", "on_order",
            "inventory_position", "weeks_of_cover", "avg_weekly_forecast", "forecast_protection", "safety_stock",
            "order_up_to", "reorder_point", "order_qty", "unit_value", "order_value", "target_service", "error_coeff"]
    orders = out[cols].reset_index().rename(columns={"index": "stock_code"})
    rank = {"URGENT: stock will not last the lead time": 0, "Order": 1, "No stock data": 2, "OK": 3}
    orders = orders.sort_values(["status", "order_value"], key=lambda s: s.map(rank) if s.name == "status" else -s.fillna(0)) \
                   .reset_index(drop=True)

    assumptions = pd.DataFrame([
        ("Lead time (weeks)", L), ("Review period (weeks)", 1), ("Protection interval (weeks)", m),
        ("Service level A / B / C", " / ".join(f"{params.service.get(k, 0.9):.0%}" for k in "ABC")),
        ("Forecast horizon (weeks)", H), ("Backtest origins", folds), ("SKUs planned", len(out)),
        ("SKUs excluded", len(excluded)), ("Weeks of history used", T),
        ("First / last week", f"{panel.weeks[0].date()} / {panel.weeks[-1].date()}"),
        ("Models compared", ", ".join(sorted(overall["model"]))),
    ], columns=["assumption", "value"])
    notes.update({"weeks": T, "skus_total": len(cls), "skus_planned": len(out), "skus_excluded": len(excluded)})
    return PlanResult(orders=orders, forecast=nxt, model_accuracy=overall, champions=champs, excluded=excluded.reset_index(),
                      assumptions=assumptions, classes=cls, panel=panel, notes=notes)
