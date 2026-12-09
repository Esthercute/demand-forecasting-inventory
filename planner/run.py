"""Glue shared by the command line and the web app."""
from __future__ import annotations

import pandas as pd

from .columns import SALES_ROLES, STOCK_ROLES, detect
from .engine import PlanParams, PlanResult, plan
from .load import build_weekly_panel, prepare_sales


def load_stock(df: pd.DataFrame, mapping: dict | None = None) -> pd.DataFrame:
    """Stock table indexed by SKU with columns on_hand, on_order, moq, pack, cost (those that exist)."""
    m = mapping or detect(df.columns, STOCK_ROLES)
    if not m.get("sku"):
        raise ValueError("The stock file needs a SKU column.")
    out = pd.DataFrame({"on_hand": pd.to_numeric(df[m["on_hand"]], errors="coerce") if m.get("on_hand") else float("nan")})
    for k in ("on_order", "moq", "pack", "cost"):
        if m.get(k):
            out[k] = pd.to_numeric(df[m[k]], errors="coerce")
    out.index = df[m["sku"]].astype(str).str.strip()
    return out[~out.index.duplicated(keep="last")]


def run_plan(sales_df: pd.DataFrame, stock_df: pd.DataFrame | None, params: PlanParams, sales_mapping: dict | None = None,
             stock_mapping: dict | None = None, sku_regex: str | None = None, drop_partial: bool = True) -> PlanResult:
    mapping = sales_mapping or detect(sales_df.columns, SALES_ROLES)
    clean, notes = prepare_sales(sales_df, mapping, sku_regex or None)
    panel = build_weekly_panel(clean, drop_partial=drop_partial)
    revenue = prices = desc = None
    if "price" in clean and clean["price"].notna().any():
        revenue = (clean["units"] * clean["price"]).groupby(clean["stock_code"]).sum()
        prices = revenue / clean.groupby("stock_code")["units"].sum()
    if "description" in clean:
        desc = clean.drop_duplicates("stock_code", keep="last").set_index("stock_code")["description"]
    stock = load_stock(stock_df, stock_mapping) if stock_df is not None else None
    return plan(panel, params, revenue=revenue, stock=stock, descriptions=desc, prices=prices, notes=notes)
