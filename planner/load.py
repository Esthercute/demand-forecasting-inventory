"""Read an uploaded sales file and turn it into a clean SKU x week panel."""
from __future__ import annotations

import io
import re

import pandas as pd

from forecasting.panel import Panel, build_panel


def read_table(data: bytes, filename: str) -> pd.DataFrame:
    """CSV (utf-8 or latin-1, comma/semicolon/tab) or Excel (all sheets are stacked)."""
    name = filename.lower()
    if name.endswith((".xlsx", ".xlsm")):
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, dtype=str, engine="openpyxl")
        frames = [df for df in sheets.values() if df.shape[1] >= 3]
        if not frames:
            raise ValueError("The workbook has no sheet with data columns.")
        df = pd.concat(frames, ignore_index=True)
    elif name.endswith((".csv", ".txt")):
        df = None
        for enc in ("utf-8-sig", "latin-1"):
            try:
                df = pd.read_csv(io.BytesIO(data), dtype=str, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        if df is not None and df.shape[1] == 1:
            df = pd.read_csv(io.BytesIO(data), dtype=str, sep=None, engine="python", encoding="utf-8-sig")
        if df is None:
            raise ValueError("Could not read the CSV file.")
    else:
        raise ValueError("Supported files: .csv, .xlsx")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def prepare_sales(df: pd.DataFrame, mapping: dict, sku_regex: str | None = None):
    """Clean transactions. Returns (clean dataframe, notes dict). Rows are never dropped silently."""
    for role in ("date", "sku", "qty"):
        if not mapping.get(role) or mapping[role] not in df.columns:
            raise ValueError(f"Please choose the column for: {role}")
    notes = {"rows_read": int(len(df))}
    out = pd.DataFrame({
        "stock_code": df[mapping["sku"]].astype(str).str.strip(),
        "units": pd.to_numeric(df[mapping["qty"]], errors="coerce"),
    })
    raw_dates = df[mapping["date"]]
    d = pd.to_datetime(raw_dates, errors="coerce")
    if d.isna().mean() > 0.5:                      # maybe day-first dates
        d2 = pd.to_datetime(raw_dates, errors="coerce", dayfirst=True)
        if d2.isna().sum() < d.isna().sum():
            d = d2
    out["date"] = d
    if mapping.get("desc") and mapping["desc"] in df.columns:
        out["description"] = df[mapping["desc"]].astype(str).str.strip()
    if mapping.get("price") and mapping["price"] in df.columns:
        out["price"] = pd.to_numeric(df[mapping["price"]], errors="coerce")

    def drop(mask, key):
        nonlocal out
        notes[key] = int(mask.sum())
        out = out[~mask]

    drop(out["date"].isna() | out["stock_code"].isin(["", "nan", "None"]) | out["units"].isna(), "dropped_missing_values")
    drop(out["units"] <= 0, "dropped_non_positive_quantity")          # returns / cancellations
    if sku_regex:
        drop(~out["stock_code"].str.match(sku_regex), "dropped_sku_filter")
    notes["rows_used"] = int(len(out))
    if out.empty:
        raise ValueError("No usable sales rows after cleaning. Check the column choices.")
    return out.reset_index(drop=True), notes


def build_weekly_panel(clean: pd.DataFrame, drop_partial: bool = True) -> Panel:
    """Aggregate to weeks (Monday start). Partial first / last weeks are dropped by default."""
    d = clean.copy()
    d["week_start"] = d["date"].dt.to_period("W-SUN").dt.start_time
    weekly = d.groupby(["stock_code", "week_start"], as_index=False)["units"].sum()
    drop_first = drop_last = 0
    if drop_partial:
        drop_first = 0 if d["date"].min().weekday() == 0 else 1
        drop_last = 0 if d["date"].max().weekday() == 6 else 1
    return build_panel(weekly, drop_first=drop_first, drop_last=drop_last)
