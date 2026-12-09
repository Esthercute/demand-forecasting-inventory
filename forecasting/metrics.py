"""Forecast accuracy metrics. All use sums, so they are weighted by volume."""
from __future__ import annotations

import numpy as np
import pandas as pd


def wape(actual, forecast) -> float:
    """Weighted absolute percentage error = sum|error| / sum(actual)."""
    a, f = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    s = a.sum()
    return float("nan") if s <= 0 else float(np.abs(a - f).sum() / s)


def bias(actual, forecast) -> float:
    """Relative bias = sum(forecast - actual) / sum(actual). Positive = over-forecasting."""
    a, f = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    s = a.sum()
    return float("nan") if s <= 0 else float((f - a).sum() / s)


def summarize(df: pd.DataFrame, by) -> pd.DataFrame:
    """WAPE, bias and MAE of a long backtest table (columns actual, forecast) per group."""
    d = df.assign(err=df["forecast"] - df["actual"])
    d["abs_err"] = d["err"].abs()
    g = (
        d.groupby(by, dropna=False)
        .agg(n=("actual", "size"), actual=("actual", "sum"), abs_err=("abs_err", "sum"), err=("err", "sum"))
        .reset_index()
    )
    denom = g["actual"].where(g["actual"] > 0)
    g["wape"] = g["abs_err"] / denom
    g["bias"] = g["err"] / denom
    g["mae"] = g["abs_err"] / g["n"]
    return g.drop(columns=["abs_err", "err"])


def choose_champions(by_segment: pd.DataFrame, segment_col: str, max_abs_bias: float = 0.2) -> pd.DataFrame:
    """Best model per segment: lowest WAPE among models whose |bias| <= max_abs_bias.

    WAPE alone favours models that under-forecast intermittent items (predicting
    zero is often 'accurate'), which would cause stock-outs, hence the bias guard.
    If no model satisfies the guard, the lowest WAPE overall is used.
    """
    rows = []
    for seg, g in by_segment.groupby(segment_col):
        g = g.dropna(subset=["wape"])
        if g.empty:
            continue
        ok = g[g["bias"].abs() <= max_abs_bias]
        pool, reason = (ok, "lowest WAPE with |bias| within limit") if len(ok) else (g, "no model within bias limit; lowest WAPE")
        best = pool.sort_values("wape").iloc[0]
        rows.append({segment_col: seg, "model": best["model"], "wape": best["wape"], "bias": best["bias"], "reason": reason})
    return pd.DataFrame(rows)
