"""ABC / XYZ / demand pattern per SKU (same definitions as the dbt gold layer)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting.panel import Panel


def classify(panel: Panel, revenue: pd.Series | None = None) -> pd.DataFrame:
    """One row per SKU. ABC uses revenue (or total units if no price); XYZ the CV of weekly demand;
    pattern is Syntetos-Boylan (ADI 1.32, CV2 0.49)."""
    rows = []
    T = panel.T
    for i, code in enumerate(panel.codes):
        y = panel.Y[i]
        first = int(np.argmax(~np.isnan(y)))
        s = y[first:]
        pos = s[s > 0]
        active = len(pos)
        mean = s.mean()
        cv = s.std() / mean if mean > 0 else np.nan
        adi = len(s) / active if active else np.nan
        cv2 = (pos.std() / pos.mean()) ** 2 if active else np.nan
        last_pos = np.flatnonzero(s > 0)
        rows.append({"stock_code": code, "weeks_in_range": len(s), "active_weeks": active, "mean_units": mean,
                     "total_units": s.sum(), "cv": cv, "adi": adi, "cv2": cv2,
                     "weeks_since_last_sale": (len(s) - 1 - last_pos[-1]) if len(last_pos) else len(s)})
    df = pd.DataFrame(rows).set_index("stock_code")
    df["xyz_class"] = np.where(df["cv"] < 0.5, "X", np.where(df["cv"] < 1.0, "Y", "Z"))
    df["demand_pattern"] = np.select(
        [(df["adi"] < 1.32) & (df["cv2"] < 0.49), (df["adi"] >= 1.32) & (df["cv2"] < 0.49), (df["adi"] < 1.32)],
        ["smooth", "intermittent", "erratic"], default="lumpy")
    rev = df["total_units"] if revenue is None else revenue.reindex(df.index).fillna(0.0)
    order = rev.sort_values(ascending=False)
    # share of revenue made by the SKUs ranked ABOVE this one: a SKU is A while the SKUs before it
    # still make up less than 80%, so one dominant SKU is not pushed into class C
    before = (order.cumsum() - order) / order.sum() if order.sum() > 0 else order * 0
    abc = pd.Series(np.where(before < 0.80, "A", np.where(before < 0.95, "B", "C")), index=order.index)
    df["abc_class"] = abc.reindex(df.index)
    df["revenue"] = rev
    return df
