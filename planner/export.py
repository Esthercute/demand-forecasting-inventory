"""Excel export of a plan."""
from __future__ import annotations

import io

import pandas as pd

from .engine import PlanResult


def to_excel(result: PlanResult) -> bytes:
    buf = io.BytesIO()
    notes = pd.DataFrame([(k.replace("_", " "), v) for k, v in result.notes.items()], columns=["item", "value"])
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        result.orders.to_excel(xw, sheet_name="Orders", index=False)
        result.assumptions.to_excel(xw, sheet_name="Assumptions", index=False)
        result.forecast.to_excel(xw, sheet_name="Forecast", index=False)
        result.model_accuracy.to_excel(xw, sheet_name="Model accuracy", index=False)
        result.champions.to_excel(xw, sheet_name="Model per pattern", index=False)
        result.excluded.to_excel(xw, sheet_name="Excluded SKUs", index=False)
        notes.to_excel(xw, sheet_name="Data notes", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in list(col)[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 48)
    return buf.getvalue()
