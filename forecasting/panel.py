"""Turn the gold weekly-demand table into a SKU x week matrix."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Panel:
    codes: list          # SKU codes, one per row
    weeks: pd.DatetimeIndex  # Monday of each week, one per column
    Y: np.ndarray        # shape (SKUs, weeks); NaN before a SKU's first sale

    @property
    def T(self) -> int:
        return self.Y.shape[1]


def build_panel(df: pd.DataFrame, drop_first: int = 1, drop_last: int = 1) -> Panel:
    """df needs columns stock_code, week_start, units (dense inside each SKU's life).

    Weeks after a SKU's last sale are filled with 0 (no sales), weeks before its first
    sale stay NaN (not launched yet). The first and last calendar weeks are dropped by
    default because the source data usually covers them only partially.
    """
    df = df.copy()
    df["week_start"] = pd.to_datetime(df["week_start"])
    weeks = pd.date_range(df["week_start"].min(), df["week_start"].max(), freq="7D")
    if drop_first:
        weeks = weeks[drop_first:]
    if drop_last:
        weeks = weeks[:-drop_last]
    wide = (
        df.pivot_table(index="stock_code", columns="week_start", values="units", aggfunc="sum")
        .reindex(columns=weeks)
    )
    Y = wide.to_numpy(dtype=float)
    seen = np.cumsum(~np.isnan(Y), axis=1) > 0
    Y = np.where(seen, np.nan_to_num(Y, nan=0.0), np.nan)
    return Panel(codes=list(wide.index), weeks=weeks, Y=Y)


def extend_weeks(weeks: pd.DatetimeIndex, horizon: int) -> pd.DatetimeIndex:
    """Calendar weeks known in advance: the panel weeks plus `horizon` future ones."""
    future = pd.date_range(weeks[-1] + pd.Timedelta(days=7), periods=horizon, freq="7D")
    return weeks.append(future)
