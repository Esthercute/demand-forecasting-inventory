"""Rolling-origin backtest and final forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .gbm import gbm_forecast, make_regressor, week_of_year
from .models import STAT_MODELS, _clean, mean_13
from .panel import Panel, extend_weeks

MIN_HISTORY = 26   # weeks of history needed before a SKU is evaluated


def origins(T: int, horizon: int, folds: int) -> list[int]:
    """Index of the last observed week of each fold, oldest first.
    The last fold's targets end exactly at the last week of the panel."""
    return [T - 1 - horizon * k for k in range(folds, 0, -1)]


def run_backtest(panel: Panel, horizon: int = 4, folds: int = 6, models=None, use_gbm: bool = True,
                 gbm_kwargs: dict | None = None) -> pd.DataFrame:
    """Forecast `horizon` weeks ahead from several origins and compare with what happened.

    Each model only receives data up to the origin, so nothing leaks from the future.
    Returns a long table: stock_code, origin_week, horizon, target_week, actual, model, forecast.
    """
    models = dict(STAT_MODELS if models is None else models)
    weeks_ext = extend_weeks(panel.weeks, horizon)
    woy = week_of_year(weeks_ext)
    gbm_kwargs = gbm_kwargs or {}
    records = []

    for o in origins(panel.T, horizon, folds):
        if o < MIN_HISTORY:
            continue
        hist_all = panel.Y[:, : o + 1]                 # the ONLY data models may see
        actual_all = panel.Y[:, o + 1: o + 1 + horizon]
        gbm_out = gbm_forecast(hist_all, woy, horizon, **gbm_kwargs) if use_gbm else None

        for i, code in enumerate(panel.codes):
            hist = _clean(hist_all[i])
            actual = actual_all[i]
            if len(hist) < MIN_HISTORY or np.isnan(actual).any():
                continue
            preds = {name: fn(hist, horizon) for name, fn in models.items()}
            if gbm_out is not None and not np.isnan(gbm_out[i]).any():
                preds["lgbm"] = gbm_out[i]
            for name, f in preds.items():
                for h in range(horizon):
                    records.append((code, panel.weeks[o], h + 1, panel.weeks[o + 1 + h], float(actual[h]), name, float(f[h])))

    return pd.DataFrame(records, columns=["stock_code", "origin_week", "horizon", "target_week", "actual", "model", "forecast"])


def forecast_next(panel: Panel, champion_by_code: dict, horizon: int = 4, use_gbm: bool = True,
                  gbm_kwargs: dict | None = None) -> pd.DataFrame:
    """Forecast the weeks after the panel's last week with each SKU's champion model."""
    weeks_ext = extend_weeks(panel.weeks, horizon)
    future = weeks_ext[panel.T:]
    gbm_out = None
    if use_gbm and "lgbm" in set(champion_by_code.values()):
        gbm_out = gbm_forecast(panel.Y, week_of_year(weeks_ext), horizon, **(gbm_kwargs or {}))
    rows = []
    for i, code in enumerate(panel.codes):
        model = champion_by_code.get(code)
        if model is None:
            continue
        hist = _clean(panel.Y[i])
        if model == "lgbm" and gbm_out is not None and not np.isnan(gbm_out[i]).any():
            f = gbm_out[i]
        elif model in STAT_MODELS:
            f = STAT_MODELS[model](hist, horizon)
        else:
            model, f = "mean_13", mean_13(hist, horizon)   # fallback
        for h in range(horizon):
            rows.append((code, future[h], h + 1, model, float(f[h])))
    return pd.DataFrame(rows, columns=["stock_code", "week_start", "horizon", "model", "forecast"])
