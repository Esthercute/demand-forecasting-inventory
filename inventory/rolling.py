"""Weekly rolling forecasts: for every origin week, forecasts made from the data available then."""
from __future__ import annotations

import numpy as np

from forecasting.gbm import gbm_forecast, week_of_year
from forecasting.models import STAT_MODELS, _clean, mean_13
from forecasting.panel import Panel, extend_weeks


def rolling_forecasts(panel: Panel, model_by_code: dict, horizon: int, origins, use_gbm: bool = True,
                      gbm_kwargs: dict | None = None):
    """Returns (champion forecasts, 13-week-mean forecasts), each of shape (origins, SKUs, horizon).

    The forecast for origin o only sees panel.Y[:, :o+1]."""
    woy = week_of_year(extend_weeks(panel.weeks, horizon))
    S, O = len(panel.codes), len(origins)
    champ = np.full((O, S, horizon), np.nan)
    base = np.full((O, S, horizon), np.nan)
    need_gbm = use_gbm and "lgbm" in set(model_by_code.values())
    for k, o in enumerate(origins):
        hist_all = panel.Y[:, : o + 1]
        gout = gbm_forecast(hist_all, woy, horizon, **(gbm_kwargs or {})) if need_gbm else None
        for i, code in enumerate(panel.codes):
            hist = _clean(hist_all[i])
            if len(hist) == 0:
                continue
            base[k, i] = mean_13(hist, horizon)
            name = model_by_code.get(code, "mean_13")
            if name == "lgbm":
                f = gout[i] if gout is not None and not np.isnan(gout[i]).any() else mean_13(hist, horizon)
            else:
                f = STAT_MODELS.get(name, mean_13)(hist, horizon)
            champ[k, i] = f
    return champ, base
