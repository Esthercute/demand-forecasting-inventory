"""One global gradient-boosting model for all SKUs (LightGBM when installed).

Direct multi-horizon strategy: a single model learns y[t+h] from the history up to t,
with the horizon h as a feature. Targets and lag features are divided by each SKU's
recent average, so SKUs of very different scale can share one model.
Features only use data up to the cutoff week, so there is no look-ahead.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

LAGS = (0, 1, 2, 3, 7, 12, 25, 51)   # weeks back from the cutoff
MIN_TRAIN_CUTOFF = 12
MIN_ACTIVE_WEEKS = 8
MIN_TRAIN_ROWS = 200


def make_regressor(seed: int = 0, n_jobs: int = 1, n_estimators: int = 300):
    try:
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=n_estimators, learning_rate=0.05, num_leaves=31, min_child_samples=20,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=seed, n_jobs=n_jobs, verbosity=-1,
        )
    except ImportError:  # keeps the code usable without LightGBM
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(max_iter=min(n_estimators, 200), learning_rate=0.05, random_state=seed)


def week_of_year(weeks: pd.DatetimeIndex) -> np.ndarray:
    return weeks.isocalendar().week.to_numpy().astype(float)


def _base_features(Yc: np.ndarray):
    """Features at cutoff c = last column of Yc, for every SKU. Returns (F, scale, ok)."""
    S, n = Yc.shape
    c = n - 1
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        win = Yc[:, max(0, c - 51):]
        scale = np.nanmean(win, axis=1)
        scale = np.where(np.isfinite(scale) & (scale > 0), scale, np.nan)
        cols = []
        for k in LAGS:
            cols.append(Yc[:, c - k] / scale if c - k >= 0 else np.full(S, np.nan))
        for w in (4, 13, 52):
            cols.append(np.nanmean(Yc[:, max(0, c - w + 1):], axis=1) / scale)
        last13 = Yc[:, max(0, c - 12):]
        valid13 = ~np.isnan(last13)
        cols.append(((last13 > 0) & valid13).sum(1) / np.maximum(valid13.sum(1), 1))
        pos = np.where(win > 0, np.arange(win.shape[1]), -1).max(axis=1)
        cols.append(np.where(pos >= 0, win.shape[1] - 1 - pos, 52).astype(float))
        cols.append(np.log1p(scale))
        valid = ~np.isnan(Yc)
        first = valid.argmax(axis=1)
        weeks_active = np.where(valid.any(axis=1), c - first + 1, 0).astype(float)
        cols.append(weeks_active)
    F = np.column_stack(cols)
    ok = valid[:, c] & np.isfinite(scale) & (weeks_active >= MIN_ACTIVE_WEEKS)
    return F, scale, ok


def _with_horizon(F: np.ndarray, woy_target: float, h: int) -> np.ndarray:
    n = F.shape[0]
    return np.column_stack([F, np.full(n, woy_target), np.full(n, float(h))])


def build_training(Y: np.ndarray, woy: np.ndarray, H: int):
    """All (SKU, cutoff, horizon) examples whose target lies inside Y."""
    last = Y.shape[1] - 1
    Xs, ys = [], []
    for c in range(MIN_TRAIN_CUTOFF, last):
        F, scale, ok = _base_features(Y[:, : c + 1])
        for h in range(1, H + 1):
            t = c + h
            if t > last:
                break
            target = Y[:, t]
            m = ok & ~np.isnan(target)
            if not m.any():
                continue
            Xs.append(_with_horizon(F[m], woy[t], h))
            ys.append(target[m] / scale[m])
    if not Xs:
        return np.empty((0, 0)), np.empty(0)
    return np.vstack(Xs), np.concatenate(ys)


def gbm_forecast(Y: np.ndarray, woy: np.ndarray, H: int, seed: int = 0, n_jobs: int = 1,
                 n_estimators: int = 300, regressor_factory=make_regressor) -> np.ndarray:
    """Train on Y (history only) and forecast the next H weeks for every SKU.

    woy must hold the week-of-year for every week in Y plus the next H weeks.
    Returns an array (SKUs, H); NaN where a SKU is not eligible.
    """
    out = np.full((Y.shape[0], H), np.nan)
    X, y = build_training(Y, woy, H)
    if len(y) < MIN_TRAIN_ROWS:
        return out
    model = regressor_factory(seed, n_jobs, n_estimators) if regressor_factory is make_regressor \
        else regressor_factory(seed)
    model.fit(X, y)
    last = Y.shape[1] - 1
    F, scale, ok = _base_features(Y)
    if not ok.any():
        return out
    for h in range(1, H + 1):
        Xh = _with_horizon(F[ok], woy[last + h], h)
        out[ok, h - 1] = np.maximum(model.predict(Xh) * scale[ok], 0.0)
    return out
