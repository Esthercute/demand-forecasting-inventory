"""Classical forecasting models in plain NumPy.

Every model has the signature  model(history, horizon) -> array of `horizon` values
and only ever sees the history it is given (no access to the future).
"""
from __future__ import annotations

import numpy as np

SEASON = 52  # weekly data, yearly seasonality


def _clean(y) -> np.ndarray:
    """Drop leading NaNs (weeks before the SKU existed)."""
    y = np.asarray(y, dtype=float)
    ok = ~np.isnan(y)
    if not ok.any():
        return y[:0]
    return y[np.argmax(ok):]


def _out(value: float, h: int) -> np.ndarray:
    return np.full(h, max(float(value), 0.0))


def naive(y, h):
    y = _clean(y)
    return _out(y[-1] if len(y) else 0.0, h)


def _moving_average(k: int):
    def model(y, h):
        y = _clean(y)
        return _out(y[-k:].mean() if len(y) else 0.0, h)

    model.__name__ = f"mean_{k}"
    return model


mean_4 = _moving_average(4)
mean_13 = _moving_average(13)


def seasonal_naive(y, h):
    """Same week last year; falls back to the 13-week mean if there is under a year of data."""
    y = _clean(y)
    n = len(y)
    if n < SEASON:
        return mean_13(y, h)
    return np.maximum(np.array([y[n - SEASON + k] for k in range(h)], dtype=float), 0.0)


_ALPHAS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9)


def ses(y, h):
    """Simple exponential smoothing; alpha chosen by one-step in-sample error."""
    y = _clean(y)[-104:]
    if len(y) < 2:
        return _out(y[-1] if len(y) else 0.0, h)
    best_sse, best_level = np.inf, y[0]
    for a in _ALPHAS:
        level, sse = y[0], 0.0
        for x in y[1:]:
            e = x - level
            sse += e * e
            level += a * e
        if sse < best_sse:
            best_sse, best_level = sse, level
    return _out(best_level, h)


def _croston(y, h, alpha: float, sba: bool):
    y = _clean(y)
    nz = np.flatnonzero(y > 0)
    if len(nz) == 0:
        return np.zeros(h)
    z = float(y[nz].mean())         # smoothed demand size, initialised with the mean size
    p = len(y) / len(nz)            # smoothed interval, initialised with the mean interval
    q = 0
    for x in y[nz[0] + 1:]:
        q += 1
        if x > 0:
            z += alpha * (x - z)
            p += alpha * (q - p)
            q = 0
    f = z / p
    if sba:
        f *= 1 - alpha / 2          # Syntetos-Boylan bias correction
    return _out(f, h)


def croston_sba(y, h):
    return _croston(y, h, alpha=0.1, sba=True)


def tsb(y, h, alpha: float = 0.1, beta: float = 0.1):
    """Teunter-Syntetos-Babai: smooths the probability of demand every period,
    so the forecast decays when a SKU stops selling."""
    y = _clean(y)
    nz = y[y > 0]
    if len(nz) == 0:
        return np.zeros(h)
    p, z = float((y > 0).mean()), float(nz[0])
    for x in y:
        if x > 0:
            p += beta * (1 - p)
            z += alpha * (x - z)
        else:
            p -= beta * p
    return _out(p * z, h)


STAT_MODELS = {
    "naive": naive,
    "mean_4": mean_4,
    "mean_13": mean_13,
    "seasonal_naive": seasonal_naive,
    "ses": ses,
    "croston_sba": croston_sba,
    "tsb": tsb,
}
