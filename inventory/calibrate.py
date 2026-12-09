"""Forecast-error coefficient per SKU, estimated ONLY from errors that were known before the simulation."""
from __future__ import annotations

import numpy as np


def calibrate_error_coeff(Y: np.ndarray, forecasts: np.ndarray, origins, known_until: int,
                          segments, shrink: float = 0.5, min_obs: int = 8) -> np.ndarray:
    """c = RMSE of forecast errors / mean demand, shrunk towards the median c of the SKU's segment.

    Y: SKU x week demand. forecasts: (origins, SKUs, H). Only (origin, horizon) pairs whose target
    week index is <= known_until are used, so nothing from the evaluation period leaks in.
    """
    S, H = forecasts.shape[1], forecasts.shape[2]
    sq, act, cnt = np.zeros(S), np.zeros(S), np.zeros(S)
    for k, o in enumerate(origins):
        for h in range(1, H + 1):
            t = o + h
            if t > known_until or t >= Y.shape[1]:
                continue
            f, a = forecasts[k, :, h - 1], Y[:, t]
            ok = ~np.isnan(f) & ~np.isnan(a)
            sq[ok] += (a[ok] - f[ok]) ** 2
            act[ok] += a[ok]
            cnt[ok] += 1
    with np.errstate(all="ignore"):
        mean_a = act / cnt
        c_sku = np.sqrt(sq / cnt) / mean_a
    c_sku = np.where((cnt >= min_obs) & np.isfinite(c_sku) & (mean_a > 0), c_sku, np.nan)

    segments = np.asarray(segments)
    global_c = np.nanmedian(c_sku) if np.isfinite(c_sku).any() else 1.0
    out = np.empty(S)
    seg_c = {s: (np.nanmedian(c_sku[segments == s]) if np.isfinite(c_sku[segments == s]).any() else global_c)
             for s in np.unique(segments)}
    for i in range(S):
        cs = seg_c[segments[i]]
        out[i] = cs if np.isnan(c_sku[i]) else shrink * c_sku[i] + (1 - shrink) * cs
    return out
