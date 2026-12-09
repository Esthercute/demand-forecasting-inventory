"""Inventory policy: weekly review, order-up-to level, safety stock from forecast error."""
from __future__ import annotations

from statistics import NormalDist

import numpy as np


def z_from_service(service_level: float) -> float:
    """Safety factor for a target cycle service level (probability of no stock-out per cycle)."""
    if not 0.5 <= service_level < 1.0:
        raise ValueError("service level must be in [0.5, 1)")
    return NormalDist().inv_cdf(service_level)


def order_up_to(forecast_sum: np.ndarray, c: np.ndarray, m: int, z) -> np.ndarray:
    """S = expected demand over the protection interval + safety stock.

    forecast_sum : forecast demand over the m weeks of the protection interval (lead time + review period)
    c            : forecast-error coefficient (weekly error / weekly demand), per SKU
    z            : safety factor (scalar or per SKU)
    Safety stock = z * sigma_m with sigma_m = c * weekly demand * sqrt(m) = c * forecast_sum / sqrt(m).
    """
    safety = z * c * forecast_sum / np.sqrt(m)
    return np.ceil(forecast_sum + safety)
