"""Replay the past week by week under an inventory policy (lost-sales model)."""
from __future__ import annotations

import numpy as np


def simulate_one(demand: np.ndarray, levels: np.ndarray, lead_time: int) -> dict:
    """Weekly-review, order-up-to policy.

    demand : demand of each simulated week (length W)
    levels : order-up-to level at each review, length W+1. levels[0] sets the opening stock;
             levels[t+1] is used at the end of week t (decided with data up to that week).
    An order placed at the end of week t arrives at the end of week t + lead_time, so it can serve week
    t + lead_time + 1: the protection interval is lead_time + 1 weeks.
    """
    W = len(demand)
    on_hand = float(levels[0])
    pipeline: dict[int, float] = {}
    sold = lost = onhand_sum = 0.0
    stockout_weeks = 0
    for t in range(W):
        d = float(demand[t])
        s = min(on_hand, d)
        on_hand -= s
        sold += s
        if d - s > 1e-9:
            lost += d - s
            stockout_weeks += 1
        on_hand += pipeline.pop(t, 0.0)                    # receipts at the end of the week
        position = on_hand + sum(pipeline.values())
        q = max(0.0, float(levels[t + 1]) - position)
        if q > 0:
            q = float(np.ceil(q))
            pipeline[t + lead_time] = pipeline.get(t + lead_time, 0.0) + q
        onhand_sum += on_hand
    total = float(np.sum(demand))
    return {"demand": total, "sold": sold, "lost": lost, "stockout_weeks": stockout_weeks,
            "weeks": W, "avg_on_hand": onhand_sum / W}
