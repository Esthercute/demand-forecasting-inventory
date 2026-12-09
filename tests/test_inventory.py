import numpy as np
import pandas as pd

from forecasting.panel import Panel
from inventory.calibrate import calibrate_error_coeff
from inventory.policy import order_up_to, z_from_service
from inventory.rolling import rolling_forecasts
from inventory.simulate import simulate_one


def make_panel(n_skus=12, T=110, seed=0):
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2020-01-06", periods=T, freq="7D")
    Y = rng.poisson(rng.uniform(3, 30, size=(n_skus, 1)), size=(n_skus, T)).astype(float)
    return Panel(codes=[f"S{i}" for i in range(n_skus)], weeks=weeks, Y=Y)


def test_z_from_service():
    assert abs(z_from_service(0.95) - 1.645) < 0.001
    assert abs(z_from_service(0.5)) < 1e-9


def test_order_up_to_adds_safety_stock():
    f = np.array([30.0])
    no_ss = order_up_to(f, np.array([0.5]), 3, 0.0)
    with_ss = order_up_to(f, np.array([0.5]), 3, 1.645)
    assert no_ss[0] == 30 and with_ss[0] > 30


def test_perfect_forecast_never_stocks_out():
    rng = np.random.default_rng(3)
    d = rng.integers(0, 40, size=20).astype(float)
    L, m = 2, 3
    padded = np.concatenate([d, np.zeros(m + 1)])
    # levels[k] = demand of the next m weeks, known exactly
    levels = np.array([padded[k:k + m].sum() for k in range(len(d) + 1)])
    r = simulate_one(d, levels, L)
    assert r["lost"] == 0 and r["stockout_weeks"] == 0


def test_no_stock_means_all_sales_lost_then_recovers():
    d = np.full(10, 5.0)
    r = simulate_one(d, np.zeros(11), lead_time=1)
    assert r["sold"] == 0 and r["lost"] == 50


def test_more_safety_stock_raises_service_and_inventory():
    rng = np.random.default_rng(5)
    d = rng.poisson(20, size=40).astype(float)
    f = np.full(len(d) + 1, 20.0 * 3)                # flat forecast of the 3-week protection interval
    res = []
    for z in (0.0, 1.0, 2.0):
        levels = np.ceil(f + z * 0.5 * f / np.sqrt(3))
        res.append(simulate_one(d, levels, 2))
    fill = [r["sold"] / r["demand"] for r in res]
    inv = [r["avg_on_hand"] for r in res]
    assert fill[0] <= fill[1] <= fill[2] and inv[0] < inv[1] < inv[2]


def test_rolling_forecasts_do_not_see_the_future():
    p = make_panel()
    q = Panel(codes=p.codes, weeks=p.weeks, Y=p.Y.copy())
    origins = [60, 70, 80]
    q.Y[:, 81:] = 999.0                                # everything after the last origin
    models = {c: "ses" for c in p.codes}
    a, b = rolling_forecasts(p, models, 3, origins, use_gbm=False)
    a2, b2 = rolling_forecasts(q, models, 3, origins, use_gbm=False)
    assert np.allclose(a, a2) and np.allclose(b, b2)


def test_calibration_ignores_the_simulation_period():
    p = make_panel()
    origins = list(range(50, 100))
    models = {c: "mean_13" for c in p.codes}
    fc, _ = rolling_forecasts(p, models, 3, origins, use_gbm=False)
    known = 89                                         # first simulated week would be 90
    seg = ["x"] * len(p.codes)
    c1 = calibrate_error_coeff(p.Y, fc, origins, known, seg)
    q = p.Y.copy()
    q[:, known + 1:] = 500.0                           # change only what happens in the simulation
    c2 = calibrate_error_coeff(q, fc, origins, known, seg)
    assert np.allclose(c1, c2) and np.all(c1 > 0)
