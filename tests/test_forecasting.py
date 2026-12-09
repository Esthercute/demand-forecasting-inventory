import numpy as np
import pandas as pd

from forecasting.backtest import forecast_next, origins, run_backtest
from forecasting.metrics import bias, choose_champions, summarize, wape
from forecasting.models import STAT_MODELS, croston_sba, mean_13, naive, seasonal_naive, ses, tsb
from forecasting.panel import Panel, build_panel


def make_panel(n_skus=30, T=130, seed=0):
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2020-01-06", periods=T, freq="7D")
    season = 1 + 0.5 * np.sin(2 * np.pi * np.arange(T) / 52)
    base = rng.uniform(2, 40, size=(n_skus, 1))
    Y = rng.poisson(base * season).astype(float)
    return Panel(codes=[f"S{i}" for i in range(n_skus)], weeks=weeks, Y=Y)


def test_wape_and_bias():
    a, f = np.array([10, 10]), np.array([12, 6])
    assert abs(wape(a, f) - 0.3) < 1e-9          # (2 + 4) / 20
    assert abs(bias(a, f) - (-0.1)) < 1e-9       # (18 - 20) / 20
    assert np.isnan(wape([0, 0], [1, 1]))


def test_models_on_constant_demand():
    y = np.full(60, 10.0)
    for fn in (naive, mean_13, ses, seasonal_naive, tsb):
        assert np.allclose(fn(y, 4), 10.0, atol=1e-6), fn.__name__
    assert np.allclose(croston_sba(y, 4), 10.0 * 0.95)   # SBA correction


def test_seasonal_naive_uses_same_week_last_year():
    y = np.arange(104, dtype=float)
    f = seasonal_naive(y, 4)
    assert list(f) == [52, 53, 54, 55]


def test_croston_on_intermittent_demand():
    y = np.zeros(80)
    y[::4] = 8.0                                   # 8 units every 4th week -> 2 per week
    f = croston_sba(y, 4)
    assert abs(f[0] - 2.0 * 0.95) < 0.2


def test_models_ignore_leading_nans_and_never_negative():
    y = np.concatenate([np.full(10, np.nan), np.zeros(30), np.array([3.0, 0, 0, 5.0])])
    for name, fn in STAT_MODELS.items():
        f = fn(y, 4)
        assert len(f) == 4 and np.all(f >= 0) and not np.any(np.isnan(f)), name


def test_origins_end_at_last_week():
    o = origins(T=100, horizon=4, folds=3)
    assert o == [87, 91, 95] and o[-1] + 4 == 99


def test_backtest_shape():
    p = make_panel()
    bt = run_backtest(p, horizon=4, folds=3, use_gbm=False)
    assert set(bt["horizon"]) == {1, 2, 3, 4}
    assert bt["origin_week"].nunique() == 3
    assert set(bt["model"]) == set(STAT_MODELS)
    assert bt["target_week"].max() == p.weeks[-1]


class _MeanRegressor:                      # tiny stand-in so the GBM path is testable anywhere
    def __init__(self, seed=0):
        pass

    def fit(self, X, y):
        self.m = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.m)


def test_no_future_leakage():
    """Changing weeks that are only ever *targets* must not change any forecast."""
    p = make_panel(seed=1)
    q = Panel(codes=p.codes, weeks=p.weeks, Y=p.Y.copy())
    q.Y[:, -4:] = np.random.default_rng(9).integers(500, 900, size=(len(p.codes), 4))   # last fold's targets
    kw = {"regressor_factory": _MeanRegressor}
    a = run_backtest(p, horizon=4, folds=3, use_gbm=True, gbm_kwargs=kw)
    b = run_backtest(q, horizon=4, folds=3, use_gbm=True, gbm_kwargs=kw)
    assert "lgbm" in set(a["model"])
    key = ["stock_code", "origin_week", "horizon", "model"]
    m = a.merge(b, on=key, suffixes=("_a", "_b"))
    assert len(m) == len(a) == len(b)
    assert np.allclose(m["forecast_a"], m["forecast_b"])
    assert not np.allclose(m["actual_a"], m["actual_b"])


def test_champions_respect_bias_guard():
    seg = pd.DataFrame({
        "demand_pattern": ["lumpy"] * 3,
        "model": ["zero_like", "tsb", "ses"],
        "wape": [0.60, 0.80, 0.90],
        "bias": [-0.70, 0.05, 0.10],
    })
    champ = choose_champions(seg, "demand_pattern", max_abs_bias=0.2)
    assert champ.loc[0, "model"] == "tsb"


def test_forecast_next_returns_future_weeks():
    p = make_panel()
    out = forecast_next(p, {c: "mean_13" for c in p.codes}, horizon=4, use_gbm=False)
    assert len(out) == len(p.codes) * 4
    assert out["week_start"].min() == p.weeks[-1] + pd.Timedelta(days=7)


def test_build_panel_fills_zero_after_last_sale_and_drops_edges():
    weeks = pd.date_range("2020-01-06", periods=8, freq="7D")
    rows = [("A", w, 5) for w in weeks[:6]]                    # A sells until week index 5
    rows += [("B", w, 2) for w in weeks]                       # B sells every week
    pan = build_panel(pd.DataFrame(rows, columns=["stock_code", "week_start", "units"]), 1, 1)
    assert pan.T == 6
    a = pan.Y[pan.codes.index("A")]
    assert a[-1] == 0.0 and a[-2] == 5.0                       # zero after the last sale, not NaN
