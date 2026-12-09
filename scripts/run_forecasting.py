#!/usr/bin/env python3
"""Phases 2-3: baselines + statistical models + global LightGBM, rolling-origin backtest,
champion model per demand pattern, and the next-weeks forecast.

Reads the gold tables built by dbt and writes its results to the `ml` schema of the
same DuckDB warehouse (ml.backtest, ml.metrics_*, ml.champions, ml.forecast_next, ml.run_info).
"""
import argparse
import sys
import time
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forecasting.backtest import forecast_next, run_backtest  # noqa: E402
from forecasting.metrics import choose_champions, summarize  # noqa: E402
from forecasting.panel import build_panel  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=str(ROOT / "data" / "warehouse.duckdb"))
    ap.add_argument("--horizon", type=int, default=4, help="weeks ahead")
    ap.add_argument("--folds", type=int, default=6, help="number of backtest origins")
    ap.add_argument("--no-gbm", action="store_true", help="skip the LightGBM model (faster)")
    ap.add_argument("--max-abs-bias", type=float, default=0.2)
    args = ap.parse_args()

    if not Path(args.db).exists():
        print("Warehouse not found. Run `make demo` or `make all` first.")
        return 1
    con = duckdb.connect(args.db)
    profile = con.execute(
        "select stock_code, description, abc_class, xyz_class, demand_pattern "
        "from dim_sku_profile where in_scope"
    ).df()
    if profile.empty:
        print("No SKUs are in forecasting scope (need recently active SKUs with >= 40 sales weeks).")
        return 1
    demand = con.execute(
        "select d.stock_code, d.week_start, d.units from fct_demand_weekly d "
        "join dim_sku_profile p using (stock_code) where p.in_scope"
    ).df()

    panel = build_panel(demand)
    print(f"panel: {len(panel.codes)} SKUs x {panel.T} weeks ({panel.weeks[0].date()} .. {panel.weeks[-1].date()})")

    t0 = time.time()
    bt = run_backtest(panel, horizon=args.horizon, folds=args.folds, use_gbm=not args.no_gbm)
    print(f"backtest: {len(bt):,} forecast rows in {time.time() - t0:.0f}s")
    if bt.empty:
        print("Backtest produced no rows; not enough history.")
        return 1

    bt = bt.merge(profile[["stock_code", "demand_pattern", "abc_class"]], on="stock_code", how="left")
    overall = summarize(bt, "model").sort_values("wape")
    by_pattern = summarize(bt, ["demand_pattern", "model"])
    by_abc = summarize(bt, ["abc_class", "model"])
    by_horizon = summarize(bt, ["horizon", "model"])
    champions = choose_champions(by_pattern, "demand_pattern", args.max_abs_bias)
    by_pattern_name = dict(zip(champions["demand_pattern"], champions["model"]))
    champion_by_code = {r.stock_code: by_pattern_name.get(r.demand_pattern) for r in profile.itertuples()}
    champion_by_code = {k: v for k, v in champion_by_code.items() if v}

    nxt = forecast_next(panel, champion_by_code, horizon=args.horizon, use_gbm=not args.no_gbm)
    run_info = pd.DataFrame([{
        "ran_at": pd.Timestamp.now(), "horizon": args.horizon, "folds": args.folds,
        "n_skus": len(panel.codes), "first_week": panel.weeks[0], "last_week": panel.weeks[-1],
        "max_abs_bias": args.max_abs_bias,
    }])

    con.execute("create schema if not exists ml")
    for name, df in {"backtest": bt, "metrics_overall": overall, "metrics_pattern": by_pattern,
                     "metrics_abc": by_abc, "metrics_horizon": by_horizon, "champions": champions,
                     "forecast_next": nxt, "run_info": run_info}.items():
        con.register("tmp_df", df)
        con.execute(f"create or replace table ml.{name} as select * from tmp_df")
        con.unregister("tmp_df")
    con.close()

    show = overall.copy()
    show["wape"] = show["wape"].map("{:.1%}".format)
    show["bias"] = show["bias"].map("{:+.1%}".format)
    print("\nOverall accuracy (lower WAPE is better, bias near 0 is better):")
    print(show[["model", "n", "wape", "bias"]].to_string(index=False))
    print("\nChampion per demand pattern:")
    print(champions.to_string(index=False))
    print(f"\nwrote {len(nxt):,} forecast rows to ml.forecast_next")
    return 0


if __name__ == "__main__":
    sys.exit(main())
