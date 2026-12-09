#!/usr/bin/env python3
"""Phase 4: safety stock, order-up-to levels and a historical replay of inventory policies.

Needs the results of `make forecast` (champion model per demand pattern). Writes to the `ml` schema:
ml.inv_summary, ml.inv_summary_abc, ml.inv_sku, ml.reorder_params, ml.inv_run_info.
"""
import argparse
import sys
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forecasting.panel import build_panel  # noqa: E402
from inventory.pipeline import run_inventory  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=str(ROOT / "data" / "warehouse.duckdb"))
    ap.add_argument("--lead-time", type=int, default=2, help="supplier lead time in weeks (1-3)")
    ap.add_argument("--sim-weeks", type=int, default=20, help="weeks replayed in the simulation")
    ap.add_argument("--cal-weeks", type=int, default=16, help="weeks of forecast errors used to size safety stock")
    ap.add_argument("--no-gbm", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.lead_time <= 3:
        print("--lead-time must be 1, 2 or 3 weeks")
        return 1
    if not Path(args.db).exists():
        print("Warehouse not found. Run `make demo` or `make all` first.")
        return 1

    con = duckdb.connect(args.db)
    try:
        info = con.execute(
            "select p.stock_code, p.description, p.abc_class, p.demand_pattern, c.model, "
            "r.total_revenue / nullif(r.total_units, 0) as unit_price "
            "from dim_sku_profile p join dim_sku_range r using (stock_code) "
            "left join ml.champions c on c.demand_pattern = p.demand_pattern where p.in_scope").df()
    except duckdb.Error:
        print("No forecasting results found. Run `make forecast` first.")
        return 1
    if info.empty:
        print("No SKUs in scope.")
        return 1
    demand = con.execute(
        "select d.stock_code, d.week_start, d.units from fct_demand_weekly d "
        "join dim_sku_profile p using (stock_code) where p.in_scope").df()
    panel = build_panel(demand)
    print(f"panel: {len(panel.codes)} SKUs x {panel.T} weeks; lead time {args.lead_time} weeks, "
          f"simulating the last {args.sim_weeks} weeks")

    t0 = time.time()
    try:
        out = run_inventory(panel, info, args.lead_time, args.sim_weeks, args.cal_weeks,
                            use_gbm=not args.no_gbm, gbm_kwargs={"n_estimators": 150})
    except ValueError as e:
        print(e)
        return 1
    print(f"done in {time.time() - t0:.0f}s")

    for name, df in out.items():
        con.register("tmp_df", df)
        con.execute(f"create or replace table ml.{name} as select * from tmp_df")
        con.unregister("tmp_df")
    con.close()

    s = out["inv_summary"].sort_values("avg_inventory_value")
    show = s[["label", "fill_rate", "stockout_free_weeks", "weeks_of_cover", "avg_inventory_value"]].copy()
    show["fill_rate"] = show["fill_rate"].map("{:.1%}".format)
    show["stockout_free_weeks"] = show["stockout_free_weeks"].map("{:.1%}".format)
    show["weeks_of_cover"] = show["weeks_of_cover"].map("{:.1f}".format)
    show["avg_inventory_value"] = show["avg_inventory_value"].map("{:,.0f}".format)
    print("\nPolicy comparison on the replayed weeks:")
    print(show.to_string(index=False))
    print(f"\nwrote {len(out['reorder_params'])} SKUs to ml.reorder_params")
    return 0


if __name__ == "__main__":
    sys.exit(main())
