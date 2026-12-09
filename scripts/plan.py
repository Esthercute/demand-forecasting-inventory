#!/usr/bin/env python3
"""Command-line planner: sales file (+ optional stock file) -> Excel plan with order quantities.

  python scripts/plan.py --sales sales.xlsx --stock stock.csv --lead-time 3 --out output/plan.xlsx
  python scripts/plan.py --sample                       # try it on generated sample data
"""
import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from planner.engine import PlanParams  # noqa: E402
from planner.export import to_excel  # noqa: E402
from planner.load import read_table  # noqa: E402
from planner.run import run_plan  # noqa: E402
from planner.sample import make_sample  # noqa: E402


def run(sales_df, stock_df, args):
    params = PlanParams(lead_time=args.lead_time, service={"A": args.service_a, "B": args.service_b, "C": args.service_c},
                        max_skus=args.max_skus, use_gbm=args.lgbm)
    return run_plan(sales_df, stock_df, params, sku_regex=args.sku_regex, drop_partial=not args.keep_partial_weeks)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sales", help="sales transactions (.csv or .xlsx): date, SKU, quantity [, description, price]")
    ap.add_argument("--stock", help="current stock (.csv or .xlsx): SKU, on hand [, on order, MOQ, pack size, unit cost]")
    ap.add_argument("--sample", action="store_true", help="use generated sample data")
    ap.add_argument("--lead-time", type=int, default=2, help="supplier lead time in weeks")
    ap.add_argument("--service-a", type=float, default=0.98)
    ap.add_argument("--service-b", type=float, default=0.95)
    ap.add_argument("--service-c", type=float, default=0.90)
    ap.add_argument("--max-skus", type=int, default=500)
    ap.add_argument("--sku-regex", default=None, help="keep only SKU codes matching this regex, e.g. '^[0-9]{5}'")
    ap.add_argument("--keep-partial-weeks", action="store_true")
    ap.add_argument("--lgbm", action="store_true", help="also compare a LightGBM model (slower)")
    ap.add_argument("--out", default="output/plan.xlsx")
    args = ap.parse_args()

    if args.sample:
        sales_df, stock_df = make_sample()
    elif args.sales:
        sales_df = read_table(Path(args.sales).read_bytes(), args.sales)
        stock_df = read_table(Path(args.stock).read_bytes(), args.stock) if args.stock else None
    else:
        ap.error("give --sales FILE or --sample")
    try:
        res = run(sales_df, stock_df, args)
    except ValueError as e:
        print(f"ERROR: {e}")
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(to_excel(res))
    o = res.orders
    print(f"planned {len(o)} SKUs ({res.notes['skus_excluded']} excluded); weeks used: {res.notes['weeks']}")
    print(o["status"].value_counts().to_string())
    if o["order_qty"].notna().any():
        print(f"SKUs to order: {int((o['order_qty'] > 0).sum())}; total order value: {o['order_value'].sum():,.0f}")
    print(f"plan written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
