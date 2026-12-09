#!/usr/bin/env python3
"""Generate synthetic retail data that mimics the *Online Retail II* dataset.

Two CSV files (one per "year", like the two sheets of the real workbook) with
the same 8 columns. Deliberately dirty so the pipeline has work to do:
  * cancellations (invoice starts with "C", negative quantity)
  * non-product lines (POST, D, M, BANK CHARGES, DOT)
  * ~20% missing customer id, customer id stored as "13085.0"
  * exact duplicate lines, and an overlapping period present in BOTH files
  * seasonal SKUs (Q4 peak), intermittent SKUs, SKUs launched / retired mid-way
"""
import argparse
import csv
import random
from datetime import date, datetime, timedelta
from pathlib import Path

HEADER = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
COUNTRIES = ["United Kingdom"] * 90 + ["Germany", "France", "EIRE", "Netherlands", "Spain",
                                        "Belgium", "Switzerland", "Portugal", "Australia"]
NON_PRODUCT = [("POST", "POSTAGE"), ("D", "Discount"), ("M", "Manual"),
               ("BANK CHARGES", "Bank Charges"), ("DOT", "DOTCOM POSTAGE")]
WORDS = ["VINTAGE", "RED", "BLUE", "HEART", "CANDLE", "HOLDER", "METAL", "SIGN", "GARDEN", "LANTERN",
         "CERAMIC", "MUG", "SET", "BOX", "WOODEN", "CHRISTMAS", "STAR", "BAG", "RETRO", "TEA",
         "PINK", "GLASS", "FLOWER", "CAKE", "TIN", "DOORMAT", "CUSHION", "LIGHTS", "BUNTING", "FRAME"]
FMT = "%Y-%m-%d %H:%M:%S"
START, END = date(2009, 12, 1), date(2011, 12, 9)
SPLIT = date(2010, 12, 9)      # file 1 ends here ...
OVERLAP_FROM = date(2010, 12, 1)  # ... file 2 starts here (overlap in both)


def day_weight(d: date, idx: int, n: int) -> float:
    if d.weekday() == 5:                       # closed on Saturdays
        return 0.0
    if (d.month == 12 and d.day >= 24) or (d.month == 1 and d.day <= 3):
        return 0.0                             # holiday closure
    w = 1.0 + 0.3 * idx / n                    # slow growth
    if d.month in (9, 10, 11):
        w *= 1.7 + (0.6 if d.month == 11 else 0.0)
    if d.month in (1, 2):
        w *= 0.7
    return w


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--invoices", type=int, default=20000)
    ap.add_argument("--skus", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    days = [START + timedelta(d) for d in range((END - START).days + 1)]
    dw = [day_weight(d, i, len(days)) for i, d in enumerate(days)]
    cum_days, acc = [], 0.0
    for w in dw:
        acc += w
        cum_days.append(acc)

    # ---- SKU catalogue -------------------------------------------------------
    codes = set()
    skus = []
    for rank in range(1, args.skus + 1):
        while True:
            code = str(rng.randint(10000, 99999)) + (rng.choice("AB") if rng.random() < 0.2 else "")
            if code not in codes:
                codes.add(code)
                break
        pop = 1.0 / (rank ** 0.9)
        kind = rng.random()
        intermittent = kind < 0.25
        seasonal = 0.25 <= kind < 0.40
        if intermittent:
            pop *= 0.08
        first, last = START, END
        if rng.random() < 0.30:                # launched later / retired earlier
            first = START + timedelta(rng.randint(0, int(len(days) * 0.6)))
            last = min(END, first + timedelta(rng.randint(150, 500)))
        skus.append({
            "code": code, "desc": " ".join(rng.sample(WORDS, 3)),
            "price": rng.choice([0.42, 0.65, 0.85, 1.25, 1.65, 2.10, 2.95, 4.25, 4.95, 7.95, 9.95, 12.50]),
            "pop": pop, "seasonal": seasonal, "first": first, "last": last,
        })
    rng.shuffle(skus)
    cum_sku, acc = [], 0.0
    for s in skus:
        acc += s["pop"]
        cum_sku.append(acc)

    def pick_sku(d: date):
        for _ in range(25):
            s = rng.choices(skus, cum_weights=cum_sku)[0]
            if not (s["first"] <= d <= s["last"]):
                continue
            if s["seasonal"] and d.month not in (10, 11, 12) and rng.random() > 0.12:
                continue
            return s
        return None

    # ---- invoices ------------------------------------------------------------
    invoice_days = rng.choices(days, cum_weights=cum_days, k=args.invoices)
    customers = list(range(13000, 17000))
    invoices = []   # dict(dt, cust, country, lines=[(code, desc, qty, price)])
    for d in invoice_days:
        dt = datetime(d.year, d.month, d.day, 7, 0) + timedelta(minutes=rng.randint(0, 13 * 60))
        n_lines = min(1 + int(rng.expovariate(1 / 6)), 40)
        lines = []
        for _ in range(n_lines):
            s = pick_sku(d)
            if s is None:
                continue
            qty = rng.choices([1, 2, 3, 4, 6, 8, 12, 24, 48], [10, 12, 8, 8, 15, 8, 20, 10, 3])[0]
            lines.append((s["code"], s["desc"], qty, round(s["price"] * rng.uniform(0.97, 1.03), 2)))
        if rng.random() < 0.12:
            code, desc = rng.choice(NON_PRODUCT)
            lines.append((code, desc, -1 if code == "D" else 1, round(rng.uniform(0.5, 50), 2)))
        if not lines:
            continue
        invoices.append({"dt": dt, "cust": rng.choice(customers) if rng.random() < 0.78 else None,
                         "country": rng.choice(COUNTRIES), "lines": lines, "cancel": False})

    # cancellations: negative copies of a subset of earlier invoices
    for inv in rng.sample(invoices, k=max(1, len(invoices) // 50)):
        dt = inv["dt"] + timedelta(days=rng.randint(1, 30))
        if dt.date() > END:
            continue
        keep = [l for l in inv["lines"] if rng.random() < 0.7] or inv["lines"][:1]
        invoices.append({"dt": dt, "cust": inv["cust"], "country": inv["country"], "cancel": True,
                         "lines": [(c, d_, -abs(q), p) for c, d_, q, p in keep]})

    invoices.sort(key=lambda i: i["dt"])
    rows = []
    for n, inv in enumerate(invoices):
        number = f"{489434 + n}"
        invoice_id = ("C" + number) if inv["cancel"] else number
        cust = "" if inv["cust"] is None else f"{inv['cust']}.0"
        for code, desc, qty, price in inv["lines"]:
            rows.append((inv["dt"], [invoice_id, code, desc, qty, inv["dt"].strftime(FMT), f"{price:.2f}", cust, inv["country"]]))
            if rng.random() < 0.004:          # exact duplicate line
                rows.append((inv["dt"], rows[-1][1][:]))

    file1 = [r for dt, r in rows if dt.date() <= SPLIT]
    file2 = [r for dt, r in rows if dt.date() >= OVERLAP_FROM]

    for name, data in (("online_retail_II_2009-2010.csv", file1), ("online_retail_II_2010-2011.csv", file2)):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(HEADER)
            w.writerows(data)
        print(f"wrote {out / name} ({len(data)} rows)")


if __name__ == "__main__":
    main()
