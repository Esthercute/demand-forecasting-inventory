"""Build sample sales and stock files so the app can be tried without any data."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def make_sample(invoices: int = 12000, skus: int = 250, seed: int = 7):
    """Returns (sales dataframe, stock dataframe). Sales use the Online Retail II column names."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_synthetic.py"), "--invoices", str(invoices),
                        "--skus", str(skus), "--seed", str(seed), "--out", tmp], check=True, capture_output=True)
        frames = [pd.read_csv(p, dtype=str) for p in sorted(Path(tmp).glob("*.csv"))]
    sales = pd.concat(frames, ignore_index=True).drop_duplicates()
    sales = sales[sales["StockCode"].str.match(r"^\d{5}")]
    q = pd.to_numeric(sales["Quantity"])
    last = pd.to_datetime(sales["InvoiceDate"]).max() - pd.Timedelta(weeks=26)
    recent = sales[(q > 0) & (pd.to_datetime(sales["InvoiceDate"]) >= last)]
    weekly = recent.groupby("StockCode")["Quantity"].apply(lambda s: pd.to_numeric(s).sum() / 26)
    rng = np.random.default_rng(seed)
    stock = pd.DataFrame({"SKU": weekly.index, "OnHand": np.round(weekly.values * rng.uniform(0, 3.5, len(weekly))),
                          "OnOrder": np.round(weekly.values * rng.uniform(0, 1.5, len(weekly))),
                          "MOQ": rng.choice([0, 12, 24], len(weekly)), "PackSize": rng.choice([1, 6, 12], len(weekly))})
    return sales.reset_index(drop=True), stock
