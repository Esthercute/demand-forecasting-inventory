import csv
import json
import subprocess
import sys
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def csv_rows(path: Path) -> int:
    with open(path, newline="", encoding="utf-8") as f:
        return sum(1 for _ in csv.reader(f)) - 1


def test_bronze_keeps_every_row_file_and_sheet(tmp_path):
    raw, bronze = tmp_path / "raw", tmp_path / "bronze"
    run("scripts/generate_synthetic.py", "--invoices", "300", "--skus", "40", "--out", raw)

    # a two-sheet workbook, like the real Online Retail II file
    sheet1 = pd.DataFrame([["1", "10001", "A", "2", "2009-12-01 08:00:00", "1.5", "13085.0", "UK"]] * 3, columns=COLS)
    sheet2 = pd.DataFrame([["2", "10002", "B", "1", "2010-12-01 09:00:00", "2.5", None, "UK"]] * 2, columns=COLS)
    with pd.ExcelWriter(raw / "book.xlsx") as xw:
        sheet1.to_excel(xw, sheet_name="Year 2009-2010", index=False)
        sheet2.to_excel(xw, sheet_name="Year 2010-2011", index=False)

    run("scripts/ingest_bronze.py", "--raw", raw, "--out", bronze)

    manifest = json.loads((bronze / "_manifest.json").read_text())
    by_key = {(m["source_file"], m["sheet"]): m["rows_bronze"] for m in manifest["sources"]}
    csvs = sorted(raw.glob("*.csv"))
    for p in csvs:
        assert by_key[(p.name, "csv")] == csv_rows(p)
    assert by_key[("book.xlsx", "Year 2009-2010")] == 3
    assert by_key[("book.xlsx", "Year 2010-2011")] == 2

    expected = sum(csv_rows(p) for p in csvs) + 5
    con = duckdb.connect()
    n = con.execute(f"select count(*) from read_parquet('{bronze}/retail__*.parquet', union_by_name = true)").fetchone()[0]
    assert n == expected == manifest["total_rows"]

    cols = {r[0] for r in con.execute(
        f"describe select * from read_parquet('{bronze}/retail__book__Year-2009-2010.parquet')").fetchall()}
    assert set(COLS) | {"_source_file", "_source_sheet", "_source_row", "_ingested_at"} <= cols
