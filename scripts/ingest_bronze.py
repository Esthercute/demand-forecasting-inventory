#!/usr/bin/env python3
"""Bronze layer: land EVERYTHING from the source, untouched.

Every file in data/raw (CSV, and every sheet of every XLSX) is written to
Parquet with ALL rows and ALL columns, kept as text. Nothing is filtered,
cleaned, typed or de-duplicated here -- that is the job of the silver layer.

Audit columns added: _source_file, _source_sheet, _source_row, _ingested_at.
A manifest (data/bronze/_manifest.json) records how many rows each source
contributed, so the load can be reconciled end to end.
"""
import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb

PREFIX = "retail__"
SUPPORTED = {".csv", ".xlsx"}


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", str(text)).strip("-")


def q(text) -> str:
    return str(text).replace("'", "''")


def meta_sql(file_name: str, sheet: str) -> str:
    return (
        f"'{q(file_name)}' AS _source_file, '{q(sheet)}' AS _source_sheet, "
        "row_number() OVER () + 1 AS _source_row, "      # +1 -> spreadsheet row (header is row 1)
        "CAST(now() AS TIMESTAMP) AS _ingested_at"
    )


def write_parquet(con, select_sql: str, dst: Path) -> int:
    con.execute(f"COPY ({select_sql}) TO '{q(dst)}' (FORMAT PARQUET)").fetchall()
    return con.execute(f"SELECT count(*) FROM read_parquet('{q(dst)}')").fetchall()[0][0]


def ingest_csv(con, path: Path, out: Path, encoding: str) -> list[dict]:
    enc = "" if encoding.lower() == "utf-8" else f", encoding = '{q(encoding)}'"
    reader = f"read_csv('{q(path)}', header = true, all_varchar = true{enc})"
    expected = con.execute(f"SELECT count(*) FROM {reader}").fetchall()[0][0]
    dst = out / f"{PREFIX}{slug(path.stem)}__csv.parquet"
    rows = write_parquet(con, f"SELECT *, {meta_sql(path.name, 'csv')} FROM {reader}", dst)
    cols = len(con.execute(f"DESCRIBE SELECT * FROM {reader}").fetchall())
    return [{"source_file": path.name, "sheet": "csv", "rows_source": expected, "rows_bronze": rows,
             "columns": cols, "bronze_file": dst.name}]


def ingest_xlsx(con, path: Path, out: Path) -> list[dict]:
    import pandas as pd

    print(f"  reading {path.name} (large workbooks can take a few minutes)...")
    sheets = pd.read_excel(path, sheet_name=None, dtype=str, engine="openpyxl")  # ALL sheets
    results = []
    for sheet, df in sheets.items():
        df.columns = [str(c) for c in df.columns]
        con.register("sheet_df", df)
        dst = out / f"{PREFIX}{slug(path.stem)}__{slug(sheet)}.parquet"
        rows = write_parquet(con, f"SELECT d.*, {meta_sql(path.name, sheet)} FROM sheet_df d", dst)
        con.unregister("sheet_df")
        results.append({"source_file": path.name, "sheet": sheet, "rows_source": len(df),
                        "rows_bronze": rows, "columns": len(df.columns), "bronze_file": dst.name})
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="data/raw", help="folder with the source files")
    ap.add_argument("--out", default="data/bronze", help="folder for the Parquet output")
    ap.add_argument("--encoding", default="utf-8", help="CSV encoding (try latin-1 if utf-8 fails)")
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    files = sorted(p for p in raw.glob("*") if p.suffix.lower() in SUPPORTED)
    if not files:
        print(f"No .csv or .xlsx files found in {raw}/")
        print("Run `make synthetic` for sample data, or put the Online Retail II file there.")
        return 1

    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob(f"{PREFIX}*.parquet"):      # start from a clean bronze
        old.unlink()

    con = duckdb.connect()
    manifest = []
    for path in files:
        print(f"ingesting {path.name}")
        if path.suffix.lower() == ".csv":
            manifest += ingest_csv(con, path, out, args.encoding)
        else:
            manifest += ingest_xlsx(con, path, out)

    for m in manifest:
        status = "OK" if m["rows_source"] == m["rows_bronze"] else "MISMATCH"
        print(f"  {m['bronze_file']}: {m['rows_bronze']:,} rows, {m['columns']} columns [{status}]")
        if status != "OK":
            print("ERROR: rows were lost during ingestion")
            return 2

    total = sum(m["rows_bronze"] for m in manifest)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (out / "_manifest.json").write_text(json.dumps({"ingested_at": stamp, "total_rows": total, "sources": manifest}, indent=2))
    print(f"bronze complete: {len(manifest)} source tables, {total:,} rows (nothing filtered)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
