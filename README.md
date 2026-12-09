# Demand Forecasting & Replenishment Planner

An end-to-end project that turns raw retail transactions into **weekly demand forecasts and order
recommendations**. It is built data-engineering first: **everything the source provides is landed
unchanged, and only then processed by code**, so every exclusion is visible and countable. The result is
packaged as a tool anyone can use: upload an Excel file of sales and stock, get a list of what to order.

## What is in the box

| Phase | What it does | Run |
|---|---|---|
| 1. Data foundation | Land every file / sheet / row (bronze), type and flag (silver), weekly demand and SKU classification (gold) with dbt tests | `make bronze transform` |
| 2-3. Forecasting | 8 models compared with a rolling-origin backtest; champion model per demand pattern | `make forecast` |
| 4. Inventory policy | Safety stock from forecast errors, order-up-to levels, historical replay of policies | `make inventory` |
| 5. Planner app | Upload sales + stock, get forecasts, safety stock and order quantities; Excel export | `make planner` |

## Architecture

```mermaid
flowchart LR
    A[Source files<br/>CSV / every XLSX sheet] --> B[Bronze<br/>all rows, all columns<br/>+ lineage and manifest]
    B --> C[Silver · dbt<br/>typed and FLAGGED<br/>no row removed]
    C --> D[Gold · dbt<br/>weekly demand<br/>ABC-XYZ, patterns<br/>row funnel]
    D --> E[Forecasting<br/>backtest + champions]
    E --> F[Inventory policy<br/>safety stock + replay]
    D --> G[Analytics dashboard]
    E --> G
    F --> G
    H[Uploaded sales + stock] --> I[Planner engine<br/>same models and policy]
    I --> J[Order list<br/>Excel / CSV]
```

The analytics pipeline (DuckDB + dbt) and the planner app share the same forecasting and inventory code, so
what is analysed on the warehouse is exactly what a user gets from an uploaded file.

## Principle: land everything, process later

| Layer | What happens | Where |
|---|---|---|
| Bronze | Every file and sheet to Parquet, all rows and columns kept as text with `_source_file`, `_source_sheet`, `_source_row`, `_ingested_at`; a manifest records row counts and ingestion stops if any row is lost | `scripts/ingest_bronze.py` |
| Silver | Typing and **flags** (cancellation, non-product, duplicate, valid sale); nothing is filtered | `dbt_project/models/silver/` |
| Gold | Weekly sales, dense weekly demand series, SKU profile, row funnel | `dbt_project/models/gold/` |
| Tests | Bronze to silver row reconciliation, funnel adds up, unique keys, no negative demand | `dbt_project/tests/` |

Cancellations, postage lines, duplicates and invalid rows are flagged rather than deleted. The **row funnel**
shows how many rows fell into each category. Rows overlapping between source files (for example two yearly
sheets sharing a period) are detected as duplicates across sources.

## SKU classification

- **ABC:** a SKU is A while the SKUs ranked above it make up less than 80% of revenue, B below 95%, otherwise C
- **XYZ:** coefficient of variation of weekly demand (X < 0.5, Y < 1.0, Z ≥ 1.0)
- **Demand pattern:** Syntetos–Boylan classes (smooth, intermittent, erratic, lumpy) from the average demand
  interval and the variability of non-zero demand; this decides which forecasting method suits each SKU

## Forecasting

From several origins, every model forecasts the next weeks of each SKU using only the data available at that
origin, and the forecasts are compared with what happened.

| Model | Idea |
|---|---|
| `naive`, `mean_4`, `mean_13`, `seasonal_naive` | Baselines every other model must beat |
| `ses` | Exponential smoothing, smoothing constant fitted per SKU |
| `croston_sba`, `tsb` | Methods built for intermittent demand (many zero weeks) |
| `lgbm` | One global LightGBM model for all SKUs: lags, rolling means, seasonality, horizon as features, scaled per SKU |

- **Metrics:** WAPE (volume-weighted error) and bias, by model, demand pattern, ABC class and horizon.
- **Champion per demand pattern:** lowest WAPE among models with |bias| within 20%. WAPE alone favours
  under-forecasting intermittent items, which would cause stock-outs.
- **No look-ahead:** models only receive history up to the origin; unit tests change future weeks and check
  that no forecast changes.

## Inventory policy

- **Policy:** weekly review, order-up-to level `S = expected demand over (lead time + 1 week) + safety stock`,
  `safety stock = z × forecast error × sqrt(weeks)`, `z` from the service level (default A 98%, B 95%, C 90%).
- **Error estimate without look-ahead:** each SKU's error coefficient comes only from errors known before the
  replay starts, shrunk towards the median of its demand-pattern group.
- **Replay:** the last 20 weeks are replayed week by week (lost-sales model) under a rule of thumb, forecast only,
  forecast + safety stock at 80–99%, and ABC-differentiated service. Reported: fill rate, weeks without stock-out,
  weeks of cover, average stock value, and the service level *achieved* against the one *targeted*.

## The planner app

```bash
make planner                         # web app at http://localhost:8501
make plan-sample                     # same engine from the command line, on generated sample data
.venv/bin/python scripts/plan.py --sales sales.xlsx --stock stock.csv --lead-time 3 --out output/plan.xlsx
```

**Sales file** (CSV or Excel, all sheets are read): one row per sale line with a date, a SKU code and a quantity;
description and unit price are optional. Column names are recognised automatically (English or Vietnamese) and can
be corrected in the app. Returns (non-positive quantities) are ignored and counted.

**Stock file** (optional): SKU, on hand, and optionally on order, minimum order quantity, pack size, unit cost.

**Output:** for every planned SKU the status (urgent / order / OK), forecast, safety stock, order-up-to level and the
order quantity (raised to the MOQ and rounded up to the pack size); plus model accuracy, assumptions, excluded SKUs
with the reason, and a data-quality summary. Everything can be downloaded as Excel.

## Quick start (Ubuntu / Linux / macOS)

```bash
make setup      # create .venv and install dependencies
make demo       # synthetic data -> bronze -> silver/gold + tests -> forecasts -> inventory
make dashboard  # analytics dashboard, http://localhost:8501
make planner    # the planning app
make test
```

### Using the real Online Retail II dataset

Download *Online Retail II* (UCI Machine Learning Repository), place the workbook in `data/raw/` (both sheets are
ingested), then `make clean && make all`. Reading a large `.xlsx` takes a few minutes. The same file can also be
uploaded directly to the planner app.

## Limitations

- Independent normal errors are assumed when scaling safety stock over several weeks; the replay measures how far
  the achieved service is from the target instead of trusting the formula.
- One lead time for all SKUs; no ordering costs, supplier capacity, promotions or price effects.
- Unit price (or unit cost if given) stands in for stock value.
- New products without about half a year of history are not forecast.

## Key findings

> TODO after running on the real data: share of rows excluded and why, ABC-XYZ distribution, share of intermittent
> SKUs, which model wins per demand pattern and by how much versus the naive baselines, achieved versus targeted
> service level, and what stock value a given service level costs.

## Project layout

```
scripts/      ingest_bronze.py, generate_synthetic.py, run_forecasting.py, run_inventory.py, plan.py
dbt_project/  silver and gold models, data tests
forecasting/  models, backtest, LightGBM, metrics
inventory/    policy, calibration, simulation
planner/      loading, classification, planning engine, Excel export
dashboard/    analytics dashboard (Streamlit)    planner_app/  planning app (Streamlit)
tests/        unit tests                         docs/PILOT.md  how to test the tool with real businesses
```
