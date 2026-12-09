.PHONY: setup synthetic bronze transform forecast inventory dashboard planner plan-sample test demo all clean

VENV := .venv
PY := $(VENV)/bin/python
DBT := $(VENV)/bin/dbt
DBT_ARGS := --project-dir dbt_project --profiles-dir dbt_project

setup:
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements.txt

synthetic:
	$(PY) scripts/generate_synthetic.py

# land EVERY file / sheet / row from data/raw into data/bronze (Parquet)
bronze:
	$(PY) scripts/ingest_bronze.py

# silver + gold + tests
transform:
	$(DBT) build $(DBT_ARGS)

# phases 2-3: backtest all models and forecast the next weeks (writes the `ml` schema)
forecast:
	$(PY) scripts/run_forecasting.py

# phase 4: safety stock, order-up-to levels and a replay of inventory policies
inventory:
	$(PY) scripts/run_inventory.py

# phase 5: the planning app (upload an Excel / CSV of sales, get order quantities)
planner:
	$(VENV)/bin/streamlit run planner_app/app.py

# the same engine from the command line, on generated sample data
plan-sample:
	$(PY) scripts/plan.py --sample --out output/plan_sample.xlsx

dashboard:
	$(VENV)/bin/streamlit run dashboard/app.py

test:
	$(VENV)/bin/pytest -q

# end-to-end with synthetic data
demo: synthetic bronze transform forecast inventory

# end-to-end with the real Online Retail II file already placed in data/raw/
all: bronze transform forecast inventory

clean:
	rm -rf data/bronze/* data/warehouse.duckdb data/warehouse.duckdb.wal dbt_project/target dbt_project/logs
