import io

import numpy as np
import pandas as pd
import pytest

from forecasting.panel import Panel
from planner.classify import classify
from planner.columns import SALES_ROLES, STOCK_ROLES, detect
from planner.engine import PlanParams, apply_pack_rules, plan
from planner.export import to_excel
from planner.load import build_weekly_panel, prepare_sales, read_table


def test_detect_columns_english_and_vietnamese():
    m = detect(["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID"], SALES_ROLES)
    assert (m["date"], m["sku"], m["qty"], m["desc"], m["price"]) == ("InvoiceDate", "StockCode", "Quantity", "Description", "Price")
    v = detect(["Ngày", "Mã hàng", "Số lượng", "Tên hàng", "Đơn giá"], SALES_ROLES)
    assert (v["date"], v["sku"], v["qty"], v["desc"], v["price"]) == ("Ngày", "Mã hàng", "Số lượng", "Tên hàng", "Đơn giá")
    s = detect(["SKU", "OnHand", "OnOrder", "MOQ", "PackSize", "UnitCost"], STOCK_ROLES)
    assert s["sku"] == "SKU" and s["on_hand"] == "OnHand" and s["moq"] == "MOQ" and s["cost"] == "UnitCost"


def test_prepare_sales_counts_every_dropped_row():
    df = pd.DataFrame({"d": ["2021-01-04", "2021-01-05", "bad", "2021-01-06", "2021-01-07"],
                       "s": ["A1", "A1", "A1", "A2", ""], "q": ["5", "-2", "3", "x", "4"]})
    clean, notes = prepare_sales(df, {"date": "d", "sku": "s", "qty": "q"})
    assert notes["rows_read"] == 5 and notes["dropped_missing_values"] == 3     # bad date, bad qty, empty sku
    assert notes["dropped_non_positive_quantity"] == 1 and notes["rows_used"] == 1


def test_read_table_csv_and_xlsx():
    csv_bytes = "a;b;c\n1;2;3\n".encode()
    assert read_table(csv_bytes, "x.csv").shape == (1, 3)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as xw:
        pd.DataFrame({"a": [1], "b": [2], "c": [3]}).to_excel(xw, sheet_name="one", index=False)
        pd.DataFrame({"a": [4], "b": [5], "c": [6]}).to_excel(xw, sheet_name="two", index=False)
    assert len(read_table(buf.getvalue(), "book.xlsx")) == 2                  # both sheets are read


def test_weekly_panel_drops_partial_edges():
    days = pd.date_range("2021-01-06", "2021-03-05")                         # Wed ... Fri: partial first and last week
    clean = pd.DataFrame({"date": days, "stock_code": "A", "units": 1.0})
    p = build_weekly_panel(clean, drop_partial=True)
    assert p.weeks[0] == pd.Timestamp("2021-01-11") and p.weeks[-1] == pd.Timestamp("2021-02-22")
    assert build_weekly_panel(clean, drop_partial=False).T == p.T + 2


def test_classify_patterns():
    rng = np.random.default_rng(0)
    T = 80
    smooth = rng.poisson(50, T).astype(float)
    inter = np.zeros(T)
    inter[::5] = 10
    p = Panel(codes=["smooth", "inter"], weeks=pd.date_range("2021-01-04", periods=T, freq="7D"), Y=np.vstack([smooth, inter]))
    c = classify(p, pd.Series({"smooth": 100.0, "inter": 5.0}))
    assert c.loc["smooth", "demand_pattern"] == "smooth" and c.loc["inter", "demand_pattern"] == "intermittent"
    assert c.loc["smooth", "abc_class"] == "A" and c.loc["smooth", "xyz_class"] == "X"


def test_pack_rules():
    q = pd.Series([0.0, 5.0, 30.0, 7.0])
    out = apply_pack_rules(q, pd.Series([20, 20, 20, 0]), pd.Series([6, 6, 12, 6]))
    assert list(out) == [0, 24, 36, 12]          # 0 stays 0; MOQ then multiples of the pack


def make_sales_panel(seed=0, n=30, T=100):
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2020-01-06", periods=T, freq="7D")
    season = 1 + 0.4 * np.sin(2 * np.pi * np.arange(T) / 52)
    base = rng.uniform(5, 60, size=(n, 1))
    Y = rng.poisson(base * season).astype(float)
    return Panel(codes=[f"P{i:03d}" for i in range(n)], weeks=weeks, Y=Y)


def test_plan_end_to_end_and_order_math():
    p = make_sales_panel()
    rev = pd.Series(np.nansum(p.Y, axis=1), index=p.codes)
    stock = pd.DataFrame({"on_hand": 0.0, "on_order": 0.0}, index=p.codes)
    stock.loc[p.codes[0], "on_hand"] = 1e6                    # plenty of stock -> no order
    res = plan(p, PlanParams(lead_time=2, folds=3), revenue=rev, stock=stock)
    o = res.orders.set_index("stock_code")
    assert len(o) == 30 and (o["order_up_to"] >= o["forecast_protection"]).all()
    assert o.loc[p.codes[0], "order_qty"] == 0 and o.loc[p.codes[0], "status"] == "OK"
    z = o[o["on_hand"] == 0]
    assert np.allclose(z["order_qty"], z["order_up_to"])      # nothing in stock -> order the full level
    assert (z["status"] == "URGENT: stock will not last the lead time").all()
    assert res.orders.iloc[0]["status"].startswith("URGENT")  # most urgent first
    assert res.forecast["horizon"].max() == 4 and (res.forecast["forecast"] >= 0).all()
    assert res.model_accuracy["wape"].notna().all()


def test_longer_lead_time_means_higher_levels():
    p = make_sales_panel(1)
    a = plan(p, PlanParams(lead_time=1, folds=3)).orders.set_index("stock_code")
    b = plan(p, PlanParams(lead_time=4, folds=3)).orders.set_index("stock_code")
    assert (b["order_up_to"] > a["order_up_to"]).mean() > 0.9


def test_higher_service_means_more_safety_stock():
    p = make_sales_panel(2)
    lo = plan(p, PlanParams(folds=3, service={"A": .8, "B": .8, "C": .8})).orders.set_index("stock_code")
    hi = plan(p, PlanParams(folds=3, service={"A": .99, "B": .99, "C": .99})).orders.set_index("stock_code")
    assert (hi["safety_stock"] > lo["safety_stock"]).all()


def test_no_stock_file_gives_levels_only():
    res = plan(make_sales_panel(3), PlanParams(folds=3))
    assert (res.orders["status"] == "No stock data").all() and res.orders["order_qty"].isna().all()


def test_too_little_history_is_a_clear_error():
    p = make_sales_panel(T=20)
    with pytest.raises(ValueError, match="Not enough history"):
        plan(p, PlanParams())


def test_excel_export_has_all_sheets():
    from openpyxl import load_workbook
    res = plan(make_sales_panel(4), PlanParams(folds=3))
    wb = load_workbook(io.BytesIO(to_excel(res)))
    assert {"Orders", "Assumptions", "Forecast", "Model accuracy", "Excluded SKUs", "Data notes"} <= set(wb.sheetnames)


def test_run_plan_on_sample_with_vietnamese_columns():
    from planner.run import run_plan
    from planner.sample import make_sample

    sales, stock = make_sample(invoices=6000, skus=120)
    sales = sales.rename(columns={"InvoiceDate": "Ngày", "StockCode": "Mã hàng", "Quantity": "Số lượng",
                                  "Description": "Tên hàng", "Price": "Đơn giá"})
    stock = stock.rename(columns={"SKU": "Mã hàng", "OnHand": "Tồn kho", "OnOrder": "Đang về"})
    res = run_plan(sales, stock, PlanParams(lead_time=2, folds=3))
    o = res.orders
    assert len(o) > 20 and o["order_qty"].notna().any()
    assert (o["order_qty"].dropna() >= 0).all() and o["description"].str.len().gt(0).any()
    assert res.notes["dropped_non_positive_quantity"] >= 0
