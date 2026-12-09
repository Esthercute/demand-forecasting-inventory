"""Guess which column of an uploaded file plays which role (names in English or Vietnamese)."""
from __future__ import annotations

import re
import unicodedata


def norm(text) -> str:
    s = unicodedata.normalize("NFKD", str(text).lower().replace("đ", "d"))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]", "", s)


SALES_ROLES = {
    "date": ["InvoiceDate", "Date", "OrderDate", "SaleDate", "TransactionDate", "Ngay", "NgayBan", "Datetime", "Timestamp"],
    "sku": ["StockCode", "SKU", "ProductID", "ItemCode", "ItemID", "MaHang", "MaSP", "Product", "Code"],
    "qty": ["Quantity", "Qty", "Units", "SoLuong", "UnitsSold"],
    "desc": ["Description", "ProductName", "ItemName", "Name", "TenHang", "TenSP"],
    "price": ["Price", "UnitPrice", "DonGia", "Gia", "SellingPrice"],
}
STOCK_ROLES = {
    "sku": ["StockCode", "SKU", "ProductID", "ItemCode", "ItemID", "MaHang", "MaSP", "Product", "Code"],
    "on_hand": ["OnHand", "StockOnHand", "Stock", "QtyOnHand", "Inventory", "TonKho", "Ton"],
    "on_order": ["OnOrder", "Incoming", "PipelineQty", "OpenPO", "DangVe", "OnOrderQty"],
    "moq": ["MOQ", "MinOrder", "MinOrderQty", "MinimumOrderQuantity"],
    "pack": ["PackSize", "Pack", "CasePack", "QuyCach", "OrderMultiple"],
    "cost": ["UnitCost", "Cost", "GiaVon", "PurchasePrice", "Price"],
}


def detect(columns, roles: dict) -> dict:
    """role -> column name (or None). A column is used for one role only."""
    by_norm = {}
    for c in columns:
        by_norm.setdefault(norm(c), c)
    used, out = set(), {}
    for role, candidates in roles.items():
        out[role] = None
        for cand in candidates:
            col = by_norm.get(norm(cand))
            if col is not None and col not in used:
                out[role] = col
                used.add(col)
                break
    return out
