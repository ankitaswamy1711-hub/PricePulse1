"""Data cleaning, outlier removal, categorization, and panel aggregation pipeline."""

import json
import re
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR, UCI_EXCEL_FILENAME
from src.data_collection.download_dataset import load_raw_transactions

NON_PRODUCT_STOCK_CODES = {
    "POST",
    "DOT",
    "M",
    "BANK CHARGES",
    "D",
    "S",
    "AMAZONFEE",
    "CRUK",
    "PADS",
    "C2",
    "B",
    "ADJUST",
    "ADJUST2",
    "GIFT_0001_10",
    "GIFT_0001_20",
    "GIFT_0001_30",
    "GIFT_0001_40",
    "GIFT_0001_50",
}

CATEGORY_RULES = [
    ("Lighting & Seasonal", r"\b(light|fairy|lantern|christmas|xmas|easter|bunting|garland|tree|wreath|star)\b"),
    ("Kitchen & Dining", r"\b(mug|cup|bowl|plate|tea|coffee|cake|tin|bottle|jar|napkin|tray|spoon|coaster|lunch|glass|jug)\b"),
    ("Bags & Accessories", r"\b(bag|purse|pouch|umbrella|scarf|tote|luggage|keyring|washbag|shopper|rucksack)\b"),
    ("Stationery & Gifts", r"\b(card|notebook|pen|pencil|sticker|wrap|ribbon|tape|tag|gift|paper|diary|journal)\b"),
    ("Kids & Toys", r"\b(toy|doll|game|play|puzzle|child|mini|rabbit|bear|dinosaur|domino|chalk)\b"),
    ("Home & Decor", r"\b(candle|holder|frame|clock|sign|plaque|mirror|heart|cushion|drawer|hook|vase|box|basket|doormat)\b"),
]


def assign_category(description: str) -> str:
    """Map raw product description to a standardized retail category."""
    text = str(description).lower()
    for category, pattern in CATEGORY_RULES:
        if re.search(pattern, text):
            return category
    return "General Merchandise"


def assign_customer_segment(avg_order_qty: float, has_customer_id: bool) -> str:
    """Assign a privacy-conscious aggregated customer segment tier."""
    if not has_customer_id:
        return "Guest Checkout"
    if avg_order_qty >= 24:
        return "Wholesale Bulk"
    if avg_order_qty >= 8:
        return "Repeat Loyal"
    return "Standard Retail"


def run_preprocessing(
    max_products: int = 100,
    min_transactions_per_product: int = 100,
    force_reload_excel: bool = False,
) -> Tuple[pd.DataFrame, Dict]:
    """Clean raw UCI Online Retail transactions and build a product-hour panel.

    Saves:
      - data/processed/cleaned_transactions.csv
      - data/processed/product_panel.csv
      - reports/preprocessing_report.json
    """
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    cached_raw_csv = PROCESSED_DATA_DIR / "raw_uci_cached.csv"
    if cached_raw_csv.exists() and not force_reload_excel:
        df = pd.read_csv(
            cached_raw_csv,
            dtype={"InvoiceNo": str, "StockCode": str, "Description": str, "Country": str},
            parse_dates=["InvoiceDate"],
        )
    else:
        excel_path = RAW_DATA_DIR / UCI_EXCEL_FILENAME
        df = load_raw_transactions(excel_path)
        df.to_csv(cached_raw_csv, index=False)

    initial_rows = int(len(df))

    # 1. Data type conversions & whitespace normalization
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["Description"] = df["Description"].astype("string").str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")

    # 2. Missing value handling (critical fields cannot be null)
    df = df.dropna(subset=["InvoiceNo", "StockCode", "Description", "InvoiceDate", "Quantity", "UnitPrice"])
    after_missing_rows = int(len(df))

    # 3. Duplicate removal
    df = df.drop_duplicates()
    after_dedup_rows = int(len(df))

    # 4. Remove cancellations, service codes, and non-positive values
    df = df[~df["InvoiceNo"].str.startswith("C", na=False)]
    df = df[~df["StockCode"].isin(NON_PRODUCT_STOCK_CODES)]
    df = df[df["StockCode"].str.match(r"^[0-9A-Z]{4,10}$", na=False)]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    after_validity_rows = int(len(df))

    # 5. Outlier analysis (1st - 99th percentile + IQR inspection)
    q_low, q_high = df["Quantity"].quantile([0.01, 0.99]).tolist()
    p_low, p_high = df["UnitPrice"].quantile([0.01, 0.99]).tolist()
    p_low = max(float(p_low), 0.25)
    q_high = min(float(q_high), 250.0)
    p_high = min(float(p_high), 150.0)

    df = df[
        (df["Quantity"] >= max(1.0, float(q_low)))
        & (df["Quantity"] <= q_high)
        & (df["UnitPrice"] >= p_low)
        & (df["UnitPrice"] <= p_high)
    ].copy()
    after_outlier_rows = int(len(df))

    # 6. Privacy-conscious customer segment derivation (no CustomerID stored downstream)
    has_cid = df["CustomerID"].notna()
    inv_avg_qty = df.groupby("InvoiceNo")["Quantity"].transform("mean")
    df["customer_segment"] = [
        assign_customer_segment(float(q), bool(c))
        for q, c in zip(inv_avg_qty, has_cid)
    ]

    # 7. Canonical product description & category
    canonical_desc = (
        df.groupby("StockCode")["Description"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])
    )
    df["canonical_name"] = df["StockCode"].map(canonical_desc).str.title()
    df["category"] = df["canonical_name"].map(assign_category)

    # 8. Filter top active products with sufficient history
    product_stats = (
        df.groupby("StockCode")
        .agg(
            tx_count=("InvoiceNo", "count"),
            active_months=("InvoiceDate", lambda s: s.dt.to_period("M").nunique()),
            price_std=("UnitPrice", "std"),
        )
        .reset_index()
    )
    eligible = product_stats[
        (product_stats["tx_count"] >= min_transactions_per_product)
        & (product_stats["active_months"] >= 6)
    ].sort_values(["tx_count", "price_std"], ascending=[False, False])

    selected_codes = eligible.head(max_products)["StockCode"].tolist()
    df_selected = df[df["StockCode"].isin(selected_codes)].copy()

    # Deterministic friendly Product IDs: PROD-001 .. PROD-100
    code_to_pid = {
        code: f"PROD-{idx + 1:03d}"
        for idx, code in enumerate(selected_codes)
    }
    df_selected["product_id"] = df_selected["StockCode"].map(code_to_pid)
    df_selected["revenue"] = df_selected["Quantity"] * df_selected["UnitPrice"]

    # Drop CustomerID PII before saving cleaned transactions
    cleaned_cols = [
        "product_id",
        "StockCode",
        "canonical_name",
        "category",
        "InvoiceNo",
        "InvoiceDate",
        "Quantity",
        "UnitPrice",
        "revenue",
        "customer_segment",
        "Country",
    ]
    cleaned_out = PROCESSED_DATA_DIR / "cleaned_transactions.csv"
    df_selected[cleaned_cols].to_csv(cleaned_out, index=False)

    # 9. Aggregate to Product-Hour panel (preserves real hour_of_day, day_of_week, month)
    df_selected["timestamp"] = df_selected["InvoiceDate"].dt.floor("h")
    panel = (
        df_selected.groupby(["product_id", "StockCode", "canonical_name", "category", "timestamp"], as_index=False)
        .agg(
            units_sold=("Quantity", "sum"),
            revenue=("revenue", "sum"),
            tx_count=("InvoiceNo", "count"),
            customer_segment=("customer_segment", lambda s: s.mode().iloc[0]),
        )
    )
    panel["unit_price"] = (panel["revenue"] / panel["units_sold"]).round(4)
    panel = panel.sort_values(["product_id", "timestamp"]).reset_index(drop=True)

    panel_out = PROCESSED_DATA_DIR / "product_panel.csv"
    panel.to_csv(panel_out, index=False)

    report = {
        "source_dataset": "UCI Machine Learning Repository - Online Retail (ID 352)",
        "license": "CC BY 4.0",
        "initial_raw_rows": initial_rows,
        "after_missing_value_filter": after_missing_rows,
        "after_duplicate_removal": after_dedup_rows,
        "after_validity_and_cancellation_filter": after_validity_rows,
        "after_outlier_filter": after_outlier_rows,
        "outlier_bounds": {
            "quantity_min": max(1.0, float(q_low)),
            "quantity_max": float(q_high),
            "unit_price_min": float(p_low),
            "unit_price_max": float(p_high),
        },
        "selected_products_count": len(selected_codes),
        "selected_transactions_count": int(len(df_selected)),
        "panel_rows_count": int(len(panel)),
        "date_range": {
            "start": str(panel["timestamp"].min()),
            "end": str(panel["timestamp"].max()),
        },
        "category_distribution": panel.groupby("category")["product_id"].nunique().to_dict(),
    }

    with open(REPORTS_DIR / "preprocessing_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return panel, report


if __name__ == "__main__":
    panel_df, summary = run_preprocessing()
    print(json.dumps(summary, indent=2))
