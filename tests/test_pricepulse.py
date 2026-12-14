"""Comprehensive unit and integration tests for PricePulse."""

import json
import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from fastapi.testclient import TestClient

os.environ["PRICEPULSE_BG_REFRESH"] = "false"

from backend.main import app
from src.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from src.database.models import OrderEvent
from src.flash_sale_detection.detector import compute_sliding_windows
from src.optimization.engine import OptimizationInput, optimize_product_price, predict_ml_prices


def test_processed_datasets_exist_and_chronological():
    """Verify preprocessed and split datasets exist without chronological leakage."""
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train_dataset.csv", parse_dates=["timestamp"])
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test_dataset.csv", parse_dates=["timestamp"])
    assert len(train_df) > 10000
    assert len(test_df) > 2000
    assert train_df["timestamp"].max() <= test_df["timestamp"].min()
    assert train_df["unit_price"].min() > 0
    assert train_df["units_sold"].min() > 0


def test_models_and_metrics_artifacts():
    """Verify trained models and evaluation metrics are persisted."""
    assert (MODELS_DIR / "rf_price_model.joblib").exists()
    assert (MODELS_DIR / "xgb_price_model.joblib").exists()
    assert (MODELS_DIR / "demand_model.joblib").exists()
    assert (MODELS_DIR / "elasticity_map.json").exists()
    with open(REPORTS_DIR / "model_evaluation.json", "r", encoding="utf-8") as f:
        report = json.load(f)
    assert report["price_prediction_models"]["random_forest"]["r2"] > 0.8
    assert report["price_prediction_models"]["xgboost"]["r2"] > 0.8
    assert report["price_elasticity_summary"]["products_estimated"] == 100


def test_price_optimization_constraints():
    """Verify optimizer respects min/max bounds, max step change, and produces explanations."""
    inp = OptimizationInput(
        product_id="PROD-001",
        category="Home & Decor",
        customer_segment="Standard Retail",
        base_price=2.95,
        current_price=2.95,
        min_price=2.05,
        max_price=4.30,
        competitor_price=3.10,
        current_inventory=80,
        max_stock=200,
        historical_demand=12.0,
        previous_sales=10.0,
        demand_ema=11.0,
        seasonal_demand=1.1,
        elasticity=-1.3,
        day_of_week=2,
        hour_of_day=14,
        month=11,
        max_price_change_pct=0.15,
    )
    ml = predict_ml_prices(inp)
    assert ml["rf_predicted_price"] > 0
    assert ml["xgb_predicted_price"] > 0

    opt = optimize_product_price(inp)
    assert opt["bounds_applied"]["min_allowed"] <= opt["recommended_price"] <= opt["bounds_applied"]["max_allowed"]
    assert 2.05 <= opt["recommended_price"] <= 4.30
    assert abs(opt["price_difference_pct"]) <= 15.01
    assert len(opt["price_revenue_curve"]) >= 10
    assert len(opt["explanation"]) > 20


def test_sliding_window_flash_sale_aggregation():
    """Verify 5-minute window / 1-minute slide aggregates events accurately."""
    now = datetime(2026, 1, 15, 12, 30, 0)
    events = [
        OrderEvent(product_id="PROD-001", units=10, unit_price=3.0, event_time=now - timedelta(minutes=2)),
        OrderEvent(product_id="PROD-001", units=15, unit_price=3.0, event_time=now - timedelta(minutes=1)),
        OrderEvent(product_id="PROD-001", units=5, unit_price=3.0, event_time=now - timedelta(minutes=20)),
    ]
    windows = compute_sliding_windows(events, window_minutes=5, slide_minutes=1, horizon_minutes=25, reference_time=now)
    assert len(windows) > 10
    assert windows[-1]["units"] == 25


def test_fastapi_endpoints_end_to_end():
    """Verify all required FastAPI endpoints return valid 200 responses and real data."""
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["total_products"] == 100

        prods = client.get("/products", params={"category": "Home & Decor"})
        assert prods.status_code == 200
        plist = prods.json()["products"]
        assert len(plist) > 0
        pid = plist[0]["product_id"]

        detail = client.get(f"/products/{pid}")
        assert detail.status_code == 200
        assert detail.json()["product_id"] == pid

        pred = client.post("/predict-price", json={"product_id": pid})
        assert pred.status_code == 200
        assert pred.json()["rf_predicted_price"] > 0

        opt = client.post("/optimize-price", json={"product_id": pid, "persist": False})
        assert opt.status_code == 200
        assert opt.json()["recommended_price"] > 0

        fc = client.get(f"/demand-forecast/{pid}", params={"horizon_days": 7})
        assert fc.status_code == 200
        assert len(fc.json()["forecast"]) == 7

        comp = client.get(f"/competitor-prices/{pid}")
        assert comp.status_code == 200
        assert comp.json()["latest"]["source"] in ("simulated", "external_api")

        hist = client.get(f"/price-history/{pid}")
        assert hist.status_code == 200
        assert len(hist.json()["history"]) >= 1

        alerts = client.get("/alerts")
        assert alerts.status_code == 200
        assert "alerts" in alerts.json()

        analytics = client.get("/analytics")
        assert analytics.status_code == 200
        assert analytics.json()["kpis"]["total_products"] == 100

        flash_sim = client.post("/simulate/flash-sale", json={"product_id": pid, "burst_units": 40})
        assert flash_sim.status_code == 200
        assert len(flash_sim.json()["alerts_triggered"]) >= 1

        # 404 verification on invalid product
        missing = client.get("/products/NON-EXISTENT-999")
        assert missing.status_code == 404
