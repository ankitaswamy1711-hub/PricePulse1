"""Database seeding and real-time refresh cycle orchestration for PricePulse."""

import json
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sqlalchemy import desc
from sqlalchemy.orm import Session

from src.config import DEFAULT_MAX_PREMIUM_RATIO, DEFAULT_MIN_MARGIN_RATIO, MODELS_DIR, PROCESSED_DATA_DIR
from src.competitor_monitoring.monitor import update_competitor_prices
from src.database.db import get_db_session, init_db
from src.database.models import (
    Alert,
    CompetitorPrice,
    Inventory,
    OrderEvent,
    PriceHistory,
    PriceRecommendation,
    Product,
    SalesHistory,
)
from src.flash_sale_detection.detector import detect_flash_sales, simulate_order_burst
from src.optimization.engine import OptimizationInput, optimize_product_price


def _stock_status_label(stock: int, reorder_level: int) -> str:
    if stock <= reorder_level:
        return "Low Stock"
    if stock <= reorder_level * 2:
        return "Moderate"
    return "Healthy"


def seed_database(force_reset: bool = False) -> Dict[str, int]:
    """Initialize SQLite tables and populate products, inventory, sales, competitors, and recommendations."""
    init_db()
    with get_db_session() as session:
        existing_count = session.query(Product).count()
        if existing_count > 0 and not force_reset:
            return {"status": "already_seeded", "products": existing_count}

        if force_reset:
            for model in [
                Alert,
                OrderEvent,
                PriceHistory,
                PriceRecommendation,
                CompetitorPrice,
                SalesHistory,
                Inventory,
                Product,
            ]:
                session.query(model).delete()
            session.flush()

        df = pd.read_csv(
            PROCESSED_DATA_DIR / "featured_dataset.csv",
            dtype={"StockCode": str},
            parse_dates=["timestamp"],
        )
        with open(MODELS_DIR / "elasticity_map.json", "r", encoding="utf-8") as f:
            elasticity_products = json.load(f).get("products", {})

        # 1. Insert 100 Products & Inventory from latest real snapshots
        latest_rows = df.sort_values("timestamp").groupby("product_id", as_index=False).last()
        avg_demands = df.groupby("product_id")["units_sold"].mean().to_dict()

        for _, row in latest_rows.iterrows():
            pid = str(row["product_id"])
            base_p = round(float(row["base_price"]), 2)
            cur_p = round(float(row["unit_price"]), 2)
            min_p = round(max(0.15, base_p * DEFAULT_MIN_MARGIN_RATIO), 2)
            max_p = round(max(min_p + 0.50, base_p * DEFAULT_MAX_PREMIUM_RATIO), 2)
            cur_p = round(float(np.clip(cur_p, min_p, max_p)), 2)

            e_info = elasticity_products.get(pid, {})
            elasticity = float(e_info.get("elasticity", -1.2))
            avg_d = round(float(avg_demands.get(pid, 8.0)), 2)

            prod = Product(
                product_id=pid,
                stock_code=str(row["StockCode"]),
                name=str(row["canonical_name"]),
                category=str(row["category"]),
                base_price=base_p,
                current_price=cur_p,
                min_price=min_p,
                max_price=max_p,
                elasticity=elasticity,
                avg_daily_demand=avg_d,
                customer_segment=str(row["customer_segment"]),
                data_origin="UCI Online Retail + Simulated Comp/Inventory",
            )
            session.add(prod)

            stock = int(row["current_inventory"])
            max_stock = int(row["max_stock"])
            reorder_lvl = int(max(20, round(max_stock * 0.22)))
            inv = Inventory(
                product_id=pid,
                current_stock=stock,
                reorder_level=reorder_lvl,
                max_stock=max_stock,
                stock_status=_stock_status_label(stock, reorder_lvl),
                is_simulated=True,
            )
            session.add(inv)

            # Initial price history baseline entry
            session.add(
                PriceHistory(
                    product_id=pid,
                    old_price=base_p,
                    new_price=cur_p,
                    reason="Initial catalog price synced from latest UCI Online Retail period",
                    source="uci_baseline",
                    changed_at=pd.Timestamp(row["timestamp"]).to_pydatetime(),
                )
            )

        session.flush()

        # 2. Insert daily aggregated real sales history (fast & compact for charts)
        df["sale_day"] = df["timestamp"].dt.floor("D")
        daily_sales = (
            df.groupby(["product_id", "sale_day"], as_index=False)
            .agg(
                units_sold=("units_sold", "sum"),
                revenue=("revenue", "sum"),
                seasonal_index=("seasonal_demand", "mean"),
                customer_segment=("customer_segment", lambda s: s.mode().iloc[0]),
            )
        )
        daily_sales["unit_price"] = (daily_sales["revenue"] / daily_sales["units_sold"]).round(2)

        sales_objects = [
            SalesHistory(
                product_id=str(r["product_id"]),
                sale_date=pd.Timestamp(r["sale_day"]).to_pydatetime(),
                units_sold=int(r["units_sold"]),
                unit_price=float(r["unit_price"]),
                revenue=round(float(r["revenue"]), 2),
                seasonal_index=round(float(r["seasonal_index"]), 4),
                customer_segment=str(r["customer_segment"]),
                is_simulated=False,
            )
            for _, r in daily_sales.iterrows()
        ]
        session.bulk_save_objects(sales_objects)
        session.flush()

        # 3. Seed recent simulated competitor price snapshots (3 history steps so trends appear immediately)
        for step_idx in range(3):
            update_competitor_prices(session, seed=100 + step_idx)

        # 4. Generate initial AI price recommendations for all products
        refresh_recommendations(session, latest_rows_df=latest_rows)

        # 5. Seed baseline order events + 2 simulated flash sale spikes so Flash Sale page is populated
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        rng = np.random.default_rng(42)
        for pid in latest_rows["product_id"].head(12):
            for m_offset in range(25, 0, -3):
                session.add(
                    OrderEvent(
                        product_id=str(pid),
                        units=int(rng.integers(1, 4)),
                        unit_price=float(latest_rows.loc[latest_rows["product_id"] == pid, "unit_price"].iloc[0]),
                        event_time=now - timedelta(minutes=m_offset),
                        is_simulated=True,
                    )
                )
        session.flush()

        top_pids = latest_rows["product_id"].head(2).tolist()
        for idx, sp_pid in enumerate(top_pids):
            simulate_order_burst(session, str(sp_pid), total_units=34 + idx * 10, seed=500 + idx)

        return {
            "status": "seeded",
            "products": int(len(latest_rows)),
            "sales_rows": int(len(sales_objects)),
        }


def refresh_recommendations(
    session: Session,
    product_ids: Optional[List[str]] = None,
    latest_rows_df: Optional[pd.DataFrame] = None,
) -> List[Dict]:
    """Compute and store fresh AI price recommendations for products."""
    if latest_rows_df is None:
        feat_df = pd.read_csv(PROCESSED_DATA_DIR / "featured_dataset.csv", dtype={"StockCode": str}, parse_dates=["timestamp"])
        latest_rows_df = feat_df.sort_values("timestamp").groupby("product_id", as_index=False).last()

    latest_lookup = latest_rows_df.set_index("product_id").to_dict(orient="index")

    query = session.query(Product)
    if product_ids:
        query = query.filter(Product.product_id.in_(product_ids))
    products = query.all()

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    results: List[Dict] = []

    for prod in products:
        inv = session.query(Inventory).filter(Inventory.product_id == prod.product_id).first()
        comp = (
            session.query(CompetitorPrice)
            .filter(CompetitorPrice.product_id == prod.product_id)
            .order_by(desc(CompetitorPrice.recorded_at), desc(CompetitorPrice.id))
            .first()
        )
        feat = latest_lookup.get(prod.product_id, {})

        inp = OptimizationInput(
            product_id=prod.product_id,
            category=prod.category,
            customer_segment=prod.customer_segment,
            base_price=prod.base_price,
            current_price=prod.current_price,
            min_price=prod.min_price,
            max_price=prod.max_price,
            competitor_price=comp.competitor_price if comp else prod.base_price,
            current_inventory=inv.current_stock if inv else 50,
            max_stock=inv.max_stock if inv else 200,
            historical_demand=float(feat.get("historical_demand", prod.avg_daily_demand)),
            previous_sales=float(feat.get("previous_sales", prod.avg_daily_demand)),
            demand_ema=float(feat.get("demand_ema", prod.avg_daily_demand)),
            seasonal_demand=float(feat.get("seasonal_demand", 1.0)),
            elasticity=prod.elasticity,
            day_of_week=now.weekday(),
            hour_of_day=now.hour,
            month=now.month,
            lag_price_1=prod.current_price,
        )
        opt = optimize_product_price(inp)
        needs_review = abs(opt["price_difference_pct"]) >= 3.0 or abs(opt["revenue_lift_pct"]) >= 2.5

        rec = PriceRecommendation(
            product_id=prod.product_id,
            current_price=opt["current_price"],
            rf_predicted_price=opt["rf_predicted_price"],
            xgb_predicted_price=opt["xgb_predicted_price"],
            recommended_price=opt["recommended_price"],
            competitor_price=opt["competitor_price"],
            predicted_demand=opt["predicted_demand"],
            expected_revenue=opt["expected_revenue"],
            current_expected_revenue=opt["current_expected_revenue"],
            revenue_lift_pct=opt["revenue_lift_pct"],
            needs_review=needs_review,
            explanation=opt["explanation"],
            status="pending",
            created_at=now,
        )
        session.add(rec)
        results.append(opt)

    session.flush()
    return results


def run_realtime_refresh_cycle(session: Session) -> Dict:
    """Execute one periodic cycle: competitor update -> flash sale check -> recommendation refresh."""
    comp_updates = update_competitor_prices(session)
    alerts = detect_flash_sales(session)
    recs = refresh_recommendations(session)
    return {
        "competitor_updates": len(comp_updates),
        "flash_sale_alerts": len(alerts),
        "recommendations_refreshed": len(recs),
        "timestamp": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
    }


if __name__ == "__main__":
    summary = seed_database(force_reset=True)
    print(json.dumps(summary, indent=2))
