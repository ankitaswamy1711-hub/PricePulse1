"""REST API routes for PricePulse."""

from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import desc, func
from sqlalchemy.orm import Session

from backend.schemas.pricing import (
    ApplyPriceRequest,
    FlashSaleSimulateRequest,
    HealthResponse,
    OptimizePriceRequest,
    OptimizePriceResponse,
    PredictPriceRequest,
    PredictPriceResponse,
)
from src.competitor_monitoring.monitor import classify_positioning
from src.database.db import get_db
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
from src.database.seed import refresh_recommendations, run_realtime_refresh_cycle
from src.flash_sale_detection.detector import compute_sliding_windows, simulate_order_burst
from src.optimization.engine import (
    REGISTRY,
    OptimizationInput,
    optimize_product_price,
    predict_demand_at_price,
    predict_ml_prices,
)

router = APIRouter()


def _build_optimization_input(
    session: Session,
    prod: Product,
    competitor_price: Optional[float] = None,
    current_inventory: Optional[int] = None,
    historical_demand: Optional[float] = None,
    seasonal_demand: Optional[float] = None,
    day_of_week: Optional[int] = None,
    hour_of_day: Optional[int] = None,
    month: Optional[int] = None,
    max_price_change_pct: float = 0.15,
) -> OptimizationInput:
    inv = session.query(Inventory).filter(Inventory.product_id == prod.product_id).first()
    comp = (
        session.query(CompetitorPrice)
        .filter(CompetitorPrice.product_id == prod.product_id)
        .order_by(desc(CompetitorPrice.recorded_at), desc(CompetitorPrice.id))
        .first()
    )
    recent_sales = (
        session.query(SalesHistory)
        .filter(SalesHistory.product_id == prod.product_id)
        .order_by(desc(SalesHistory.sale_date))
        .limit(7)
        .all()
    )

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    hist_d = (
        float(historical_demand)
        if historical_demand is not None
        else (
            sum(s.units_sold for s in recent_sales) / max(len(recent_sales), 1)
            if recent_sales
            else prod.avg_daily_demand
        )
    )
    prev_sales = float(recent_sales[0].units_sold) if recent_sales else prod.avg_daily_demand
    season_idx = (
        float(seasonal_demand)
        if seasonal_demand is not None
        else (float(recent_sales[0].seasonal_index) if recent_sales else 1.0)
    )

    return OptimizationInput(
        product_id=prod.product_id,
        category=prod.category,
        customer_segment=prod.customer_segment,
        base_price=prod.base_price,
        current_price=prod.current_price,
        min_price=prod.min_price,
        max_price=prod.max_price,
        competitor_price=float(competitor_price) if competitor_price is not None else (comp.competitor_price if comp else prod.base_price),
        current_inventory=int(current_inventory) if current_inventory is not None else (inv.current_stock if inv else 50),
        max_stock=inv.max_stock if inv else 200,
        historical_demand=hist_d,
        previous_sales=prev_sales,
        demand_ema=hist_d,
        seasonal_demand=season_idx,
        elasticity=prod.elasticity,
        day_of_week=day_of_week if day_of_week is not None else now.weekday(),
        hour_of_day=hour_of_day if hour_of_day is not None else now.hour,
        month=month if month is not None else now.month,
        lag_price_1=prod.current_price,
        max_price_change_pct=max_price_change_pct,
    )


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(db: Session = Depends(get_db)):
    """Verify database connectivity, loaded ML models, and operational counts."""
    REGISTRY.load()
    total_products = db.query(func.count(Product.product_id)).scalar() or 0
    active_alerts = db.query(func.count(Alert.id)).filter(Alert.is_active == True).scalar() or 0
    return HealthResponse(
        status="healthy",
        database_connected=True,
        models_loaded=REGISTRY._loaded,
        total_products=int(total_products),
        active_alerts=int(active_alerts),
        timestamp=datetime.now(timezone.utc).replace(tzinfo=None),
    )


@router.get("/products", tags=["Products"])
def list_products(
    category: Optional[str] = Query(None),
    stock_status: Optional[str] = Query(None),
    min_price: Optional[float] = Query(None, ge=0),
    max_price: Optional[float] = Query(None, ge=0),
    search: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    """List products enriched with latest inventory, competitor price, and AI recommendation."""
    query = db.query(Product, Inventory).outerjoin(Inventory, Product.product_id == Inventory.product_id)
    if category and category != "All":
        query = query.filter(Product.category == category)
    if min_price is not None:
        query = query.filter(Product.current_price >= min_price)
    if max_price is not None:
        query = query.filter(Product.current_price <= max_price)
    if search:
        pattern = f"%{search.strip()}%"
        query = query.filter(
            (Product.product_id.ilike(pattern))
            | (Product.name.ilike(pattern))
            | (Product.stock_code.ilike(pattern))
        )
    if stock_status and stock_status != "All":
        query = query.filter(Inventory.stock_status == stock_status)

    rows = query.order_by(Product.product_id).all()

    # Latest recommendation & competitor per product (subquery via latest id)
    rec_sub = (
        db.query(
            PriceRecommendation.product_id,
            func.max(PriceRecommendation.id).label("max_id"),
        )
        .group_by(PriceRecommendation.product_id)
        .subquery()
    )
    latest_recs = {
        r.product_id: r
        for r in db.query(PriceRecommendation)
        .join(rec_sub, PriceRecommendation.id == rec_sub.c.max_id)
        .all()
    }

    comp_sub = (
        db.query(
            CompetitorPrice.product_id,
            func.max(CompetitorPrice.id).label("max_id"),
        )
        .group_by(CompetitorPrice.product_id)
        .subquery()
    )
    latest_comps = {
        c.product_id: c
        for c in db.query(CompetitorPrice)
        .join(comp_sub, CompetitorPrice.id == comp_sub.c.max_id)
        .all()
    }

    items = []
    for prod, inv in rows:
        rec = latest_recs.get(prod.product_id)
        comp = latest_comps.get(prod.product_id)
        items.append(
            {
                "product_id": prod.product_id,
                "stock_code": prod.stock_code,
                "name": prod.name,
                "category": prod.category,
                "base_price": prod.base_price,
                "current_price": prod.current_price,
                "min_price": prod.min_price,
                "max_price": prod.max_price,
                "elasticity": prod.elasticity,
                "avg_daily_demand": prod.avg_daily_demand,
                "customer_segment": prod.customer_segment,
                "current_stock": inv.current_stock if inv else 0,
                "reorder_level": inv.reorder_level if inv else 0,
                "max_stock": inv.max_stock if inv else 0,
                "stock_status": inv.stock_status if inv else "Unknown",
                "competitor_price": comp.competitor_price if comp else prod.base_price,
                "competitor_name": comp.competitor_name if comp else "Simulated",
                "competitor_source": comp.source if comp else "simulated",
                "recommended_price": rec.recommended_price if rec else prod.current_price,
                "predicted_demand": rec.predicted_demand if rec else prod.avg_daily_demand,
                "expected_revenue": rec.expected_revenue if rec else round(prod.current_price * prod.avg_daily_demand, 2),
                "current_expected_revenue": rec.current_expected_revenue if rec else round(prod.current_price * prod.avg_daily_demand, 2),
                "revenue_lift_pct": rec.revenue_lift_pct if rec else 0.0,
                "needs_review": rec.needs_review if rec else False,
                "explanation": rec.explanation if rec else "",
            }
        )
    return {"count": len(items), "products": items}


@router.get("/products/{product_id}", tags=["Products"])
def get_product(product_id: str, db: Session = Depends(get_db)):
    """Get detailed state for a single product."""
    prod = db.query(Product).filter(Product.product_id == product_id).first()
    if not prod:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")
    inv = db.query(Inventory).filter(Inventory.product_id == product_id).first()
    comp = (
        db.query(CompetitorPrice)
        .filter(CompetitorPrice.product_id == product_id)
        .order_by(desc(CompetitorPrice.recorded_at), desc(CompetitorPrice.id))
        .first()
    )
    rec = (
        db.query(PriceRecommendation)
        .filter(PriceRecommendation.product_id == product_id)
        .order_by(desc(PriceRecommendation.created_at), desc(PriceRecommendation.id))
        .first()
    )
    return {
        "product_id": prod.product_id,
        "stock_code": prod.stock_code,
        "name": prod.name,
        "category": prod.category,
        "base_price": prod.base_price,
        "current_price": prod.current_price,
        "min_price": prod.min_price,
        "max_price": prod.max_price,
        "elasticity": prod.elasticity,
        "avg_daily_demand": prod.avg_daily_demand,
        "customer_segment": prod.customer_segment,
        "data_origin": prod.data_origin,
        "inventory": {
            "current_stock": inv.current_stock if inv else 0,
            "reorder_level": inv.reorder_level if inv else 0,
            "max_stock": inv.max_stock if inv else 0,
            "stock_status": inv.stock_status if inv else "Unknown",
            "is_simulated": inv.is_simulated if inv else True,
        },
        "latest_competitor": {
            "competitor_name": comp.competitor_name if comp else "Simulated",
            "competitor_price": comp.competitor_price if comp else prod.base_price,
            "price_diff": comp.price_diff if comp else 0.0,
            "pct_diff": comp.pct_diff if comp else 0.0,
            "source": comp.source if comp else "simulated",
        },
        "latest_recommendation": {
            "recommended_price": rec.recommended_price if rec else prod.current_price,
            "rf_predicted_price": rec.rf_predicted_price if rec else prod.current_price,
            "xgb_predicted_price": rec.xgb_predicted_price if rec else prod.current_price,
            "predicted_demand": rec.predicted_demand if rec else prod.avg_daily_demand,
            "expected_revenue": rec.expected_revenue if rec else 0.0,
            "revenue_lift_pct": rec.revenue_lift_pct if rec else 0.0,
            "explanation": rec.explanation if rec else "",
        },
    }


@router.post("/predict-price", response_model=PredictPriceResponse, tags=["Pricing & ML"])
def predict_price(req: PredictPriceRequest, db: Session = Depends(get_db)):
    """Run Random Forest and XGBoost models to predict recommended price for a product."""
    prod = db.query(Product).filter(Product.product_id == req.product_id).first()
    if not prod:
        raise HTTPException(status_code=404, detail=f"Product {req.product_id} not found")

    inp = _build_optimization_input(
        db,
        prod,
        competitor_price=req.competitor_price,
        current_inventory=req.current_inventory,
        historical_demand=req.historical_demand,
        seasonal_demand=req.seasonal_demand,
        day_of_week=req.day_of_week,
        hour_of_day=req.hour_of_day,
        month=req.month,
    )
    preds = predict_ml_prices(inp)
    return PredictPriceResponse(
        product_id=prod.product_id,
        current_price=prod.current_price,
        **preds,
    )


@router.post("/optimize-price", response_model=OptimizePriceResponse, tags=["Pricing & ML"])
def optimize_price(req: OptimizePriceRequest, db: Session = Depends(get_db)):
    """Run the Dynamic Price Optimization Engine and return price-revenue curve & explanation."""
    prod = db.query(Product).filter(Product.product_id == req.product_id).first()
    if not prod:
        raise HTTPException(status_code=404, detail=f"Product {req.product_id} not found")

    inp = _build_optimization_input(
        db,
        prod,
        competitor_price=req.competitor_price,
        current_inventory=req.current_inventory,
        historical_demand=req.historical_demand,
        seasonal_demand=req.seasonal_demand,
        max_price_change_pct=req.max_price_change_pct,
    )
    opt = optimize_product_price(inp)

    if req.persist:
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
            needs_review=abs(opt["price_difference_pct"]) >= 3.0,
            explanation=opt["explanation"],
            status="pending",
        )
        db.add(rec)
        db.commit()

    return OptimizePriceResponse(**opt)


@router.post("/apply-price/{product_id}", tags=["Pricing & ML"])
def apply_price(product_id: str, req: ApplyPriceRequest, db: Session = Depends(get_db)):
    """Apply a recommended (or specified) price to the product and log price history."""
    prod = db.query(Product).filter(Product.product_id == product_id).first()
    if not prod:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")

    rec = (
        db.query(PriceRecommendation)
        .filter(PriceRecommendation.product_id == product_id)
        .order_by(desc(PriceRecommendation.created_at), desc(PriceRecommendation.id))
        .first()
    )
    target_price = req.new_price if req.new_price is not None else (rec.recommended_price if rec else prod.current_price)
    bounded_price = round(min(prod.max_price, max(prod.min_price, float(target_price))), 2)

    old_price = prod.current_price
    prod.current_price = bounded_price

    if rec:
        rec.status = "applied"
        rec.needs_review = False

    db.add(
        PriceHistory(
            product_id=product_id,
            old_price=old_price,
            new_price=bounded_price,
            reason=req.reason or "Manual / AI approval",
            source="dashboard_apply",
        )
    )
    db.commit()
    return {
        "product_id": product_id,
        "old_price": old_price,
        "new_price": bounded_price,
        "status": "applied",
    }


@router.get("/demand-forecast/{product_id}", tags=["Forecasting"])
def demand_forecast(
    product_id: str,
    horizon_days: int = Query(14, ge=3, le=30),
    db: Session = Depends(get_db),
):
    """Return historical daily sales plus multi-day ML demand forecast."""
    prod = db.query(Product).filter(Product.product_id == product_id).first()
    if not prod:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")

    history = (
        db.query(SalesHistory)
        .filter(SalesHistory.product_id == product_id)
        .order_by(SalesHistory.sale_date)
        .all()
    )
    hist_series = [
        {
            "date": s.sale_date.strftime("%Y-%m-%d"),
            "units_sold": s.units_sold,
            "unit_price": s.unit_price,
            "revenue": s.revenue,
            "seasonal_index": s.seasonal_index,
        }
        for s in history
    ]

    last_date = history[-1].sale_date if history else datetime.now(timezone.utc).replace(tzinfo=None)
    rolling_hist = (
        sum(s.units_sold for s in history[-7:]) / max(len(history[-7:]), 1)
        if history
        else prod.avg_daily_demand
    )
    prev_sales = float(history[-1].units_sold) if history else prod.avg_daily_demand
    season_idx = float(history[-1].seasonal_index) if history else 1.0

    inp = _build_optimization_input(db, prod, historical_demand=rolling_hist, seasonal_demand=season_idx)
    forecasts = []
    for day_offset in range(1, horizon_days + 1):
        target_dt = last_date + timedelta(days=day_offset)
        inp.day_of_week = target_dt.weekday()
        inp.month = target_dt.month
        inp.hour_of_day = 12
        inp.previous_sales = prev_sales
        inp.historical_demand = rolling_hist
        pred_units = round(predict_demand_at_price(inp, prod.current_price), 2)
        forecasts.append(
            {
                "date": target_dt.strftime("%Y-%m-%d"),
                "predicted_units": pred_units,
                "expected_revenue": round(pred_units * prod.current_price, 2),
                "day_of_week": target_dt.strftime("%a"),
            }
        )
        # Update autoregressive state
        prev_sales = pred_units
        rolling_hist = 0.7 * rolling_hist + 0.3 * pred_units

    return {
        "product_id": product_id,
        "product_name": prod.name,
        "category": prod.category,
        "current_price": prod.current_price,
        "historical_demand": hist_series,
        "forecast": forecasts,
    }


@router.get("/competitor-prices/{product_id}", tags=["Competitor Intelligence"])
def competitor_prices(product_id: str, db: Session = Depends(get_db)):
    """Return competitor price history and positioning for a specific product."""
    prod = db.query(Product).filter(Product.product_id == product_id).first()
    if not prod:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")

    rows = (
        db.query(CompetitorPrice)
        .filter(CompetitorPrice.product_id == product_id)
        .order_by(CompetitorPrice.recorded_at, CompetitorPrice.id)
        .all()
    )
    history = [
        {
            "competitor_name": r.competitor_name,
            "our_price": r.our_price,
            "competitor_price": r.competitor_price,
            "price_diff": r.price_diff,
            "pct_diff": r.pct_diff,
            "change_from_prev": r.change_from_prev,
            "positioning": classify_positioning(r.pct_diff),
            "source": r.source,
            "recorded_at": r.recorded_at.isoformat(),
        }
        for r in rows
    ]
    return {
        "product_id": product_id,
        "product_name": prod.name,
        "our_current_price": prod.current_price,
        "latest": history[-1] if history else None,
        "history": history,
    }


@router.get("/competitor-overview", tags=["Competitor Intelligence"])
def competitor_overview(db: Session = Depends(get_db)):
    """Return latest competitor price comparison across all products."""
    comp_sub = (
        db.query(
            CompetitorPrice.product_id,
            func.max(CompetitorPrice.id).label("max_id"),
        )
        .group_by(CompetitorPrice.product_id)
        .subquery()
    )
    rows = (
        db.query(CompetitorPrice, Product)
        .join(comp_sub, CompetitorPrice.id == comp_sub.c.max_id)
        .join(Product, Product.product_id == CompetitorPrice.product_id)
        .order_by(Product.product_id)
        .all()
    )
    items = [
        {
            "product_id": prod.product_id,
            "name": prod.name,
            "category": prod.category,
            "our_price": prod.current_price,
            "competitor_name": comp.competitor_name,
            "competitor_price": comp.competitor_price,
            "price_diff": round(prod.current_price - comp.competitor_price, 2),
            "pct_diff": round(((prod.current_price - comp.competitor_price) / max(comp.competitor_price, 0.01)) * 100.0, 2),
            "change_from_prev": comp.change_from_prev,
            "positioning": classify_positioning(
                ((prod.current_price - comp.competitor_price) / max(comp.competitor_price, 0.01)) * 100.0
            ),
            "source": comp.source,
            "recorded_at": comp.recorded_at.isoformat(),
        }
        for comp, prod in rows
    ]
    return {"count": len(items), "comparisons": items}


@router.get("/price-history/{product_id}", tags=["Pricing & ML"])
def price_history(product_id: str, db: Session = Depends(get_db)):
    """Return historical price changes for a product."""
    prod = db.query(Product).filter(Product.product_id == product_id).first()
    if not prod:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")

    rows = (
        db.query(PriceHistory)
        .filter(PriceHistory.product_id == product_id)
        .order_by(desc(PriceHistory.changed_at), desc(PriceHistory.id))
        .all()
    )
    return {
        "product_id": product_id,
        "product_name": prod.name,
        "history": [
            {
                "id": r.id,
                "old_price": r.old_price,
                "new_price": r.new_price,
                "reason": r.reason,
                "source": r.source,
                "changed_at": r.changed_at.isoformat(),
            }
            for r in rows
        ],
    }


@router.get("/alerts", tags=["Flash Sale Detection"])
def list_alerts(active_only: bool = Query(True), db: Session = Depends(get_db)):
    """Return flash sale alerts joined with product names."""
    query = db.query(Alert, Product).join(Product, Alert.product_id == Product.product_id)
    if active_only:
        query = query.filter(Alert.is_active == True)
    rows = query.order_by(desc(Alert.created_at), desc(Alert.id)).all()

    return {
        "count": len(rows),
        "alerts": [
            {
                "id": a.id,
                "product_id": a.product_id,
                "product_name": p.name,
                "category": p.category,
                "current_price": p.current_price,
                "alert_type": a.alert_type,
                "severity": a.severity,
                "window_start": a.window_start.isoformat(),
                "window_end": a.window_end.isoformat(),
                "window_units": a.window_units,
                "baseline_units": a.baseline_units,
                "spike_ratio": a.spike_ratio,
                "recommended_price": a.recommended_price,
                "message": a.message,
                "is_active": a.is_active,
                "created_at": a.created_at.isoformat(),
            }
            for a, p in rows
        ],
    }


@router.get("/flash-sale-windows/{product_id}", tags=["Flash Sale Detection"])
def flash_sale_windows(product_id: str, db: Session = Depends(get_db)):
    """Return 5-minute / 1-minute sliding-window demand aggregation series for a product."""
    prod = db.query(Product).filter(Product.product_id == product_id).first()
    if not prod:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    events = (
        db.query(OrderEvent)
        .filter(OrderEvent.product_id == product_id, OrderEvent.event_time >= now - timedelta(minutes=35))
        .all()
    )
    windows = compute_sliding_windows(events, reference_time=now)
    baseline_5m = max(2.0, round(prod.avg_daily_demand / 12.0, 2))
    return {
        "product_id": product_id,
        "product_name": prod.name,
        "baseline_5min_units": baseline_5m,
        "windows": [
            {
                "window_end": w["window_end"].strftime("%H:%M"),
                "units": w["units"],
                "order_count": w["order_count"],
            }
            for w in windows
        ],
    }


@router.get("/analytics", tags=["Analytics"])
def get_analytics(db: Session = Depends(get_db)):
    """Return executive KPIs, category breakdown, revenue comparison, and historical revenue trends."""
    REGISTRY.load()
    total_products = db.query(func.count(Product.product_id)).scalar() or 0
    avg_price = db.query(func.avg(Product.current_price)).scalar() or 0.0
    avg_demand = db.query(func.avg(Product.avg_daily_demand)).scalar() or 0.0
    total_units_sold = db.query(func.sum(SalesHistory.units_sold)).scalar() or 0
    total_hist_revenue = db.query(func.sum(SalesHistory.revenue)).scalar() or 0.0
    active_alerts = db.query(func.count(Alert.id)).filter(Alert.is_active == True).scalar() or 0

    rec_sub = (
        db.query(
            PriceRecommendation.product_id,
            func.max(PriceRecommendation.id).label("max_id"),
        )
        .group_by(PriceRecommendation.product_id)
        .subquery()
    )
    latest_recs = (
        db.query(PriceRecommendation, Product)
        .join(rec_sub, PriceRecommendation.id == rec_sub.c.max_id)
        .join(Product, Product.product_id == PriceRecommendation.product_id)
        .all()
    )

    est_current_rev = sum(r.current_expected_revenue for r, _ in latest_recs)
    est_optimized_rev = sum(r.expected_revenue for r, _ in latest_recs)
    products_needing_review = sum(1 for r, _ in latest_recs if r.needs_review)

    # Category-wise summary (historical + current vs optimized estimate)
    cat_hist = (
        db.query(
            Product.category,
            func.sum(SalesHistory.revenue).label("hist_revenue"),
            func.sum(SalesHistory.units_sold).label("hist_units"),
        )
        .join(SalesHistory, Product.product_id == SalesHistory.product_id)
        .group_by(Product.category)
        .all()
    )
    cat_opt: Dict[str, Dict[str, float]] = {}
    for rec, prod in latest_recs:
        entry = cat_opt.setdefault(prod.category, {"current_est": 0.0, "optimized_est": 0.0})
        entry["current_est"] += rec.current_expected_revenue
        entry["optimized_est"] += rec.expected_revenue

    category_breakdown = [
        {
            "category": row.category,
            "historical_revenue": round(float(row.hist_revenue), 2),
            "historical_units": int(row.hist_units),
            "current_estimated_revenue": round(cat_opt.get(row.category, {}).get("current_est", 0.0), 2),
            "optimized_estimated_revenue": round(cat_opt.get(row.category, {}).get("optimized_est", 0.0), 2),
        }
        for row in cat_hist
    ]

    # Monthly historical revenue trend
    all_sales = db.query(SalesHistory.sale_date, SalesHistory.revenue, SalesHistory.units_sold).all()
    monthly_map: Dict[str, Dict[str, float]] = {}
    for s_dt, rev, units in all_sales:
        ym = s_dt.strftime("%Y-%m")
        m = monthly_map.setdefault(ym, {"month": ym, "revenue": 0.0, "units_sold": 0})
        m["revenue"] += float(rev)
        m["units_sold"] += int(units)
    revenue_trends = [
        {"month": k, "revenue": round(v["revenue"], 2), "units_sold": v["units_sold"]}
        for k, v in sorted(monthly_map.items())
    ]

    # Top products by optimized revenue
    top_products = sorted(
        [
            {
                "product_id": p.product_id,
                "name": p.name,
                "category": p.category,
                "current_price": p.current_price,
                "recommended_price": r.recommended_price,
                "current_expected_revenue": round(r.current_expected_revenue, 2),
                "expected_revenue": round(r.expected_revenue, 2),
                "revenue_lift_pct": round(r.revenue_lift_pct, 2),
            }
            for r, p in latest_recs
        ],
        key=lambda x: x["expected_revenue"],
        reverse=True,
    )[:15]

    return {
        "kpis": {
            "total_products": int(total_products),
            "average_product_price": round(float(avg_price), 2),
            "estimated_current_revenue": round(float(est_current_rev), 2),
            "estimated_optimized_revenue": round(float(est_optimized_rev), 2),
            "estimated_revenue_lift_pct": round(
                ((est_optimized_rev - est_current_rev) / max(est_current_rev, 0.01)) * 100.0,
                2,
            ),
            "historical_total_revenue": round(float(total_hist_revenue), 2),
            "total_units_sold": int(total_units_sold),
            "average_demand": round(float(avg_demand), 2),
            "products_requiring_review": int(products_needing_review),
            "flash_sale_alerts": int(active_alerts),
        },
        "category_breakdown": category_breakdown,
        "revenue_trends": revenue_trends,
        "top_products_revenue": top_products,
        "model_evaluation": REGISTRY.metadata,
    }


@router.get("/model-metrics", tags=["Pricing & ML"])
def model_metrics():
    """Return actual model evaluation scores (MAE, RMSE, R2) and elasticity summary."""
    REGISTRY.load()
    return REGISTRY.metadata


@router.post("/simulate/tick", tags=["Real-Time Simulation"])
def trigger_realtime_tick(db: Session = Depends(get_db)):
    """Run one real-time cycle: competitor prices, flash sale detection, and price recommendations."""
    result = run_realtime_refresh_cycle(db)
    db.commit()
    return result


@router.post("/simulate/flash-sale", tags=["Real-Time Simulation"])
def trigger_flash_sale_demo(req: FlashSaleSimulateRequest, db: Session = Depends(get_db)):
    """Inject a simulated burst of order events and run 5-min/1-min flash sale detection."""
    try:
        res = simulate_order_burst(db, req.product_id, total_units=req.burst_units)
        db.commit()
        return res
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
