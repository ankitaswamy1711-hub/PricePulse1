"""Pydantic request and response schemas for the PricePulse FastAPI backend."""

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class PredictPriceRequest(BaseModel):
    product_id: str = Field(..., examples=["PROD-001"])
    competitor_price: Optional[float] = Field(None, gt=0)
    current_inventory: Optional[int] = Field(None, ge=0)
    historical_demand: Optional[float] = Field(None, ge=0)
    seasonal_demand: Optional[float] = Field(None, gt=0, le=3.0)
    day_of_week: Optional[int] = Field(None, ge=0, le=6)
    hour_of_day: Optional[int] = Field(None, ge=0, le=23)
    month: Optional[int] = Field(None, ge=1, le=12)


class PredictPriceResponse(BaseModel):
    product_id: str
    current_price: float
    rf_predicted_price: float
    xgb_predicted_price: float
    selected_model: str
    ml_anchor_price: float


class OptimizePriceRequest(BaseModel):
    product_id: str = Field(..., examples=["PROD-001"])
    competitor_price: Optional[float] = Field(None, gt=0)
    current_inventory: Optional[int] = Field(None, ge=0)
    historical_demand: Optional[float] = Field(None, ge=0)
    seasonal_demand: Optional[float] = Field(None, gt=0, le=3.0)
    max_price_change_pct: float = Field(0.15, ge=0.01, le=0.50)
    persist: bool = Field(False, description="Persist recommendation to database")


class CurvePoint(BaseModel):
    price: float
    predicted_demand: float
    sellable_units: float
    expected_revenue: float
    objective_score: float


class OptimizePriceResponse(BaseModel):
    product_id: str
    current_price: float
    rf_predicted_price: float
    xgb_predicted_price: float
    ml_anchor_price: float
    recommended_price: float
    competitor_price: float
    predicted_demand: float
    current_predicted_demand: float
    expected_revenue: float
    current_expected_revenue: float
    revenue_lift_pct: float
    price_difference: float
    price_difference_pct: float
    bounds_applied: Dict[str, float]
    explanation: str
    price_revenue_curve: List[CurvePoint]


class ApplyPriceRequest(BaseModel):
    new_price: Optional[float] = Field(None, gt=0)
    reason: Optional[str] = Field("Applied AI price recommendation from dashboard")


class FlashSaleSimulateRequest(BaseModel):
    product_id: str = Field(..., examples=["PROD-001"])
    burst_units: int = Field(35, ge=5, le=500)


class HealthResponse(BaseModel):
    status: str
    database_connected: bool
    models_loaded: bool
    total_products: int
    active_alerts: int
    timestamp: datetime
