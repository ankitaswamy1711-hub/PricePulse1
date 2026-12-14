"""Dynamic Price Optimization Engine combining ML models, demand forecasting, elasticity, and business rules."""

import json
from dataclasses import dataclass
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from src.config import MAX_PRICE_CHANGE_PCT, MODELS_DIR
from src.feature_engineering.features import DEMAND_FEATURE_COLS, PRICE_FEATURE_COLS


@dataclass
class OptimizationInput:
    product_id: str
    category: str
    customer_segment: str
    base_price: float
    current_price: float
    min_price: float
    max_price: float
    competitor_price: float
    current_inventory: int
    max_stock: int
    historical_demand: float
    previous_sales: float
    demand_ema: float
    seasonal_demand: float
    elasticity: float
    day_of_week: int
    hour_of_day: int
    month: int
    lag_price_1: Optional[float] = None
    max_price_change_pct: float = MAX_PRICE_CHANGE_PCT


class PricingModelRegistry:
    """Lazy-loading cache for trained PricePulse ML models and encoders."""

    def __init__(self) -> None:
        self._loaded = False
        self.rf_price = None
        self.xgb_price = None
        self.demand_model = None
        self.encoders: Dict = {}
        self.metadata: Dict = {}
        self.elasticity_map: Dict = {}

    def load(self, force: bool = False) -> None:
        if self._loaded and not force:
            return
        self.rf_price = joblib.load(MODELS_DIR / "rf_price_model.joblib")
        self.xgb_price = joblib.load(MODELS_DIR / "xgb_price_model.joblib")
        self.demand_model = joblib.load(MODELS_DIR / "demand_model.joblib")
        self.encoders = joblib.load(MODELS_DIR / "feature_encoders.joblib")
        with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        with open(MODELS_DIR / "elasticity_map.json", "r", encoding="utf-8") as f:
            self.elasticity_map = json.load(f).get("products", {})
        self._loaded = True


REGISTRY = PricingModelRegistry()


def _safe_encode(encoder, value: str, default_idx: int = 0) -> int:
    classes = list(encoder.classes_)
    if value in classes:
        return int(encoder.transform([value])[0])
    return default_idx


def predict_ml_prices(inp: OptimizationInput) -> Dict[str, float]:
    """Predict prices using Random Forest and XGBoost models."""
    REGISTRY.load()
    enc = REGISTRY.encoders

    lag_p = inp.lag_price_1 if inp.lag_price_1 is not None else inp.current_price
    discount_pct = float(np.clip(((inp.base_price - lag_p) / max(inp.base_price, 0.01)) * 100.0, -50.0, 50.0))
    stock_avail = float(np.clip(inp.current_inventory / max(inp.max_stock, 1), 0.0, 1.0))

    row = {
        "product_id_enc": _safe_encode(enc["le_pid"], inp.product_id),
        "category_enc": _safe_encode(enc["le_cat"], inp.category),
        "segment_enc": _safe_encode(enc["le_seg"], inp.customer_segment),
        "base_price": inp.base_price,
        "competitor_price": inp.competitor_price,
        "historical_demand": inp.historical_demand,
        "previous_sales": inp.previous_sales,
        "demand_ema": inp.demand_ema,
        "current_inventory": inp.current_inventory,
        "stock_availability": stock_avail,
        "seasonal_demand": inp.seasonal_demand,
        "day_of_week": inp.day_of_week,
        "hour_of_day": inp.hour_of_day,
        "month": inp.month,
        "is_weekend": int(inp.day_of_week >= 5),
        "lag_price_1": lag_p,
        "discount_percentage": discount_pct,
    }
    X_df = pd.DataFrame([row])[PRICE_FEATURE_COLS]
    rf_pred = float(REGISTRY.rf_price.predict(X_df)[0])
    xgb_pred = float(REGISTRY.xgb_price.predict(X_df)[0])

    best_name = REGISTRY.metadata.get("price_prediction_models", {}).get("selected_best_model", "xgboost")
    selected = xgb_pred if best_name == "xgboost" else rf_pred

    return {
        "rf_predicted_price": round(max(0.10, rf_pred), 2),
        "xgb_predicted_price": round(max(0.10, xgb_pred), 2),
        "selected_model": best_name,
        "ml_anchor_price": round(max(0.10, selected), 2),
    }


def predict_demand_batch(inp: OptimizationInput, candidate_prices: np.ndarray) -> np.ndarray:
    """Predict expected units sold for a vector of candidate prices in one batched ML call."""
    REGISTRY.load()
    enc = REGISTRY.encoders
    stock_avail = float(np.clip(inp.current_inventory / max(inp.max_stock, 1), 0.0, 1.0))

    pid_enc = _safe_encode(enc["le_pid"], inp.product_id)
    cat_enc = _safe_encode(enc["le_cat"], inp.category)
    seg_enc = _safe_encode(enc["le_seg"], inp.customer_segment)
    is_wknd = int(inp.day_of_week >= 5)

    rows = []
    for p in candidate_prices:
        p_val = float(p)
        rows.append(
            {
                "product_id_enc": pid_enc,
                "category_enc": cat_enc,
                "segment_enc": seg_enc,
                "base_price": inp.base_price,
                "offer_price": p_val,
                "price_to_base_ratio": float(np.clip(p_val / max(inp.base_price, 0.01), 0.3, 3.0)),
                "price_to_comp_ratio": float(np.clip(p_val / max(inp.competitor_price, 0.01), 0.3, 3.0)),
                "competitor_price": inp.competitor_price,
                "historical_demand": inp.historical_demand,
                "previous_sales": inp.previous_sales,
                "demand_ema": inp.demand_ema,
                "current_inventory": inp.current_inventory,
                "stock_availability": stock_avail,
                "seasonal_demand": inp.seasonal_demand,
                "day_of_week": inp.day_of_week,
                "hour_of_day": inp.hour_of_day,
                "month": inp.month,
                "is_weekend": is_wknd,
            }
        )
    X_df = pd.DataFrame(rows)[DEMAND_FEATURE_COLS]
    preds = np.maximum(0.5, REGISTRY.demand_model.predict(X_df))
    return preds


def predict_demand_at_price(inp: OptimizationInput, candidate_price: float) -> float:
    """Predict expected units sold at a specific candidate price using Demand ML model."""
    return float(predict_demand_batch(inp, np.array([candidate_price]))[0])


def optimize_product_price(inp: OptimizationInput) -> Dict:
    """Find the revenue-maximizing price respecting constraints, elasticity, inventory, and satisfaction."""
    ml_prices = predict_ml_prices(inp)
    ml_anchor = ml_prices["ml_anchor_price"]

    stock_avail = float(np.clip(inp.current_inventory / max(inp.max_stock, 1), 0.0, 1.0))

    # Enforce strict business bounds + max single-step change limit
    step_min = inp.current_price * (1.0 - inp.max_price_change_pct)
    step_max = inp.current_price * (1.0 + inp.max_price_change_pct)
    lower_bound = round(max(inp.min_price, step_min), 2)
    upper_bound = round(min(inp.max_price, step_max), 2)
    if lower_bound > upper_bound:
        lower_bound = upper_bound = round(np.clip(inp.current_price, inp.min_price, inp.max_price), 2)

    candidates = np.linspace(lower_bound, upper_bound, 41)
    candidates = np.unique(np.round(np.append(candidates, [inp.current_price, np.clip(ml_anchor, lower_bound, upper_bound)]), 2))

    # Batched ML demand evaluation across current price and all candidates
    all_prices = np.append([inp.current_price], candidates)
    all_ml_demands = predict_demand_batch(inp, all_prices)
    base_ml_demand = float(all_ml_demands[0])
    candidate_ml_demands = all_ml_demands[1:]

    elasticity = float(np.clip(inp.elasticity, -2.2, -0.35))
    curve: List[Dict] = []
    best_candidate = None
    best_score = -1e12

    for p, ml_point_demand in zip(candidates, candidate_ml_demands):
        p = float(p)
        ml_point_demand = float(np.clip(ml_point_demand, base_ml_demand * 0.65, base_ml_demand * 1.45))
        # Smooth elasticity demand response anchored on ML demand forecast
        elastic_demand = base_ml_demand * ((p / max(inp.current_price, 0.01)) ** elasticity)

        # Competitor cross-price effect: pricing far above competitor dampens conversion
        comp_ratio = p / max(inp.competitor_price, 0.01)
        comp_factor = float(np.exp(-0.45 * max(0.0, comp_ratio - 1.02)))

        # Blend ML demand sensitivity (damped to prevent discrete tree-step wholesale jumps) with smooth elasticity curve
        blended_demand = max(0.2, (0.88 * elastic_demand * comp_factor) + (0.12 * ml_point_demand))
        sellable_units = min(blended_demand, float(max(inp.current_inventory, 0)))
        expected_rev = p * sellable_units

        # Guardrail 1: Customer satisfaction penalty if gouging >12% above competitor
        gouge_excess = max(0.0, comp_ratio - 1.12)
        satisfaction_penalty = expected_rev * (1.8 * gouge_excess)

        # Guardrail 2: Stockout risk penalty when inventory is low (<25%) and demand exceeds 60% of stock
        stock_penalty = 0.0
        if stock_avail < 0.25 and blended_demand > inp.current_inventory * 0.60:
            stock_penalty = expected_rev * 0.15 * (1.0 - stock_avail)

        # Guardrail 3: Gentle anchor toward ML predicted market price
        anchor_penalty = 0.02 * abs(p - ml_anchor) * base_ml_demand

        objective_score = expected_rev - satisfaction_penalty - stock_penalty - anchor_penalty

        point = {
            "price": round(p, 2),
            "predicted_demand": round(blended_demand, 2),
            "sellable_units": round(sellable_units, 2),
            "expected_revenue": round(expected_rev, 2),
            "objective_score": round(objective_score, 2),
        }
        curve.append(point)
        if objective_score > best_score:
            best_score = objective_score
            best_candidate = point

    # Baseline revenue at current price from the same model for fair comparison
    current_point = min(curve, key=lambda c: abs(c["price"] - inp.current_price))
    rec_price = best_candidate["price"]
    rec_demand = best_candidate["predicted_demand"]
    rec_rev = best_candidate["expected_revenue"]
    cur_rev = max(current_point["expected_revenue"], 0.01)
    lift_pct = ((rec_rev - cur_rev) / cur_rev) * 100.0

    # Build human-readable explanation
    reasons = []
    if rec_price > inp.current_price * 1.01:
        reasons.append(f"Recommended a +{((rec_price - inp.current_price) / inp.current_price) * 100:.1f}% price increase")
    elif rec_price < inp.current_price * 0.99:
        reasons.append(f"Recommended a {((rec_price - inp.current_price) / inp.current_price) * 100:.1f}% competitive price reduction")
    else:
        reasons.append("Current price is already near optimal revenue equilibrium")

    if stock_avail < 0.25:
        reasons.append(f"low inventory ({inp.current_inventory} units, {stock_avail*100:.0f}% stock) favors margin protection to prevent stockout")
    elif stock_avail > 0.80:
        reasons.append(f"abundant inventory ({inp.current_inventory} units, {stock_avail*100:.0f}% stock) supports volume-oriented pricing")
    else:
        reasons.append(f"healthy inventory ({inp.current_inventory} units)")

    comp_diff_pct = ((inp.current_price - inp.competitor_price) / max(inp.competitor_price, 0.01)) * 100.0
    if comp_diff_pct > 5:
        reasons.append(f"currently priced {comp_diff_pct:.1f}% above simulated competitor (${inp.competitor_price:.2f})")
    elif comp_diff_pct < -5:
        reasons.append(f"currently priced {abs(comp_diff_pct):.1f}% below simulated competitor (${inp.competitor_price:.2f}), leaving margin upside")
    else:
        reasons.append(f"closely aligned with competitor (${inp.competitor_price:.2f})")

    if inp.seasonal_demand >= 1.12:
        reasons.append(f"strong seasonal demand index ({inp.seasonal_demand:.2f}x)")
    elif inp.seasonal_demand <= 0.88:
        reasons.append(f"softer seasonal demand index ({inp.seasonal_demand:.2f}x)")

    reasons.append(
        f"price elasticity ε={elasticity:.2f}; bounded within [${lower_bound:.2f}, ${upper_bound:.2f}] (±{inp.max_price_change_pct*100:.0f}% guardrail)"
    )
    explanation = "; ".join(reasons) + "."

    return {
        "product_id": inp.product_id,
        "current_price": round(inp.current_price, 2),
        "rf_predicted_price": ml_prices["rf_predicted_price"],
        "xgb_predicted_price": ml_prices["xgb_predicted_price"],
        "ml_anchor_price": ml_anchor,
        "recommended_price": round(rec_price, 2),
        "competitor_price": round(inp.competitor_price, 2),
        "predicted_demand": round(rec_demand, 2),
        "current_predicted_demand": round(current_point["predicted_demand"], 2),
        "expected_revenue": round(rec_rev, 2),
        "current_expected_revenue": round(cur_rev, 2),
        "revenue_lift_pct": round(lift_pct, 2),
        "price_difference": round(rec_price - inp.current_price, 2),
        "price_difference_pct": round(((rec_price - inp.current_price) / max(inp.current_price, 0.01)) * 100.0, 2),
        "bounds_applied": {"min_allowed": lower_bound, "max_allowed": upper_bound},
        "explanation": explanation,
        "price_revenue_curve": curve,
    }
