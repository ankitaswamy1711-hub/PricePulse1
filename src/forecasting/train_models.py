"""Train and evaluate Random Forest, XGBoost, Demand Forecasting, and Price Elasticity models."""

import json
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from src.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from src.feature_engineering.features import DEMAND_FEATURE_COLS, PRICE_FEATURE_COLS
from src.forecasting.elasticity import estimate_elasticities


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and R2 metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }


def train_all_models() -> Dict:
    """Train price models, demand forecasting models, and price elasticity estimates."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train_dataset.csv", parse_dates=["timestamp"])
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test_dataset.csv", parse_dates=["timestamp"])

    X_train_p = train_df[PRICE_FEATURE_COLS]
    y_train_p = train_df["unit_price"].values
    X_test_p = test_df[PRICE_FEATURE_COLS]
    y_test_p = test_df["unit_price"].values

    # ------------------------------------------------------------------
    # Model 1: Random Forest Regressor (Price Prediction)
    # ------------------------------------------------------------------
    rf_price = RandomForestRegressor(
        n_estimators=180,
        max_depth=16,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    rf_price.fit(X_train_p, y_train_p)
    rf_price_preds = rf_price.predict(X_test_p)
    rf_price_metrics = evaluate_regression(y_test_p, rf_price_preds)

    # ------------------------------------------------------------------
    # Model 2: XGBoost Regressor (Price Prediction)
    # ------------------------------------------------------------------
    xgb_price = XGBRegressor(
        n_estimators=260,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.5,
        random_state=42,
        n_jobs=-1,
    )
    xgb_price.fit(X_train_p, y_train_p)
    xgb_price_preds = xgb_price.predict(X_test_p)
    xgb_price_metrics = evaluate_regression(y_test_p, xgb_price_preds)

    best_price_model_name = (
        "xgboost"
        if xgb_price_metrics["rmse"] <= rf_price_metrics["rmse"]
        else "random_forest"
    )

    # ------------------------------------------------------------------
    # Model 3: Demand Forecasting (RF vs XGBoost on units_sold)
    # ------------------------------------------------------------------
    X_train_d = train_df[DEMAND_FEATURE_COLS]
    y_train_d = train_df["units_sold"].values
    X_test_d = test_df[DEMAND_FEATURE_COLS]
    y_test_d = test_df["units_sold"].values

    rf_demand = RandomForestRegressor(
        n_estimators=160,
        max_depth=14,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1,
    )
    rf_demand.fit(X_train_d, y_train_d)
    rf_demand_preds = np.maximum(0.0, rf_demand.predict(X_test_d))
    rf_demand_metrics = evaluate_regression(y_test_d, rf_demand_preds)

    xgb_demand = XGBRegressor(
        n_estimators=240,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=-1,
    )
    xgb_demand.fit(X_train_d, y_train_d)
    xgb_demand_preds = np.maximum(0.0, xgb_demand.predict(X_test_d))
    xgb_demand_metrics = evaluate_regression(y_test_d, xgb_demand_preds)

    if xgb_demand_metrics["rmse"] <= rf_demand_metrics["rmse"]:
        best_demand_model = xgb_demand
        best_demand_name = "xgboost"
        best_demand_metrics = xgb_demand_metrics
    else:
        best_demand_model = rf_demand
        best_demand_name = "random_forest"
        best_demand_metrics = rf_demand_metrics

    # ------------------------------------------------------------------
    # Model 4: Price Elasticity Estimation
    # ------------------------------------------------------------------
    elasticity_map = estimate_elasticities(train_df)
    elasticity_values = [v["elasticity"] for v in elasticity_map.values()]

    # Feature importance summary from best price model
    price_model_obj = xgb_price if best_price_model_name == "xgboost" else rf_price
    importances = {
        feat: round(float(imp), 4)
        for feat, imp in sorted(
            zip(PRICE_FEATURE_COLS, price_model_obj.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    # Persist model artifacts
    joblib.dump(rf_price, MODELS_DIR / "rf_price_model.joblib")
    joblib.dump(xgb_price, MODELS_DIR / "xgb_price_model.joblib")
    joblib.dump(best_demand_model, MODELS_DIR / "demand_model.joblib")

    report = {
        "dataset_split": {
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "split_strategy": "Chronological 80/20 split (zero future leakage)",
        },
        "price_prediction_models": {
            "random_forest": rf_price_metrics,
            "xgboost": xgb_price_metrics,
            "selected_best_model": best_price_model_name,
            "top_feature_importances": importances,
        },
        "demand_forecasting_models": {
            "random_forest": rf_demand_metrics,
            "xgboost": xgb_demand_metrics,
            "selected_best_model": best_demand_name,
            "selected_metrics": best_demand_metrics,
        },
        "price_elasticity_summary": {
            "products_estimated": len(elasticity_map),
            "mean_elasticity": round(float(np.mean(elasticity_values)), 4),
            "min_elasticity": round(float(np.min(elasticity_values)), 4),
            "max_elasticity": round(float(np.max(elasticity_values)), 4),
        },
    }

    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(REPORTS_DIR / "model_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    results = train_all_models()
    print(json.dumps(results, indent=2))
