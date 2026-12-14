"""Price elasticity estimation using log-log regression with category shrinkage."""

import json
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.config import MODELS_DIR


def _fit_log_log_elasticity(df_sub: pd.DataFrame) -> float:
    """Estimate elasticity via Ridge log-log regression controlling for demand & seasonality."""
    if len(df_sub) < 15 or df_sub["unit_price"].nunique() < 2:
        return np.nan

    price_ratio = np.clip(df_sub["unit_price"] / np.maximum(df_sub["base_price"], 0.01), 0.25, 4.0)
    log_p = np.log(price_ratio)
    if np.std(log_p) < 1e-4:
        return np.nan

    X = np.column_stack([
        log_p,
        np.log1p(np.maximum(df_sub["historical_demand"].values, 0.0)),
        np.log(np.maximum(df_sub["seasonal_demand"].values, 0.1)),
        df_sub["is_weekend"].values,
    ])
    y = np.log1p(np.maximum(df_sub["units_sold"].values, 0.0))

    model = Ridge(alpha=1.0, fit_intercept=True)
    model.fit(X, y)
    return float(model.coef_[0])


def estimate_elasticities(train_df: pd.DataFrame) -> Dict[str, Dict]:
    """Estimate product-level and category-level price elasticities from training data only.

    Returns a dictionary keyed by product_id with raw_estimate, category_estimate,
    and shrunk_elasticity (bounded within [-3.5, -0.25] for stable optimization).
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    category_elasticities: Dict[str, float] = {}
    for cat, grp in train_df.groupby("category"):
        raw_cat = _fit_log_log_elasticity(grp)
        if np.isnan(raw_cat) or raw_cat >= -0.05:
            # Fallback to sensible retail category prior if data lacks price variance
            category_elasticities[cat] = -1.15
        else:
            category_elasticities[cat] = float(np.clip(raw_cat, -3.0, -0.35))

    elasticity_map: Dict[str, Dict] = {}
    for pid, grp in train_df.groupby("product_id"):
        cat = str(grp["category"].iloc[0])
        cat_e = category_elasticities.get(cat, -1.15)
        raw_p = _fit_log_log_elasticity(grp)

        n_obs = len(grp)
        weight = min(1.0, n_obs / 120.0) * 0.65

        if np.isnan(raw_p):
            shrunk = cat_e
            method = "category_prior"
        elif raw_p >= -0.05:
            # Non-negative observed coefficient (e.g. wholesale/seasonality confound): blend toward negative prior
            shrunk = 0.85 * cat_e + 0.15 * float(np.clip(raw_p, -0.5, -0.25))
            method = "shrinkage_adjusted"
        else:
            shrunk = weight * float(np.clip(raw_p, -3.5, -0.25)) + (1.0 - weight) * cat_e
            method = "bayesian_shrinkage"

        shrunk = round(float(np.clip(shrunk, -3.5, -0.25)), 4)
        elasticity_map[pid] = {
            "product_id": pid,
            "category": cat,
            "raw_log_log_coeff": None if np.isnan(raw_p) else round(float(raw_p), 4),
            "category_elasticity": round(float(cat_e), 4),
            "elasticity": shrunk,
            "method": method,
            "train_observations": int(n_obs),
        }

    out_path = MODELS_DIR / "elasticity_map.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "category_elasticities": {k: round(v, 4) for k, v in category_elasticities.items()},
                "products": elasticity_map,
            },
            f,
            indent=2,
        )

    return elasticity_map
