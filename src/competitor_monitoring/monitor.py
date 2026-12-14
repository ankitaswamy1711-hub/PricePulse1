"""Competitor price monitoring module (REST API optional + clearly labeled simulation)."""

import os
from datetime import datetime, timezone
from typing import Dict, List, Optional

import httpx
import numpy as np
from sqlalchemy import desc
from sqlalchemy.orm import Session

from src.database.models import CompetitorPrice, Product

COMPETITOR_NAMES = ["ShopSphere", "ValueMart", "QuickCart"]


def classify_positioning(pct_diff: float) -> str:
    """Classify our price relative to competitor price."""
    if pct_diff < -3.0:
        return "Undercutting (Discounted)"
    if pct_diff > 3.0:
        return "Premium Priced"
    return "Competitive Parity"


def fetch_external_competitor_price(stock_code: str) -> Optional[float]:
    """Fetch live competitor price if COMPETITOR_API_URL is configured; returns None otherwise."""
    api_url = os.environ.get("COMPETITOR_API_URL", "").strip()
    if not api_url:
        return None
    try:
        resp = httpx.get(f"{api_url.rstrip('/')}/price/{stock_code}", timeout=3.0)
        if resp.status_code == 200:
            payload = resp.json()
            if "price" in payload:
                return float(payload["price"])
    except Exception:
        return None
    return None


def update_competitor_prices(
    session: Session,
    product_ids: Optional[List[str]] = None,
    seed: Optional[int] = None,
) -> List[Dict]:
    """Refresh competitor prices for products and persist observations to SQLite.

    Uses an external REST API if COMPETITOR_API_URL is configured; otherwise runs
    a clearly labeled competitor price simulation (source='simulated').
    """
    rng = np.random.default_rng(seed)
    query = session.query(Product)
    if product_ids:
        query = query.filter(Product.product_id.in_(product_ids))
    products = query.all()

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    updates: List[Dict] = []

    for prod in products:
        latest_prev = (
            session.query(CompetitorPrice)
            .filter(CompetitorPrice.product_id == prod.product_id)
            .order_by(desc(CompetitorPrice.recorded_at), desc(CompetitorPrice.id))
            .first()
        )
        prev_comp_price = latest_prev.competitor_price if latest_prev else prod.base_price

        ext_price = fetch_external_competitor_price(prod.stock_code)
        if ext_price is not None:
            new_comp_price = round(max(0.10, ext_price), 2)
            source = "external_api"
            comp_name = "ExternalFeed"
        else:
            # Mean-reverting stochastic step around base_price
            reversion = 0.25 * (prod.base_price - prev_comp_price)
            shock = float(rng.normal(0.0, max(0.02, prod.base_price * 0.025)))
            raw_new = prev_comp_price + reversion + shock
            new_comp_price = round(
                float(np.clip(raw_new, prod.min_price * 0.90, prod.max_price * 1.10)),
                2,
            )
            source = "simulated"
            comp_name = COMPETITOR_NAMES[hash(prod.product_id) % len(COMPETITOR_NAMES)]

        price_diff = round(prod.current_price - new_comp_price, 2)
        pct_diff = round(((prod.current_price - new_comp_price) / max(new_comp_price, 0.01)) * 100.0, 2)
        change_from_prev = round(new_comp_price - prev_comp_price, 2)

        row = CompetitorPrice(
            product_id=prod.product_id,
            competitor_name=comp_name,
            competitor_price=new_comp_price,
            our_price=prod.current_price,
            price_diff=price_diff,
            pct_diff=pct_diff,
            change_from_prev=change_from_prev,
            source=source,
            recorded_at=now,
        )
        session.add(row)
        updates.append(
            {
                "product_id": prod.product_id,
                "competitor_name": comp_name,
                "competitor_price": new_comp_price,
                "our_price": prod.current_price,
                "price_diff": price_diff,
                "pct_diff": pct_diff,
                "change_from_prev": change_from_prev,
                "positioning": classify_positioning(pct_diff),
                "source": source,
                "recorded_at": now.isoformat(),
            }
        )

    session.flush()
    return updates
