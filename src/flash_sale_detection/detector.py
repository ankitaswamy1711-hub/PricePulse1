"""Flash sale detection using pure-Python sliding-window aggregation (5-min window, 1-min slide)."""

from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
from sqlalchemy.orm import Session

from src.config import (
    FLASH_MIN_UNITS_THRESHOLD,
    FLASH_SLIDE_MINUTES,
    FLASH_SPIKE_MULTIPLIER,
    FLASH_WINDOW_MINUTES,
    MAX_PRICE_CHANGE_PCT,
)
from src.database.models import Alert, Inventory, OrderEvent, Product


def compute_sliding_windows(
    events: List[OrderEvent],
    window_minutes: int = FLASH_WINDOW_MINUTES,
    slide_minutes: int = FLASH_SLIDE_MINUTES,
    horizon_minutes: int = 30,
    reference_time: Optional[datetime] = None,
) -> List[Dict]:
    """Aggregate order events into sliding time windows (default: 5-min window, 1-min slide)."""
    now = reference_time or datetime.now(timezone.utc).replace(tzinfo=None)
    start_horizon = now - timedelta(minutes=horizon_minutes)

    windows: List[Dict] = []
    cursor = start_horizon + timedelta(minutes=window_minutes)
    while cursor <= now + timedelta(seconds=1):
        w_start = cursor - timedelta(minutes=window_minutes)
        w_end = cursor
        total_units = sum(
            ev.units for ev in events if w_start <= ev.event_time <= w_end
        )
        order_count = sum(
            1 for ev in events if w_start <= ev.event_time <= w_end
        )
        windows.append(
            {
                "window_start": w_start,
                "window_end": w_end,
                "units": int(total_units),
                "order_count": int(order_count),
            }
        )
        cursor += timedelta(minutes=slide_minutes)

    return windows


def detect_flash_sales(
    session: Session,
    spike_multiplier: float = FLASH_SPIKE_MULTIPLIER,
    min_units_threshold: int = FLASH_MIN_UNITS_THRESHOLD,
    reference_time: Optional[datetime] = None,
) -> List[Dict]:
    """Scan recent order events using 5-min / 1-min sliding windows and emit bounded alerts."""
    now = reference_time or datetime.now(timezone.utc).replace(tzinfo=None)
    lookback_start = now - timedelta(minutes=35)

    recent_events = (
        session.query(OrderEvent)
        .filter(OrderEvent.event_time >= lookback_start)
        .all()
    )
    if not recent_events:
        return []

    events_by_pid: Dict[str, List[OrderEvent]] = {}
    for ev in recent_events:
        events_by_pid.setdefault(ev.product_id, []).append(ev)

    products = {
        p.product_id: p
        for p in session.query(Product).filter(Product.product_id.in_(list(events_by_pid.keys()))).all()
    }
    inventories = {
        inv.product_id: inv
        for inv in session.query(Inventory).filter(Inventory.product_id.in_(list(events_by_pid.keys()))).all()
    }

    triggered: List[Dict] = []
    for pid, ev_list in events_by_pid.items():
        prod = products.get(pid)
        if not prod:
            continue

        windows = compute_sliding_windows(
            ev_list,
            window_minutes=FLASH_WINDOW_MINUTES,
            slide_minutes=FLASH_SLIDE_MINUTES,
            horizon_minutes=30,
            reference_time=now,
        )
        if not windows:
            continue

        latest_window = windows[-1]
        peak_window = max(windows, key=lambda w: w["units"])
        active_window = latest_window if latest_window["units"] >= peak_window["units"] * 0.8 else peak_window

        # Baseline 5-minute demand scaled from avg hourly/daily demand
        baseline_5m = max(2.0, round(prod.avg_daily_demand / 12.0, 2))
        threshold = max(float(min_units_threshold), baseline_5m * spike_multiplier)

        if active_window["units"] >= threshold:
            spike_ratio = round(active_window["units"] / max(baseline_5m, 0.1), 2)
            severity = "CRITICAL" if spike_ratio >= 5.0 else "HIGH"

            # Bounded emergency price adjustment within constraints (max +10% or MAX_PRICE_CHANGE_PCT)
            inv = inventories.get(pid)
            stock_ratio = (inv.current_stock / max(inv.max_stock, 1)) if inv else 0.5
            bump_pct = min(0.10 if stock_ratio < 0.35 else 0.06, MAX_PRICE_CHANGE_PCT)
            emergency_price = round(
                float(min(prod.max_price, max(prod.min_price, prod.current_price * (1.0 + bump_pct)))),
                2,
            )

            # Avoid duplicate active alert within 5 minutes for same product
            recent_alert = (
                session.query(Alert)
                .filter(
                    Alert.product_id == pid,
                    Alert.is_active == True,
                    Alert.created_at >= now - timedelta(minutes=5),
                )
                .first()
            )
            msg = (
                f"Flash sale demand spike on {prod.name} ({pid}): "
                f"{active_window['units']} units in 5-min window vs {baseline_5m:.1f} baseline "
                f"({spike_ratio:.1f}x). Recommended bounded price: ${emergency_price:.2f}."
            )
            if recent_alert:
                recent_alert.window_units = active_window["units"]
                recent_alert.spike_ratio = spike_ratio
                recent_alert.recommended_price = emergency_price
                recent_alert.severity = severity
                recent_alert.message = msg
                recent_alert.window_end = active_window["window_end"]
            else:
                alert = Alert(
                    product_id=pid,
                    alert_type="FLASH_SALE_SPIKE",
                    severity=severity,
                    window_start=active_window["window_start"],
                    window_end=active_window["window_end"],
                    window_units=active_window["units"],
                    baseline_units=baseline_5m,
                    spike_ratio=spike_ratio,
                    recommended_price=emergency_price,
                    message=msg,
                    is_active=True,
                    created_at=now,
                )
                session.add(alert)

            triggered.append(
                {
                    "product_id": pid,
                    "product_name": prod.name,
                    "severity": severity,
                    "window_units": active_window["units"],
                    "baseline_units": baseline_5m,
                    "spike_ratio": spike_ratio,
                    "current_price": prod.current_price,
                    "recommended_price": emergency_price,
                    "message": msg,
                }
            )

    session.flush()
    return triggered


def simulate_order_burst(
    session: Session,
    product_id: str,
    total_units: int = 36,
    seed: int = 42,
) -> Dict:
    """Inject simulated order events over the last 5 minutes and run flash sale detection."""
    prod = session.query(Product).filter(Product.product_id == product_id).first()
    if not prod:
        raise ValueError(f"Unknown product_id: {product_id}")

    rng = np.random.default_rng(seed + int(datetime.now().timestamp()) % 1000)
    now = datetime.now(timezone.utc).replace(tzinfo=None)

    n_orders = 6
    splits = rng.multinomial(total_units, [1.0 / n_orders] * n_orders)
    for i, units in enumerate(splits):
        if units <= 0:
            continue
        event_ts = now - timedelta(seconds=int(i * 45))
        session.add(
            OrderEvent(
                product_id=product_id,
                units=int(units),
                unit_price=prod.current_price,
                event_time=event_ts,
                is_simulated=True,
            )
        )

    session.flush()
    alerts = detect_flash_sales(session, reference_time=now)
    return {
        "product_id": product_id,
        "injected_units": int(total_units),
        "alerts_triggered": alerts,
    }
