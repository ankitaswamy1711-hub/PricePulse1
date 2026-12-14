"""SQLAlchemy ORM models for PricePulse SQLite database."""

from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


def utc_now() -> datetime:
    """Return naive UTC datetime for SQLite compatibility."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Product(Base):
    __tablename__ = "products"

    product_id = Column(String(32), primary_key=True, index=True)
    stock_code = Column(String(32), unique=True, nullable=False, index=True)
    name = Column(String(255), nullable=False)
    category = Column(String(64), nullable=False, index=True)
    base_price = Column(Float, nullable=False)
    current_price = Column(Float, nullable=False)
    min_price = Column(Float, nullable=False)
    max_price = Column(Float, nullable=False)
    elasticity = Column(Float, nullable=False, default=-1.2)
    avg_daily_demand = Column(Float, nullable=False, default=5.0)
    customer_segment = Column(String(64), nullable=False, default="Standard Retail")
    data_origin = Column(String(64), nullable=False, default="UCI Online Retail + Derived")
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now)

    inventory = relationship("Inventory", back_populates="product", uselist=False, cascade="all, delete-orphan")


class Inventory(Base):
    __tablename__ = "inventory"

    product_id = Column(String(32), ForeignKey("products.product_id"), primary_key=True)
    current_stock = Column(Integer, nullable=False)
    reorder_level = Column(Integer, nullable=False, default=25)
    max_stock = Column(Integer, nullable=False, default=300)
    stock_status = Column(String(32), nullable=False, default="Healthy")
    is_simulated = Column(Boolean, nullable=False, default=True)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now)

    product = relationship("Product", back_populates="inventory")


class SalesHistory(Base):
    __tablename__ = "sales_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(String(32), ForeignKey("products.product_id"), nullable=False, index=True)
    sale_date = Column(DateTime, nullable=False, index=True)
    units_sold = Column(Integer, nullable=False)
    unit_price = Column(Float, nullable=False)
    revenue = Column(Float, nullable=False)
    seasonal_index = Column(Float, nullable=False, default=1.0)
    customer_segment = Column(String(64), nullable=False, default="Standard Retail")
    is_simulated = Column(Boolean, nullable=False, default=False)


class CompetitorPrice(Base):
    __tablename__ = "competitor_prices"

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(String(32), ForeignKey("products.product_id"), nullable=False, index=True)
    competitor_name = Column(String(64), nullable=False)
    competitor_price = Column(Float, nullable=False)
    our_price = Column(Float, nullable=False)
    price_diff = Column(Float, nullable=False)
    pct_diff = Column(Float, nullable=False)
    change_from_prev = Column(Float, nullable=False, default=0.0)
    source = Column(String(64), nullable=False, default="simulated")
    recorded_at = Column(DateTime, default=utc_now, index=True)


class PriceRecommendation(Base):
    __tablename__ = "price_recommendations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(String(32), ForeignKey("products.product_id"), nullable=False, index=True)
    current_price = Column(Float, nullable=False)
    rf_predicted_price = Column(Float, nullable=False)
    xgb_predicted_price = Column(Float, nullable=False)
    recommended_price = Column(Float, nullable=False)
    competitor_price = Column(Float, nullable=False)
    predicted_demand = Column(Float, nullable=False)
    expected_revenue = Column(Float, nullable=False)
    current_expected_revenue = Column(Float, nullable=False)
    revenue_lift_pct = Column(Float, nullable=False)
    needs_review = Column(Boolean, nullable=False, default=False)
    explanation = Column(Text, nullable=False)
    status = Column(String(32), nullable=False, default="pending")
    created_at = Column(DateTime, default=utc_now, index=True)


class PriceHistory(Base):
    __tablename__ = "price_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(String(32), ForeignKey("products.product_id"), nullable=False, index=True)
    old_price = Column(Float, nullable=False)
    new_price = Column(Float, nullable=False)
    reason = Column(Text, nullable=False)
    source = Column(String(64), nullable=False, default="optimizer")
    changed_at = Column(DateTime, default=utc_now, index=True)


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(String(32), ForeignKey("products.product_id"), nullable=False, index=True)
    alert_type = Column(String(64), nullable=False, default="FLASH_SALE_SPIKE")
    severity = Column(String(32), nullable=False, default="HIGH")
    window_start = Column(DateTime, nullable=False)
    window_end = Column(DateTime, nullable=False)
    window_units = Column(Integer, nullable=False)
    baseline_units = Column(Float, nullable=False)
    spike_ratio = Column(Float, nullable=False)
    recommended_price = Column(Float, nullable=False)
    message = Column(Text, nullable=False)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, default=utc_now, index=True)


class OrderEvent(Base):
    __tablename__ = "order_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(String(32), ForeignKey("products.product_id"), nullable=False, index=True)
    units = Column(Integer, nullable=False)
    unit_price = Column(Float, nullable=False)
    event_time = Column(DateTime, default=utc_now, index=True)
    is_simulated = Column(Boolean, nullable=False, default=True)
