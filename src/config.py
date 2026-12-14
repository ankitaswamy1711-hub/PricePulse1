"""Central configuration for the PricePulse application."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
DB_PATH = BASE_DIR / "pricepulse.db"

UCI_ONLINE_RETAIL_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
UCI_EXCEL_FILENAME = "Online Retail.xlsx"

# Business constraints for dynamic pricing
DEFAULT_MIN_MARGIN_RATIO = 0.70  # Floor at 70% of base price (or min_price)
DEFAULT_MAX_PREMIUM_RATIO = 1.45  # Cap at 145% of base price (or max_price)
MAX_PRICE_CHANGE_PCT = 0.15  # Max +/- 15% single-step change from current price

# Flash sale sliding-window configuration
FLASH_WINDOW_MINUTES = 5
FLASH_SLIDE_MINUTES = 1
FLASH_SPIKE_MULTIPLIER = 2.5
FLASH_MIN_UNITS_THRESHOLD = 15

# Real-time background refresh interval (seconds)
DEFAULT_REFRESH_INTERVAL_SECONDS = 30
