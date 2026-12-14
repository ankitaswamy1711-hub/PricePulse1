# PricePulse Dataset Documentation

## 1. Primary Real-World Dataset
- **Name:** UCI Machine Learning Repository — Online Retail Dataset (ID: 352)
- **URL:** https://archive.ics.uci.edu/dataset/352/online+retail
- **Direct Archive:** https://archive.ics.uci.edu/static/public/352/online+retail.zip
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Raw File:** `data/raw/Online Retail.xlsx` (541,909 transactions from 2010-12-01 to 2011-12-09)
- **Download Instructions:**
  Run from the `PricePulse` directory:
  ```bash
  python -m src.data_collection.download_dataset
  ```

## 2. Clear Separation: Real vs. Derived vs. Simulated Data

| Field / Signal | Origin Type | Details |
|---|---|---|
| `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `Country` | **Real Data** | Directly from UCI Online Retail transactions |
| `Product Category` | **Derived (Deterministic)** | Mapped from real `Description` keywords into 7 retail categories |
| `Base Price` | **Derived (Train-Only)** | Median historical `UnitPrice` per product computed strictly on the training split |
| `Historical Demand`, `Previous Sales`, `Demand EMA` | **Derived (Lagged)** | Strictly shifted (`shift(1)`) historical `units_sold` aggregations (zero leakage) |
| `Seasonal Demand` | **Derived (Train-Only)** | Category-by-month demand index normalized from the training split |
| `Day of Week`, `Hour of Day`, `Month`, `Is Weekend` | **Real Time Features** | Extracted directly from `InvoiceDate` |
| `Customer Segment` | **Derived (Privacy-Conscious)** | Aggregated order-tier label (`Wholesale Bulk`, `Repeat Loyal`, `Standard Retail`, `Guest Checkout`). Raw `CustomerID` PII is never persisted downstream. |
| `Competitor Price` | **Simulated Supporting Data** | UCI Online Retail has no external competitor prices. Simulated via exogenous AR(1) market dynamics around product `base_price` (never uses target `unit_price`). Clearly flagged with `source="simulated"`. |
| `Current Inventory` & `Stock Availability` | **Simulated Supporting Data** | UCI Online Retail has no warehouse stock snapshots. Simulated pre-sale stock trajectories depleted by real transaction quantities with automatic reorder replenishment (`is_simulated=True`). |
| `Order Events` (Live Flash Sale Demo) | **Simulated Stream Events** | Used to test the 5-minute / 1-minute sliding-window flash sale detector locally without Kafka/Flink. |

## 3. Preprocessing Pipeline
Run:
```bash
python -m src.preprocessing.pipeline
python -m src.feature_engineering.features
```
Outputs are stored in `data/processed/`:
- `cleaned_transactions.csv`: Valid, deduplicated, outlier-filtered transactions for the top 100 active products.
- `product_panel.csv`: Aggregated product-hour panel preserving real hourly & daily patterns.
- `featured_dataset.csv`, `train_dataset.csv`, `test_dataset.csv`: Chronological 80/20 split with leak-free features.
