# PricePulse — Adaptive Dynamic Pricing & Revenue Optimization Engine

## 1. Project Introduction
**PricePulse** is an end-to-end AI-powered dynamic pricing and revenue optimization engine designed for an online retail marketplace. It combines real historical e-commerce transaction data, machine learning price & demand modeling, log-log price elasticity estimation, competitor price monitoring, and sliding-window flash sale detection inside a local **FastAPI + SQLite + Streamlit** application.

## 2. Problem Statement
Online retailers face rapid shifts in demand, fluctuating inventory levels, seasonal buying patterns, and competitor price changes. Static manual pricing leaves revenue on the table during high-demand periods, erodes competitiveness when competitors discount, and risks stockouts or customer dissatisfaction when prices are adjusted without guardrails.

## 3. Objectives
- Dynamically recommend optimal prices for multi-product retail catalogs.
- Maximize expected revenue ($\text{Price} \times \text{Sellable Units}$) while preventing stockouts and avoiding sudden or unfair price spikes.
- Forecast product-level demand and estimate price elasticity of demand.
- Monitor competitor pricing and detect real-time flash sale demand spikes using a pure-Python sliding-window detector (5-minute window, 1-minute slide).
- Deliver an interactive **FastAPI** REST backend and **Streamlit + Plotly** Command Center dashboard that runs locally with zero mandatory cloud dependencies.

## 4. System Architecture

```mermaid
flowchart TB
    UCI["UCI Online Retail Dataset<br/>(data/raw/Online Retail.xlsx)"] --> PREP["Preprocessing & Leak-Free<br/>Feature Engineering"]
    PREP --> TRAIN["ML Training Pipeline<br/>(RF, XGBoost, Demand, Elasticity)"]
    TRAIN --> MODELS["Saved Artifacts<br/>(models/*.joblib & json)"]
    PREP --> DB[("SQLite Database<br/>pricepulse.db")]
    MODELS --> OPT["Dynamic Price Optimization Engine<br/>(Elasticity + Inventory + Guardrails)"]
    COMP["Competitor Price Monitor<br/>(External REST or Simulated)"] --> DB
    FLASH["Flash Sale Detector<br/>(5-min Window / 1-min Slide)"] --> DB
    DB --> API["FastAPI REST Backend<br/>(backend/main.py)"]
    OPT --> API
    API --> UI["Streamlit Command Center<br/>(dashboard/app.py - 7 Pages)"]
```

## 5. Workflow Diagram

```mermaid
flowchart LR
    A["1. Collect & Clean<br/>541,909 Raw Rows"] --> B["2. Build Product-Hour Panel<br/>(73,542 Rows, 100 Products)"]
    B --> C["3. Chronological 80/20 Split<br/>(Zero Target Leakage)"]
    C --> D["4. Train RF, XGBoost,<br/>Demand & Elasticity Models"]
    D --> E["5. Seed SQLite DB &<br/>Compute Baseline Recs"]
    E --> F["6. Real-Time Cycle:<br/>Competitor + Flash Sale + Optimize"]
    F --> G["7. Serve via FastAPI &<br/>Visualize in Streamlit"]
```

## 6. Technologies Used
- **Language:** Python 3.14
- **Machine Learning:** Scikit-learn (`RandomForestRegressor`, `Ridge`), XGBoost (`XGBRegressor`)
- **Data Processing:** Pandas, NumPy, OpenPyXL, Joblib
- **Backend:** FastAPI, Uvicorn, Pydantic v2, HTTPX
- **Database:** SQLite with SQLAlchemy ORM
- **Frontend:** Streamlit, Plotly
- **Testing:** Pytest

## 7. Dataset Sources & Data Transparency
- **Real Dataset:** [UCI Machine Learning Repository — Online Retail (ID: 352)](https://archive.ics.uci.edu/dataset/352/online+retail) (CC BY 4.0 license). Contains 541,909 real UK online retail transactions (`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `Country`).
- **Derived Features:** Product Category (from `Description`), Train-only Base Price, Lagged Historical Demand & Previous Sales (`shift(1)`), Train-only Seasonal Demand Index, Day of Week, Hour of Day, and Privacy-Conscious Aggregated Customer Segments (no `CustomerID` PII stored downstream).
- **Simulated Supporting Data (Clearly Flagged):**
  - `competitor_price` (`source="simulated"` unless `COMPETITOR_API_URL` is provided)
  - `current_inventory` & `stock_availability` (`is_simulated=True`)
  - Live `order_events` for Flash Sale Simulation demos

See [`data/README.md`](data/README.md) for full details.

## 8. Installation Instructions
```bash
cd PricePulse
pip install -r requirements.txt
```

## 9. How to Run the Project

### Option A: Quick Start (Database & Models Already Prepared)
1. **Start the FastAPI Backend** (Terminal 1):
   ```bash
   uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
   Interactive Swagger API docs: `http://127.0.0.1:8000/docs`

2. **Start the Streamlit Dashboard** (Terminal 2):
   ```bash
   streamlit run dashboard/app.py
   ```
   *(Or `streamlit run app.py`)*

### Option B: Rebuild Pipeline From Scratch
```bash
python -m src.data_collection.download_dataset
python -m src.preprocessing.pipeline
python -m src.feature_engineering.features
python -m src.forecasting.train_models
python -m src.database.seed
```
Or run all pipeline steps + backend in one command:
```bash
python main.py --pipeline --reseed --serve
```

## 10. Machine Learning Methodology
1. **Strict Zero-Leakage Chronological Split:** Data is split at the 80th percentile timestamp (`2011-10-20 09:48:00`), giving **58,733 training rows** and **14,709 held-out test rows**. Base prices, seasonal indices, and demand lags (`shift(1)`) are computed strictly without future information.
2. **Model 1 & 2 (Price Prediction):** `RandomForestRegressor` vs. `XGBRegressor` trained to predict product pricing signals from demand lags, inventory availability, competitor prices, seasonality, and time features.
3. **Model 3 (Demand Forecasting):** Evaluates Random Forest vs. XGBoost to forecast `units_sold` as a function of offer price ratios, competitor ratio, historical demand, inventory, and time features.
4. **Model 4 (Price Elasticity):** Log-log Ridge regression ($\log(1 + Q) \sim \log(P / P_{base}) + \text{controls}$) per product with Bayesian shrinkage toward category priors.
5. **Dynamic Optimization Engine:** Evaluates a 41+ point candidate price grid bounded by `[min_price, max_price]` and $\pm 15\%$ max single-step change, maximizing expected revenue while applying stockout protection and customer satisfaction guardrails.

## 11. Model Evaluation Results (Actual Held-Out Test Scores)

| Task | Model | MAE | RMSE | R² | Selected |
|---|---|---:|---:|---:|:---:|
| Price Prediction | Random Forest Regressor | **0.2668** | **0.6507** | **0.9247** | Yes |
| Price Prediction | XGBoost Regressor | 0.2818 | 0.6686 | 0.9205 | No |
| Demand Forecasting | Random Forest Regressor | **6.0895** | **12.2647** | **0.6254** | Yes |
| Demand Forecasting | XGBoost Regressor | 6.1465 | 12.3113 | 0.6226 | No |

- **Price Elasticity:** Estimated across 100 products (mean $\varepsilon = -1.3179$, range $[-2.8016, -0.4936]$).

## 12. API Endpoints & Sample Requests

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | System, DB, and ML model health check |
| `GET` | `/products` | List products with filters (`category`, `stock_status`, `min_price`, `max_price`, `search`) |
| `GET` | `/products/{product_id}` | Detailed product, inventory, competitor, and recommendation state |
| `POST` | `/predict-price` | Random Forest & XGBoost price predictions |
| `POST` | `/optimize-price` | Full revenue optimization curve & explanation |
| `POST` | `/apply-price/{product_id}` | Apply recommended/custom price & log to `price_history` |
| `GET` | `/demand-forecast/{product_id}` | Historical demand + multi-day ML demand forecast |
| `GET` | `/competitor-prices/{product_id}` | Product competitor comparison & trend |
| `GET` | `/competitor-overview` | Marketplace competitor comparison summary |
| `GET` | `/price-history/{product_id}` | Price change audit log |
| `GET` | `/alerts` | Active flash sale spike alerts |
| `GET` | `/flash-sale-windows/{product_id}` | 5-min window / 1-min slide demand aggregation |
| `GET` | `/analytics` | Executive KPIs, category & revenue analytics |
| `POST` | `/simulate/tick` | Trigger real-time competitor + flash sale + recommendation cycle |
| `POST` | `/simulate/flash-sale` | Simulate an order spike to test flash sale detection |

### Sample Request (`POST /optimize-price`)
```bash
curl -X POST "http://127.0.0.1:8000/optimize-price" \
  -H "Content-Type: application/json" \
  -d '{"product_id": "PROD-001", "max_price_change_pct": 0.15}'
```

### Sample Response (Truncated)
```json
{
  "product_id": "PROD-001",
  "current_price": 2.95,
  "rf_predicted_price": 2.89,
  "xgb_predicted_price": 2.91,
  "recommended_price": 2.85,
  "competitor_price": 2.78,
  "predicted_demand": 14.2,
  "expected_revenue": 40.47,
  "revenue_lift_pct": 3.12,
  "explanation": "..."
}
```

## 13. Dashboard Features (`PricePulse — Intelligent Pricing Command Center`)
1. **Executive Overview:** Live KPIs, category revenue comparison, model evaluation summary, and monthly trends.
2. **Product Management:** Filterable catalog by Product ID, category, price range, and inventory status.
3. **AI Price Optimization:** What-if simulator, revenue-vs-demand sensitivity Plotly curve, explanation, and one-click price apply.
4. **Demand Forecasting:** Historical demand, 7–30 day forecast, monthly seasonality, and day-of-week charts.
5. **Competitor Intelligence:** Positioning scatter plot, market share donut, and product competitor trend line.
6. **Flash Sale Monitoring:** 5-min/1-min sliding-window demand chart, active alerts, emergency bounded pricing, and live spike simulator.
7. **Revenue Analytics:** Monthly trends, category revenue breakdown, and top-15 current vs. optimized revenue comparison.

## 14. Limitations & Future Enhancements
- **Competitor & Inventory Data:** Because UCI Online Retail lacks competitor feeds and warehouse stock snapshots, those two signals are simulated locally unless an external REST endpoint is supplied via `COMPETITOR_API_URL`.
- **Future Enhancements:** Integrate Redis caching for multi-worker API deployments, connect live Shopify/Amazon SP-API webhooks, add A/B price experimentation tracking, and deploy scheduled batch retraining.
