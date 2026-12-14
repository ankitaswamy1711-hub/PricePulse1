"""PricePulse — Intelligent Pricing Command Center (Streamlit Dashboard)."""

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

API_BASE_URL = os.environ.get("PRICEPULSE_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="PricePulse — Intelligent Pricing Command Center",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean UI styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: rgba(240, 244, 248, 0.55);
        border: 1px solid rgba(15, 23, 42, 0.08);
        padding: 0.75rem 1rem;
        border-radius: 0.65rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def _get_inprocess_client():
    """Fallback FastAPI TestClient if standalone uvicorn server is not running."""
    from fastapi.testclient import TestClient
    from backend.main import app as fastapi_app

    os.environ.setdefault("PRICEPULSE_BG_REFRESH", "false")
    client = TestClient(fastapi_app)
    # Trigger startup initialization once
    from src.database.db import init_db
    from src.database.seed import seed_database
    from src.optimization.engine import REGISTRY

    init_db()
    REGISTRY.load()
    seed_database(force_reset=False)
    return client


def api_request(method: str, path: str, params: Optional[Dict] = None, json_body: Optional[Dict] = None) -> Any:
    """Call the FastAPI backend over HTTP, falling back to in-process FastAPI app if offline."""
    url = f"{st.session_state.get('api_url', API_BASE_URL)}{path}"
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.request(method, url, params=params, json=json_body)
            resp.raise_for_status()
            st.session_state["connection_mode"] = "Live FastAPI HTTP"
            return resp.json()
    except (httpx.ConnectError, httpx.TimeoutException):
        st.session_state["connection_mode"] = "In-Process FastAPI (Local Fallback)"
        client = _get_inprocess_client()
        resp = client.request(method, path, params=params, json=json_body)
        resp.raise_for_status()
        return resp.json()


def main():
    if "api_url" not in st.session_state:
        st.session_state["api_url"] = API_BASE_URL

    with st.sidebar:
        st.title("📈 PricePulse")
        st.caption("Adaptive Dynamic Pricing & Revenue Optimization Engine")
        st.divider()

        page = st.radio(
            "Navigation",
            [
                "1. Executive Overview",
                "2. Product Management",
                "3. AI Price Optimization",
                "4. Demand Forecasting",
                "5. Competitor Intelligence",
                "6. Flash Sale Monitoring",
                "7. Revenue Analytics",
            ],
        )

        st.divider()
        st.subheader("System Controls")
        st.session_state["api_url"] = st.text_input("FastAPI URL", value=st.session_state["api_url"])
        auto_refresh = st.checkbox("Auto-refresh view (30s)", value=False)
        if auto_refresh:
            st.caption("Auto-refresh active via Streamlit rerun.")

        if st.button("🔄 Run Real-Time Cycle", use_container_width=True):
            with st.spinner("Updating competitors, scanning flash sales & optimizing prices..."):
                tick_res = api_request("POST", "/simulate/tick")
            st.success(
                f"Updated {tick_res['competitor_updates']} competitors, "
                f"{tick_res['recommendations_refreshed']} prices, "
                f"{tick_res['flash_sale_alerts']} new alerts."
            )
            st.rerun()

        health = api_request("GET", "/health")
        mode = st.session_state.get("connection_mode", "Live FastAPI HTTP")
        st.info(
            f"**Status:** {health['status'].upper()}\n\n"
            f"**Mode:** {mode}\n\n"
            f"**Products:** {health['total_products']} | **Active Alerts:** {health['active_alerts']}"
        )

    # Fetch core analytics & products once per page render
    if page == "1. Executive Overview":
        render_executive_overview()
    elif page == "2. Product Management":
        render_product_management()
    elif page == "3. AI Price Optimization":
        render_ai_price_optimization()
    elif page == "4. Demand Forecasting":
        render_demand_forecasting()
    elif page == "5. Competitor Intelligence":
        render_competitor_intelligence()
    elif page == "6. Flash Sale Monitoring":
        render_flash_sale_monitoring()
    elif page == "7. Revenue Analytics":
        render_revenue_analytics()


def render_executive_overview():
    st.header("Executive Overview — PricePulse Command Center")
    analytics = api_request("GET", "/analytics")
    kpis = analytics["kpis"]
    eval_data = analytics.get("model_evaluation", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Products", f"{kpis['total_products']}")
    c2.metric("Avg Product Price", f"${kpis['average_product_price']:.2f}")
    c3.metric(
        "Est. Optimized Revenue (Period)",
        f"${kpis['estimated_optimized_revenue']:,.2f}",
        delta=f"+{kpis['estimated_revenue_lift_pct']:.2f}% vs current",
    )
    c4.metric("Total Units Sold (Historical)", f"{kpis['total_units_sold']:,}")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Average Demand / Period", f"{kpis['average_demand']:.1f} units")
    c6.metric("Products Requiring Price Review", f"{kpis['products_requiring_review']}")
    c7.metric("Active Flash Sale Alerts", f"{kpis['flash_sale_alerts']}")
    c8.metric("Historical Dataset Revenue", f"${kpis['historical_total_revenue']:,.2f}")

    st.divider()
    col_l, col_r = st.columns([1.3, 1.0])

    with col_l:
        st.subheader("Current vs. AI Optimized Estimated Revenue by Category")
        cat_df = pd.DataFrame(analytics["category_breakdown"])
        if not cat_df.empty:
            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    name="Current Estimated Revenue",
                    x=cat_df["category"],
                    y=cat_df["current_estimated_revenue"],
                    marker_color="#64748b",
                )
            )
            fig.add_trace(
                go.Bar(
                    name="AI Optimized Revenue",
                    x=cat_df["category"],
                    y=cat_df["optimized_estimated_revenue"],
                    marker_color="#0ea5e9",
                )
            )
            fig.update_layout(barmode="group", height=370, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.subheader("Trained ML Model Evaluation (Held-Out Test Set)")
        pm = eval_data.get("price_prediction_models", {})
        dm = eval_data.get("demand_forecasting_models", {})
        rf_p = pm.get("random_forest", {})
        xgb_p = pm.get("xgboost", {})
        dem_s = dm.get("selected_metrics", {})

        eval_rows = [
            {
                "Model": "Random Forest (Price)",
                "MAE": rf_p.get("mae", 0),
                "RMSE": rf_p.get("rmse", 0),
                "R²": rf_p.get("r2", 0),
                "Selected": "✅" if pm.get("selected_best_model") == "random_forest" else "",
            },
            {
                "Model": "XGBoost (Price)",
                "MAE": xgb_p.get("mae", 0),
                "RMSE": xgb_p.get("rmse", 0),
                "R²": xgb_p.get("r2", 0),
                "Selected": "✅" if pm.get("selected_best_model") == "xgboost" else "",
            },
            {
                "Model": f"Demand Forecaster ({dm.get('selected_best_model', 'rf')})",
                "MAE": dem_s.get("mae", 0),
                "RMSE": dem_s.get("rmse", 0),
                "R²": dem_s.get("r2", 0),
                "Selected": "✅",
            },
        ]
        st.dataframe(pd.DataFrame(eval_rows), hide_index=True, use_container_width=True)
        elast = eval_data.get("price_elasticity_summary", {})
        st.caption(
            f"Chronological 80/20 split ({eval_data.get('dataset_split', {}).get('test_rows', 0):,} test rows). "
            f"Mean Price Elasticity across {elast.get('products_estimated', 100)} products: **{elast.get('mean_elasticity', -1.2)}**"
        )

    st.subheader("Monthly Historical Revenue Trend (UCI Online Retail)")
    trend_df = pd.DataFrame(analytics["revenue_trends"])
    if not trend_df.empty:
        fig_t = px.area(
            trend_df,
            x="month",
            y="revenue",
            markers=True,
            labels={"month": "Month", "revenue": "Revenue ($)"},
        )
        fig_t.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_t, use_container_width=True)


def render_product_management():
    st.header("Product Management & Catalog Inventory")
    all_data = api_request("GET", "/products")
    df = pd.DataFrame(all_data["products"])
    if df.empty:
        st.warning("No products available in database.")
        return

    f1, f2, f3, f4 = st.columns(4)
    search_term = f1.text_input("Filter by Product ID / Name / StockCode", placeholder="e.g. PROD-001 or BAG")
    categories = ["All"] + sorted(df["category"].unique().tolist())
    sel_cat = f2.selectbox("Category", categories)
    stock_opts = ["All", "Healthy", "Moderate", "Low Stock"]
    sel_stock = f3.selectbox("Inventory Level", stock_opts)

    p_min, p_max = float(df["current_price"].min()), float(df["current_price"].max())
    price_range = f4.slider("Price Range ($)", min_value=0.0, max_value=max(p_max, 1.0), value=(p_min, p_max), step=0.25)

    filtered = api_request(
        "GET",
        "/products",
        params={
            "category": sel_cat,
            "stock_status": sel_stock,
            "min_price": price_range[0],
            "max_price": price_range[1],
            "search": search_term or None,
        },
    )["products"]
    fdf = pd.DataFrame(filtered)

    st.write(f"Showing **{len(fdf)}** of **{len(df)}** products")
    if not fdf.empty:
        display_cols = [
            "product_id",
            "stock_code",
            "name",
            "category",
            "current_price",
            "recommended_price",
            "competitor_price",
            "current_stock",
            "stock_status",
            "elasticity",
            "avg_daily_demand",
            "revenue_lift_pct",
            "needs_review",
        ]
        st.dataframe(fdf[display_cols], use_container_width=True, hide_index=True, height=520)


def render_ai_price_optimization():
    st.header("AI Price Optimization & Revenue Simulator")
    products = api_request("GET", "/products")["products"]
    if not products:
        st.warning("No products found.")
        return

    prod_map = {f"{p['product_id']} — {p['name']}": p for p in products}
    selected_label = st.selectbox("Select Product to Optimize", list(prod_map.keys()))
    prod = prod_map[selected_label]
    pid = prod["product_id"]

    with st.expander("Adjust Scenario Inputs (What-If Simulation)", expanded=False):
        sc1, sc2, sc3, sc4 = st.columns(4)
        sim_comp = sc1.number_input("Competitor Price ($)", min_value=0.1, value=float(prod["competitor_price"]), step=0.1)
        sim_inv = sc2.number_input("Current Inventory (units)", min_value=0, value=int(prod["current_stock"]), step=5)
        sim_season = sc3.slider("Seasonal Demand Index", min_value=0.5, max_value=2.0, value=1.0, step=0.05)
        sim_max_chg = sc4.slider("Max Price Change (%)", min_value=5, max_value=30, value=15, step=1) / 100.0

    opt = api_request(
        "POST",
        "/optimize-price",
        json_body={
            "product_id": pid,
            "competitor_price": sim_comp,
            "current_inventory": sim_inv,
            "seasonal_demand": sim_season,
            "max_price_change_pct": sim_max_chg,
            "persist": False,
        },
    )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Current Price", f"${opt['current_price']:.2f}")
    m2.metric(
        "AI Recommended Price",
        f"${opt['recommended_price']:.2f}",
        delta=f"{opt['price_difference_pct']:+.2f}%",
    )
    m3.metric("Competitor Price", f"${opt['competitor_price']:.2f}")
    m4.metric("Predicted Demand", f"{opt['predicted_demand']:.1f} units")
    m5.metric(
        "Expected Revenue",
        f"${opt['expected_revenue']:.2f}",
        delta=f"{opt['revenue_lift_pct']:+.2f}%",
    )
    m6.metric("Price Difference", f"${opt['price_difference']:+.2f}")

    st.info(f"**Optimization Explanation:** {opt['explanation']}")
    st.caption(
        f"ML Model Estimates — Random Forest: **${opt['rf_predicted_price']:.2f}** | "
        f"XGBoost: **${opt['xgb_predicted_price']:.2f}** | "
        f"Allowed Guardrail Bounds: **[${opt['bounds_applied']['min_allowed']:.2f}, ${opt['bounds_applied']['max_allowed']:.2f}]**"
    )

    curve_df = pd.DataFrame(opt["price_revenue_curve"])
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=curve_df["price"],
            y=curve_df["expected_revenue"],
            name="Expected Revenue ($)",
            mode="lines+markers",
            line=dict(color="#0284c7", width=3),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=curve_df["price"],
            y=curve_df["predicted_demand"],
            name="Predicted Demand (units)",
            mode="lines",
            line=dict(color="#f97316", width=2, dash="dash"),
        ),
        secondary_y=True,
    )
    fig.add_vline(x=opt["current_price"], line_dash="dot", line_color="#64748b", annotation_text="Current")
    fig.add_vline(x=opt["recommended_price"], line_dash="solid", line_color="#16a34a", annotation_text="AI Optimal")
    fig.update_layout(
        title="Revenue & Demand Sensitivity Curve Across Candidate Prices",
        xaxis_title="Candidate Price ($)",
        height=420,
    )
    fig.update_yaxes(title_text="Expected Revenue ($)", secondary_y=False)
    fig.update_yaxes(title_text="Predicted Demand (Units)", secondary_y=True)
    st.plotly_chart(fig, use_container_width=True)

    bcol1, bcol2 = st.columns([1, 2])
    with bcol1:
        if st.button("✅ Apply Recommended Price to Product", type="primary", use_container_width=True):
            res = api_request(
                "POST",
                f"/apply-price/{pid}",
                json_body={
                    "new_price": opt["recommended_price"],
                    "reason": opt["explanation"],
                },
            )
            st.success(f"Updated {pid}: ${res['old_price']:.2f} → ${res['new_price']:.2f}")
            st.rerun()

    with bcol2:
        hist = api_request("GET", f"/price-history/{pid}")["history"]
        if hist:
            st.subheader("Recent Price Change History")
            st.dataframe(pd.DataFrame(hist[:8]), hide_index=True, use_container_width=True)


def render_demand_forecasting():
    st.header("Demand Forecasting & Seasonal Patterns")
    products = api_request("GET", "/products")["products"]
    prod_map = {f"{p['product_id']} — {p['name']}": p["product_id"] for p in products}

    c1, c2 = st.columns([2, 1])
    selected = c1.selectbox("Select Product", list(prod_map.keys()))
    horizon = c2.slider("Forecast Horizon (Days)", min_value=7, max_value=30, value=14)
    pid = prod_map[selected]

    data = api_request("GET", f"/demand-forecast/{pid}", params={"horizon_days": horizon})
    hist_df = pd.DataFrame(data["historical_demand"])
    fc_df = pd.DataFrame(data["forecast"])

    if not hist_df.empty:
        hist_df["date"] = pd.to_datetime(hist_df["date"])
        recent_hist = hist_df.tail(60)
        fc_df["date"] = pd.to_datetime(fc_df["date"])

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=recent_hist["date"],
                y=recent_hist["units_sold"],
                name="Historical Daily Units Sold",
                mode="lines+markers",
                line=dict(color="#334155"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fc_df["date"],
                y=fc_df["predicted_units"],
                name="ML Forecasted Demand",
                mode="lines+markers",
                line=dict(color="#0ea5e9", width=3),
            )
        )
        fig.update_layout(
            title=f"Demand Trend & {horizon}-Day Forecast — {data['product_name']}",
            xaxis_title="Date",
            yaxis_title="Units Sold",
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

        p1, p2 = st.columns(2)
        with p1:
            hist_df["month"] = hist_df["date"].dt.month_name().str.slice(0, 3)
            hist_df["month_num"] = hist_df["date"].dt.month
            m_df = hist_df.groupby(["month_num", "month"], as_index=False)["units_sold"].mean().sort_values("month_num")
            fig_m = px.bar(m_df, x="month", y="units_sold", title="Monthly Seasonal Demand Pattern", color_discrete_sequence=["#0284c7"])
            fig_m.update_layout(height=320)
            st.plotly_chart(fig_m, use_container_width=True)

        with p2:
            hist_df["dow"] = hist_df["date"].dt.day_name().str.slice(0, 3)
            hist_df["dow_num"] = hist_df["date"].dt.dayofweek
            d_df = hist_df.groupby(["dow_num", "dow"], as_index=False)["units_sold"].mean().sort_values("dow_num")
            fig_d = px.bar(d_df, x="dow", y="units_sold", title="Day-of-Week Demand Distribution", color_discrete_sequence=["#14b8a6"])
            fig_d.update_layout(height=320)
            st.plotly_chart(fig_d, use_container_width=True)


def render_competitor_intelligence():
    st.header("Competitor Price Intelligence")
    st.info(
        "ℹ️ **Data Transparency:** Because no external live competitor API key (`COMPETITOR_API_URL`) is configured, "
        "competitor prices below come from the PricePulse Competitor Price Simulation (`source='simulated'`)."
    )

    overview = api_request("GET", "/competitor-overview")
    df = pd.DataFrame(overview["comparisons"])
    if df.empty:
        st.warning("No competitor price data recorded yet.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Products Monitored", len(df))
    c2.metric("Average Price Gap", f"{df['pct_diff'].mean():+.2f}%")
    c3.metric("Premium Priced Products", int((df["pct_diff"] > 3.0).sum()))

    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        fig_scatter = px.scatter(
            df,
            x="competitor_price",
            y="our_price",
            color="positioning",
            hover_data=["product_id", "name", "pct_diff"],
            title="Our Price vs. Competitor Price Positioning",
            labels={"competitor_price": "Competitor Price ($)", "our_price": "Our Price ($)"},
        )
        max_axis = max(float(df["competitor_price"].max()), float(df["our_price"].max()))
        fig_scatter.add_shape(type="line", x0=0, y0=0, x1=max_axis, y1=max_axis, line=dict(dash="dash", color="gray"))
        fig_scatter.update_layout(height=380)
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col_b:
        pos_counts = df["positioning"].value_counts().reset_index()
        pos_counts.columns = ["Positioning", "Count"]
        fig_pie = px.pie(pos_counts, names="Positioning", values="Count", title="Market Positioning Breakdown", hole=0.4)
        fig_pie.update_layout(height=380)
        st.plotly_chart(fig_pie, use_container_width=True)

    sel_pid = st.selectbox("Inspect Competitor Trend for Product", df["product_id"].tolist())
    comp_hist = api_request("GET", f"/competitor-prices/{sel_pid}")["history"]
    if comp_hist:
        ch_df = pd.DataFrame(comp_hist)
        fig_tr = go.Figure()
        fig_tr.add_trace(go.Scatter(x=ch_df["recorded_at"], y=ch_df["our_price"], name="Our Price", mode="lines+markers"))
        fig_tr.add_trace(go.Scatter(x=ch_df["recorded_at"], y=ch_df["competitor_price"], name="Competitor Price", mode="lines+markers"))
        fig_tr.update_layout(title=f"Competitor Price Trend — {sel_pid}", height=300)
        st.plotly_chart(fig_tr, use_container_width=True)

    st.subheader("Full Competitor Comparison Table")
    st.dataframe(
        df[["product_id", "name", "category", "our_price", "competitor_name", "competitor_price", "price_diff", "pct_diff", "change_from_prev", "positioning", "source"]],
        hide_index=True,
        use_container_width=True,
    )


def render_flash_sale_monitoring():
    st.header("Flash Sale Monitoring (5-Min Window / 1-Min Slide)")
    alerts_data = api_request("GET", "/alerts", params={"active_only": True})
    alerts = alerts_data["alerts"]

    products = api_request("GET", "/products")["products"]
    prod_ids = [p["product_id"] for p in products]

    with st.expander("⚡ Simulate Live Order Spike (Test Sliding-Window Detector)", expanded=True):
        s1, s2, s3 = st.columns([2, 1, 1])
        sim_pid = s1.selectbox("Target Product", prod_ids, key="flash_sim_pid")
        sim_units = s2.slider("Burst Order Units (last 5 min)", min_value=15, max_value=120, value=45, step=5)
        if s3.button("🚨 Trigger Demand Spike", type="primary", use_container_width=True):
            res = api_request("POST", "/simulate/flash-sale", json_body={"product_id": sim_pid, "burst_units": sim_units})
            st.success(f"Injected {res['injected_units']} units on {sim_pid}. Triggered {len(res['alerts_triggered'])} alert(s).")
            st.rerun()

    if alerts:
        st.subheader(f"Active Flash Sale Alerts ({len(alerts)})")
        adf = pd.DataFrame(alerts)
        st.dataframe(
            adf[["product_id", "product_name", "severity", "window_units", "baseline_units", "spike_ratio", "current_price", "recommended_price", "message"]],
            hide_index=True,
            use_container_width=True,
        )

        top_alert = alerts[0]
        if st.button(f"Apply Bounded Emergency Price (${top_alert['recommended_price']:.2f}) to {top_alert['product_id']}"):
            api_request(
                "POST",
                f"/apply-price/{top_alert['product_id']}",
                json_body={"new_price": top_alert["recommended_price"], "reason": "Flash sale spike emergency guardrail adjustment"},
            )
            st.success(f"Applied ${top_alert['recommended_price']:.2f} to {top_alert['product_id']}")
            st.rerun()

        inspect_pid = st.selectbox("View 5-Min Sliding Window Curve For:", [a["product_id"] for a in alerts])
    else:
        st.info("No active flash sale alerts. Trigger a demand spike above to test sliding-window detection.")
        inspect_pid = prod_ids[0]

    win_data = api_request("GET", f"/flash-sale-windows/{inspect_pid}")
    wdf = pd.DataFrame(win_data["windows"])
    if not wdf.empty:
        fig_w = px.bar(
            wdf,
            x="window_end",
            y="units",
            title=f"5-Minute Sliding Window Demand (1-Min Slide) — {win_data['product_name']}",
            labels={"window_end": "Window End (UTC HH:MM)", "units": "Units in 5-Min Window"},
            color_discrete_sequence=["#ef4444"],
        )
        fig_w.add_hline(
            y=win_data["baseline_5min_units"],
            line_dash="dash",
            line_color="#0f172a",
            annotation_text=f"Baseline ({win_data['baseline_5min_units']} units)",
        )
        fig_w.update_layout(height=360)
        st.plotly_chart(fig_w, use_container_width=True)


def render_revenue_analytics():
    st.header("Revenue Analytics & Pricing Performance")
    analytics = api_request("GET", "/analytics")
    kpis = analytics["kpis"]

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Current Estimated Revenue", f"${kpis['estimated_current_revenue']:,.2f}")
    r2.metric(
        "AI Optimized Revenue",
        f"${kpis['estimated_optimized_revenue']:,.2f}",
        delta=f"{kpis['estimated_revenue_lift_pct']:+.2f}%",
    )
    r3.metric("Historical Total Revenue", f"${kpis['historical_total_revenue']:,.2f}")
    r4.metric("Total Units Sold", f"{kpis['total_units_sold']:,}")

    c_left, c_right = st.columns(2)
    with c_left:
        trend_df = pd.DataFrame(analytics["revenue_trends"])
        if not trend_df.empty:
            fig_rev = px.line(
                trend_df,
                x="month",
                y="revenue",
                markers=True,
                title="Monthly Historical Revenue Trend ($)",
            )
            fig_rev.update_layout(height=360)
            st.plotly_chart(fig_rev, use_container_width=True)

    with c_right:
        cat_df = pd.DataFrame(analytics["category_breakdown"])
        if not cat_df.empty:
            fig_cat = px.bar(
                cat_df,
                x="category",
                y="historical_revenue",
                title="Category-Wise Historical Revenue ($)",
                color="category",
            )
            fig_cat.update_layout(height=360, showlegend=False)
            st.plotly_chart(fig_cat, use_container_width=True)

    st.subheader("Top 15 Products — Current vs. Optimized Estimated Revenue")
    top_df = pd.DataFrame(analytics["top_products_revenue"])
    if not top_df.empty:
        fig_top = go.Figure()
        fig_top.add_trace(
            go.Bar(name="Current Est. Revenue", x=top_df["product_id"], y=top_df["current_expected_revenue"], marker_color="#94a3b8")
        )
        fig_top.add_trace(
            go.Bar(name="AI Optimized Revenue", x=top_df["product_id"], y=top_df["expected_revenue"], marker_color="#16a34a")
        )
        fig_top.update_layout(barmode="group", height=380, xaxis_title="Product ID", yaxis_title="Estimated Revenue ($)")
        st.plotly_chart(fig_top, use_container_width=True)
        st.dataframe(top_df, hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
