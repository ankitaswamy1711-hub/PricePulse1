"""FastAPI application entry point with DB auto-initialization and periodic background refresh."""

import asyncio
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routes.api import router
from src.config import DEFAULT_REFRESH_INTERVAL_SECONDS
from src.database.db import get_db_session, init_db
from src.database.seed import run_realtime_refresh_cycle, seed_database
from src.optimization.engine import REGISTRY


async def _periodic_refresh_loop(interval_seconds: int) -> None:
    """Background loop for periodic competitor updates, flash sale checks, and recommendations."""
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            with get_db_session() as session:
                run_realtime_refresh_cycle(session)
        except Exception:
            # Keep background loop resilient across transient errors
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    REGISTRY.load()
    seed_database(force_reset=False)

    bg_task = None
    enable_bg = os.environ.get("PRICEPULSE_BG_REFRESH", "true").lower() == "true"
    if enable_bg:
        interval = int(os.environ.get("PRICEPULSE_REFRESH_SECONDS", DEFAULT_REFRESH_INTERVAL_SECONDS))
        bg_task = asyncio.create_task(_periodic_refresh_loop(max(10, interval)))

    try:
        yield
    finally:
        if bg_task:
            bg_task.cancel()
            try:
                await bg_task
            except asyncio.CancelledError:
                pass


app = FastAPI(
    title="PricePulse — Adaptive Dynamic Pricing & Revenue Optimization API",
    description="AI-powered dynamic pricing backend using Random Forest, XGBoost, Price Elasticity, Competitor Monitoring, and Flash Sale Detection.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
