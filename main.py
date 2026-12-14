"""Convenience pipeline and FastAPI runner for PricePulse."""

import argparse
import json
import uvicorn

from src.preprocessing.pipeline import run_preprocessing
from src.feature_engineering.features import build_features
from src.forecasting.train_models import train_all_models
from src.database.seed import seed_database


def run_full_pipeline(force_reseed: bool = False) -> None:
    """Run preprocessing, feature engineering, model training, and database seeding."""
    print("1/4 Running preprocessing pipeline...")
    panel_df, prep_report = run_preprocessing()
    print(f"    Processed {prep_report['panel_rows_count']} panel rows across {prep_report['selected_products_count']} products.")

    print("2/4 Running feature engineering...")
    _, tr, te, _ = build_features(panel_df)
    print(f"    Train rows: {len(tr)} | Test rows: {len(te)}")

    print("3/4 Training ML models & estimating price elasticities...")
    eval_report = train_all_models()
    print(json.dumps(eval_report["price_prediction_models"], indent=2))

    print("4/4 Seeding SQLite database...")
    seed_res = seed_database(force_reset=force_reseed)
    print(json.dumps(seed_res, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PricePulse Pipeline & Backend Runner")
    parser.add_argument("--pipeline", action="store_true", help="Run full data + ML + DB pipeline")
    parser.add_argument("--reseed", action="store_true", help="Force reset and reseed SQLite database")
    parser.add_argument("--serve", action="store_true", help="Start FastAPI server on port 8000")
    args = parser.parse_args()

    if args.pipeline:
        run_full_pipeline(force_reseed=args.reseed)
    if args.serve or not args.pipeline:
        uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=False)
