#!/usr/bin/env python
"""
End-to-end driver for the Earnings Call NLP Alpha Signal pipeline.

Phases (each writes a parquet so the run is restartable):
  1 collect   SEC EDGAR 8-K Item 2.02 earnings exhibits  -> data/raw/transcripts
  2 features  FinBERT + engineered NLP features           -> nlp_features.parquet
  3 event     market-model abnormal returns (CAR)         -> event_study.parquet
  4 model     XGBoost signal, time-aware split, IC        -> model_predictions.parquet
  5 backtest  cost-aware long/short vs baselines          -> backtest_results.parquet
  6 report    figures + markdown + PDF research note       -> reports/

Examples:
  python run_pipeline.py --smoke                 # ~10 tickers, full pipeline
  python run_pipeline.py --tickers AAPL MSFT     # custom universe
  python run_pipeline.py --smoke --phases 2 3 4 5 6   # skip re-collection
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

import config
from src.utils.logging_config import get_logger

log = get_logger("pipeline")


def phase_collect(tickers: list[str], limit: int | None) -> pd.DataFrame:
    from src.scraping.collect import collect_universe

    log.info("=== PHASE 1: collect (%d tickers) ===", len(tickers))
    coverage = collect_universe(tickers, limit=limit)
    if not coverage.empty:
        coverage.to_parquet(config.PROCESSED_DIR / "coverage.parquet", index=False)
        avail = (coverage["status"].isin(["ok", "cached"])).mean()
        log.info("Transcript availability rate: %.0f%%", 100 * avail)
    return coverage


def phase_features() -> pd.DataFrame:
    from src.nlp.feature_pipeline import build_features

    log.info("=== PHASE 2: NLP features ===")
    return build_features(save=True)


def phase_event() -> pd.DataFrame:
    from src.market.event_study import run_event_study

    log.info("=== PHASE 3: event study ===")
    features = pd.read_parquet(config.NLP_FEATURES_PARQUET)
    return run_event_study(features, save=True)


def phase_model() -> dict:
    from src.modeling.signal_model import build_dataset, train_signal_model

    log.info("=== PHASE 4: signal model ===")
    df = build_dataset(save=True)
    if df[config.TARGET_CAR_COL].notna().sum() < 20:
        log.warning("Very few labeled calls (%d); model metrics will be noisy.",
                    int(df[config.TARGET_CAR_COL].notna().sum()))
    return train_signal_model(df)


def phase_backtest() -> dict:
    from src.backtest.strategy import (compare, run_buy_and_hold,
                                       run_long_short, run_naive_sentiment)

    log.info("=== PHASE 5: backtest ===")
    df = pd.read_parquet(config.DATASET_PARQUET)
    results = [
        run_long_short(df, signal_col="finbert_sentiment", name="L/S FinBERT tone"),
        run_naive_sentiment(df),
        run_buy_and_hold(df),
    ]
    # If model predictions exist, also backtest the model signal on its OOS window.
    if config.MODEL_PREDICTIONS_PARQUET.exists():
        preds = pd.read_parquet(config.MODEL_PREDICTIONS_PARQUET)
        merged = df.merge(preds[["call_id", "pred_car"]], on="call_id", how="inner")
        if len(merged) >= 10:
            results.insert(0, run_long_short(merged, signal_col="pred_car",
                                             name="L/S model (OOS)"))
    table = compare(results)
    table.to_parquet(config.BACKTEST_RESULTS_PARQUET)
    (config.PROCESSED_DIR / "backtest_detail.json").write_text(json.dumps(results, default=str))
    log.info("Backtest comparison:\n%s", table.round(3).to_string())
    return {"table": table, "results": results}


def phase_report() -> None:
    from src.report.report import generate_report

    log.info("=== PHASE 6: report ===")
    generate_report()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="use the ~10-ticker smoke universe")
    ap.add_argument("--tickers", nargs="+", help="explicit ticker list (overrides --smoke)")
    ap.add_argument("--limit", type=int, default=None, help="cap filings per ticker (debug)")
    ap.add_argument("--phases", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6],
                    help="which phases to run (default all)")
    args = ap.parse_args()

    if args.tickers:
        tickers = [t.upper() for t in args.tickers]
    elif args.smoke:
        tickers = config.SMOKE_TICKERS
    else:
        tickers = config.ALL_TICKERS

    if 1 in args.phases:
        phase_collect(tickers, args.limit)
    if 2 in args.phases:
        phase_features()
    if 3 in args.phases:
        phase_event()
    if 4 in args.phases:
        phase_model()
    if 5 in args.phases:
        phase_backtest()
    if 6 in args.phases:
        phase_report()
    log.info("Pipeline complete.")


if __name__ == "__main__":
    main()
