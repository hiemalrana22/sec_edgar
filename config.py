"""
Central configuration for the Earnings Call NLP Alpha Signal project.

Everything that another module might want to tune lives here: the ticker
universe, date ranges, file paths, SEC rate-limit settings, event-study
windows, and backtest cost assumptions. Import `config` anywhere rather than
hard-coding constants in the modules.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
TRANSCRIPTS_DIR = RAW_DIR / "transcripts"
PRICES_DIR = RAW_DIR / "prices"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"
FINBERT_CACHE_DIR = CACHE_DIR / "finbert"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

for _d in (TRANSCRIPTS_DIR, PRICES_DIR, PROCESSED_DIR, FINBERT_CACHE_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Canonical processed artifacts (one source of truth for filenames).
NLP_FEATURES_PARQUET = PROCESSED_DIR / "nlp_features.parquet"
EVENT_STUDY_PARQUET = PROCESSED_DIR / "event_study.parquet"
DATASET_PARQUET = PROCESSED_DIR / "dataset.parquet"
MODEL_PREDICTIONS_PARQUET = PROCESSED_DIR / "model_predictions.parquet"
BACKTEST_RESULTS_PARQUET = PROCESSED_DIR / "backtest_results.parquet"

# --------------------------------------------------------------------------- #
# SEC EDGAR access
# --------------------------------------------------------------------------- #
# SEC *requires* a descriptive User-Agent with a real, reachable contact email.
# Set SEC_USER_AGENT to "<app> you@realdomain.com" before running the scraper.
# NOTE: SEC now returns 403 for no-reply addresses (e.g. *.noreply.github.com),
# so the placeholder default below will be rejected — override it.
SEC_USER_AGENT = os.environ.get(
    "SEC_USER_AGENT",
    "earnings-call-alpha-nlp set-SEC_USER_AGENT@example.com",
)
# SEC fair-access limit is 10 req/sec; we stay conservatively under it.
SEC_MAX_REQ_PER_SEC = 8.0
SEC_TIMEOUT = 30  # seconds
SEC_MAX_RETRIES = 4

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"

# --------------------------------------------------------------------------- #
# Universe & date range
# --------------------------------------------------------------------------- #
# Fiscal years to cover. Calls are tagged by the calendar date they were filed.
FY_START = 2021
FY_END = 2024
DATE_START = "2021-01-01"
DATE_END = "2025-03-31"  # a quarter of headroom so FY2024-Q4 calls + +35d window resolve

BENCHMARK = "SPY"

# Full ~80-ticker universe across three sectors. Large-cap US names are used
# because they reliably file 8-K Item 2.02 earnings exhibits on EDGAR.
UNIVERSE: dict[str, list[str]] = {
    "tech": [
        "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "AMD", "INTC", "CRM",
        "ORCL", "ADBE", "CSCO", "IBM", "QCOM", "TXN", "AVGO", "MU", "AMAT",
        "NOW", "INTU", "ACN", "HPQ", "DELL", "WDAY", "PANW", "ADI", "LRCX", "KLAC",
    ],
    "financials": [
        "JPM", "BAC", "WFC", "C", "GS", "MS", "USB", "PNC", "TFC", "SCHW",
        "AXP", "BLK", "BK", "COF", "CB", "MET", "AIG", "PRU", "TRV", "ALL",
        "MMC", "SPGI", "ICE", "CME", "FIS", "FISV",
    ],
    "healthcare": [
        "JNJ", "PFE", "UNH", "MRK", "ABBV", "LLY", "TMO", "ABT", "DHR", "BMY",
        "AMGN", "CVS", "MDT", "GILD", "ISRG", "ELV", "CI", "HUM", "ZTS", "BSX",
        "SYK", "REGN", "VRTX", "BDX", "HCA", "MCK",
    ],
}

# Flat ticker -> sector lookup.
TICKER_SECTOR: dict[str, str] = {
    t: sector for sector, tickers in UNIVERSE.items() for t in tickers
}
ALL_TICKERS: list[str] = list(TICKER_SECTOR.keys())

# Smoke-test universe: ~10 names across all three sectors with very high EDGAR
# earnings-exhibit availability. `run_pipeline.py --smoke` uses this.
SMOKE_TICKERS: list[str] = [
    "AAPL", "MSFT", "NVDA", "INTC",          # tech
    "JPM", "BAC", "WFC",                       # financials
    "JNJ", "PFE", "UNH",                       # healthcare
]

# --------------------------------------------------------------------------- #
# Event study
# --------------------------------------------------------------------------- #
# Market-model estimation window (trading days, relative to the event day t=0).
EST_WINDOW = (-250, -30)
# Cumulative-abnormal-return horizons measured from t=+1 (first full trading
# day after the call) through t=+H.
CAR_HORIZONS = (1, 5, 30)
# Minimum overlapping observations required to estimate a beta. (The price
# download buffers are handled in price_loader.py as calendar-day pads.)
MIN_ESTIMATION_OBS = 60

# --------------------------------------------------------------------------- #
# Modeling
# --------------------------------------------------------------------------- #
# Primary target horizon for the signal model / backtest.
TARGET_HORIZON = 5
TARGET_CAR_COL = f"car_{TARGET_HORIZON}"
# Fraction of the most-recent calendar period held out for out-of-sample test.
TEST_FRACTION = 0.30
RANDOM_STATE = 42

# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #
QUANTILE = 0.20            # top/bottom quintile long/short
TXN_COST_BPS = 10.0        # commission/spread per trade leg, basis points
SLIPPAGE_BPS = 5.0         # additional slippage per trade leg, basis points
REBALANCES_PER_YEAR = 4    # quarterly rebalances -> Sharpe annualization factor

# --------------------------------------------------------------------------- #
# NLP
# --------------------------------------------------------------------------- #
FINBERT_MODEL = "ProsusAI/finbert"
FINBERT_MAX_TOKENS = 512
FINBERT_BATCH_SIZE = 16
