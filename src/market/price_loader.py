"""
yfinance wrapper with on-disk caching and polite throttling.

Daily adjusted-close prices are cached one parquet per ticker under
data/raw/prices/, so the event study and backtest never re-hit Yahoo on a
re-run (Yahoo rate-limits aggressively -- 429s are common).
"""
from __future__ import annotations

import time
from datetime import date, timedelta

import pandas as pd

import config
from src.utils.logging_config import get_logger

log = get_logger(__name__)

# Pull a year of extra history BEFORE the first call so the [-250,-30] estimation
# window resolves, and ~3 months AFTER the last allowed call date so the forward
# CAR window (up to +30 trading days) resolves for the most recent calls too.
# yfinance's `end` is exclusive, so the forward pad also covers that off-by-one.
_HISTORY_START = (date.fromisoformat(config.DATE_START) - timedelta(days=420)).isoformat()
_HISTORY_END = (date.fromisoformat(config.DATE_END) + timedelta(days=70)).isoformat()


def _cache_path(ticker: str) -> "config.Path":
    return config.PRICES_DIR / f"{ticker}.parquet"


def _download_one(ticker: str, *, start: str, end: str, retries: int = 3) -> pd.DataFrame | None:
    import yfinance as yf

    for attempt in range(1, retries + 1):
        try:
            df = yf.download(
                ticker, start=start, end=end, auto_adjust=True,
                progress=False, threads=False,
            )
            if df is not None and not df.empty:
                # Flatten possible MultiIndex columns from yfinance.
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                out = df[["Close"]].rename(columns={"Close": "adj_close"})
                out.index.name = "date"
                return out
        except Exception as exc:  # pragma: no cover - network resilience
            log.warning("yfinance %s attempt %d failed: %s", ticker, attempt, exc)
        time.sleep(1.5 * attempt)
    return None


def load_prices(
    tickers: list[str], *, start: str = _HISTORY_START, end: str = _HISTORY_END, force: bool = False
) -> dict[str, pd.DataFrame]:
    """Return {ticker -> DataFrame[adj_close]} indexed by date, cached to disk."""
    out: dict[str, pd.DataFrame] = {}
    for t in tickers:
        path = _cache_path(t)
        if path.exists() and not force:
            out[t] = pd.read_parquet(path)
            continue
        df = _download_one(t, start=start, end=end)
        if df is None or df.empty:
            log.warning("No price data for %s", t)
            continue
        df.to_parquet(path)
        out[t] = df
        time.sleep(0.6)  # be gentle with Yahoo
    return out


def daily_returns(price_df: pd.DataFrame) -> pd.Series:
    """Simple daily returns from an adj_close DataFrame."""
    return price_df["adj_close"].astype("float64").pct_change().rename("ret")
