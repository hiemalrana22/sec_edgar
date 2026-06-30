"""
Event study via the market model (Phase 3).

For each earnings call we:
  1. Find the event day t0 = first trading day on/after the announcement.
  2. Estimate alpha/beta by OLS of stock returns on the benchmark over the
     [-250, -30] trading-day estimation window (no overlap with the event).
  3. Compute abnormal return AR_t = r_t - (alpha + beta * r_mkt_t).
  4. Cumulate AR over [t0+1, t0+H] to get CAR at H = 1, 5, 30 trading days.
     We start at t0+1 so the signal is tradeable: enter at the t0 close, capture
     forward returns -- no look-ahead.
  5. Test H0: mean CAR = 0 (pooled and split by FinBERT sentiment tercile).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import config
from src.market.price_loader import daily_returns, load_prices
from src.utils.logging_config import get_logger

log = get_logger(__name__)


def estimate_market_model(stock_ret: pd.Series, mkt_ret: pd.Series) -> tuple[float, float, int]:
    """OLS alpha, beta, and #obs of stock returns on market returns."""
    df = pd.concat([stock_ret, mkt_ret], axis=1, keys=["s", "m"]).dropna()
    n = len(df)
    if n < config.MIN_ESTIMATION_OBS:
        return float("nan"), float("nan"), n
    var_m = df["m"].var(ddof=1)
    if var_m == 0 or np.isnan(var_m):
        return float("nan"), float("nan"), n
    beta = df["s"].cov(df["m"]) / var_m
    alpha = df["s"].mean() - beta * df["m"].mean()
    return float(alpha), float(beta), n


def compute_event(
    stock_ret: pd.Series, mkt_ret: pd.Series, event_date: pd.Timestamp,
    horizons: tuple[int, ...] = config.CAR_HORIZONS,
) -> dict | None:
    """Abnormal-return stats for a single call. None if insufficient data."""
    idx = stock_ret.index
    pos = idx.searchsorted(pd.Timestamp(event_date), side="left")
    if pos >= len(idx):
        return None
    # estimation window [pos-250, pos-30)
    est_lo = pos + config.EST_WINDOW[0]
    est_hi = pos + config.EST_WINDOW[1]
    if est_lo < 0:
        return None
    est_stock = stock_ret.iloc[est_lo:est_hi]
    est_mkt = mkt_ret.reindex(est_stock.index)
    alpha, beta, n_obs = estimate_market_model(est_stock, est_mkt)
    if np.isnan(beta):
        return None

    result = {
        "event_day": idx[pos],
        "alpha": alpha,
        "beta": beta,
        "n_est_obs": n_obs,
    }
    for h in horizons:
        win_lo = pos + 1
        win_hi = pos + 1 + h
        if win_hi > len(idx):
            result[f"car_{h}"] = float("nan")
            result[f"raw_{h}"] = float("nan")
            continue
        s = stock_ret.iloc[win_lo:win_hi]
        m = mkt_ret.reindex(s.index)
        expected = alpha + beta * m
        ar = s - expected
        result[f"car_{h}"] = float(ar.sum())
        result[f"raw_{h}"] = float((1.0 + s).prod() - 1.0)
    return result


def run_event_study(features_df: pd.DataFrame, *, save: bool = True) -> pd.DataFrame:
    """Compute CARs for every call in features_df. Adds car_* columns."""
    tickers = sorted(features_df["ticker"].unique().tolist())
    prices = load_prices(tickers + [config.BENCHMARK])
    if config.BENCHMARK not in prices:
        raise RuntimeError(f"Benchmark {config.BENCHMARK} prices unavailable")
    mkt_ret = daily_returns(prices[config.BENCHMARK])

    # Cache each ticker's return series once (a ticker has many calls).
    ret_by_ticker: dict[str, pd.Series] = {}
    rows = []
    for _, call in features_df.iterrows():
        t = call["ticker"]
        if t not in prices:
            continue
        if t not in ret_by_ticker:
            ret_by_ticker[t] = daily_returns(prices[t])
        ev = compute_event(ret_by_ticker[t], mkt_ret, call["call_date"])
        if ev is None:
            continue
        rows.append({"call_id": call["call_id"], "ticker": t,
                     "call_date": call["call_date"], **ev})

    es = pd.DataFrame(rows)
    log.info("Event study: %d/%d calls had sufficient price data",
             len(es), len(features_df))
    if save and not es.empty:
        es.to_parquet(config.EVENT_STUDY_PARQUET, index=False)
    return es


# --------------------------------------------------------------------------- #
# Significance testing
# --------------------------------------------------------------------------- #
def car_significance(df: pd.DataFrame, car_col: str) -> dict:
    """One-sample t-test of H0: mean CAR = 0."""
    vals = df[car_col].dropna().values
    if len(vals) < 3:
        return {"n": len(vals), "mean_car": float("nan"), "std_car": float("nan"),
                "t_stat": float("nan"), "p_value": float("nan")}
    t_stat, p_val = stats.ttest_1samp(vals, 0.0)
    return {
        "n": int(len(vals)),
        "mean_car": float(np.mean(vals)),
        "std_car": float(np.std(vals, ddof=1)),
        "t_stat": float(t_stat),
        "p_value": float(p_val),
    }


def add_terciles(df: pd.DataFrame, score_col: str, label: str = "tercile") -> pd.DataFrame:
    """Label each row Low/Mid/High by tercile of `score_col`."""
    df = df.copy()
    try:
        df[label] = pd.qcut(df[score_col], 3, labels=["Low", "Mid", "High"], duplicates="drop")
    except (ValueError, IndexError):
        df[label] = "All"
    return df


def significance_by_group(df: pd.DataFrame, car_col: str, group_col: str) -> pd.DataFrame:
    rows = []
    for g, sub in df.groupby(group_col, observed=True):
        stats_d = car_significance(sub, car_col)
        stats_d["group"] = g
        rows.append(stats_d)
    return pd.DataFrame(rows).set_index("group")
