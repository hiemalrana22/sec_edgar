"""
Phase 5: cost-aware backtest.

Each calendar quarter we rank that quarter's earnings calls by a signal, go long
the top quintile and short the bottom quintile (equal-weighted, dollar-neutral),
hold each name for the target horizon, and realize its raw forward return. Net of
transaction costs we compute Sharpe, max drawdown, hit rate, and turnover, and
compare against two baselines:

  * buy-and-hold the universe (long everything each quarter),
  * a naive "go long positive-tone names" rule.

The headline signal is the validated FinBERT tone score (a zero-parameter factor,
so there is no in-sample overfitting); the model's out-of-sample predicted CAR
can be passed instead via `signal_col`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src.backtest import costs as cost_model
from src.utils.logging_config import get_logger

log = get_logger(__name__)


def _quarter(dates: pd.Series) -> pd.Series:
    return pd.to_datetime(dates).dt.to_period("Q")


def _sharpe(returns: np.ndarray, periods_per_year: int = config.REBALANCES_PER_YEAR) -> float:
    if len(returns) < 2 or np.std(returns, ddof=1) == 0:
        return float("nan")
    return float(np.mean(returns) / np.std(returns, ddof=1) * np.sqrt(periods_per_year))


def _max_drawdown(equity: np.ndarray) -> float:
    peak = np.maximum.accumulate(equity)
    return float(np.min(equity / peak - 1.0)) if len(equity) else float("nan")


def _equity_curve(period_returns: list[float]) -> np.ndarray:
    return np.cumprod(1.0 + np.asarray(period_returns, dtype="float64"))


def _turnover(holdings: list[set]) -> float:
    """Average fraction of the book replaced between consecutive periods."""
    if len(holdings) < 2:
        return float("nan")
    changes = []
    for prev, cur in zip(holdings[:-1], holdings[1:]):
        union = prev | cur
        if union:
            changes.append(len(cur - prev) / len(union))
    return float(np.mean(changes)) if changes else float("nan")


def _metrics(name: str, periods: list, period_returns: list[float],
             holdings: list[set]) -> dict:
    pr = np.asarray(period_returns, dtype="float64")
    equity = _equity_curve(period_returns)
    return {
        "strategy": name,
        "n_periods": len(pr),
        "total_return": float(equity[-1] - 1.0) if len(equity) else float("nan"),
        "mean_period_return": float(np.mean(pr)) if len(pr) else float("nan"),
        "sharpe": _sharpe(pr),
        "max_drawdown": _max_drawdown(equity),
        "hit_rate": float(np.mean(pr > 0)) if len(pr) else float("nan"),
        "turnover": _turnover(holdings),
        "_periods": [str(p) for p in periods],
        "_period_returns": pr.tolist(),
        "_equity": equity.tolist(),
    }


def run_long_short(df: pd.DataFrame, signal_col: str = "finbert_sentiment",
                   horizon: int = config.TARGET_HORIZON, quantile: float = config.QUANTILE,
                   name: str | None = None) -> dict:
    ret_col = f"raw_{horizon}"
    work = df[["ticker", "call_date", signal_col, ret_col]].dropna().copy()
    work["q"] = _quarter(work["call_date"])
    spread_cost = cost_model.long_short_cost()

    periods, period_returns, holdings = [], [], []
    for q, sub in work.groupby("q"):
        if len(sub) < 5:  # need enough names to form quintiles
            continue
        n = max(1, int(np.ceil(len(sub) * quantile)))
        ranked = sub.sort_values(signal_col)
        shorts = ranked.head(n)
        longs = ranked.tail(n)
        gross = longs[ret_col].mean() - shorts[ret_col].mean()
        net = gross - spread_cost
        periods.append(q)
        period_returns.append(net)
        holdings.append(set(longs["ticker"]) | set("S_" + shorts["ticker"]))
    return _metrics(name or f"L/S {signal_col}", periods, period_returns, holdings)


def run_buy_and_hold(df: pd.DataFrame, horizon: int = config.TARGET_HORIZON) -> dict:
    ret_col = f"raw_{horizon}"
    work = df[["ticker", "call_date", ret_col]].dropna().copy()
    work["q"] = _quarter(work["call_date"])
    rt_cost = cost_model.long_only_cost()
    periods, period_returns, holdings = [], [], []
    for q, sub in work.groupby("q"):
        if sub.empty:
            continue
        periods.append(q)
        period_returns.append(sub[ret_col].mean() - rt_cost)
        holdings.append(set(sub["ticker"]))
    return _metrics("Buy & hold universe", periods, period_returns, holdings)


def run_naive_sentiment(df: pd.DataFrame, signal_col: str = "finbert_sentiment",
                        horizon: int = config.TARGET_HORIZON) -> dict:
    """Baseline: go long every name with positive tone (long-only)."""
    ret_col = f"raw_{horizon}"
    work = df[["ticker", "call_date", signal_col, ret_col]].dropna().copy()
    work["q"] = _quarter(work["call_date"])
    rt_cost = cost_model.long_only_cost()
    periods, period_returns, holdings = [], [], []
    for q, sub in work.groupby("q"):
        longs = sub[sub[signal_col] > 0]
        if longs.empty:
            continue
        periods.append(q)
        period_returns.append(longs[ret_col].mean() - rt_cost)
        holdings.append(set(longs["ticker"]))
    return _metrics("Naive long positive-tone", periods, period_returns, holdings)


def compare(results: list[dict]) -> pd.DataFrame:
    cols = ["strategy", "n_periods", "total_return", "mean_period_return",
            "sharpe", "max_drawdown", "hit_rate", "turnover"]
    return pd.DataFrame([{k: r[k] for k in cols} for r in results]).set_index("strategy")
