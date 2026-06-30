"""Unit tests for the market-model event study on synthetic price data."""
import numpy as np
import pandas as pd

from src.market import event_study as es


def _synthetic_returns(n=400, beta=1.3, alpha=0.0002, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    mkt = pd.Series(rng.normal(0.0003, 0.01, n), index=dates, name="ret")
    noise = rng.normal(0, 0.005, n)
    stock = pd.Series(alpha + beta * mkt.values + noise, index=dates, name="ret")
    return stock, mkt


def test_market_model_recovers_beta():
    stock, mkt = _synthetic_returns(beta=1.3, alpha=0.0002)
    alpha, beta, n = es.estimate_market_model(stock, mkt)
    assert n > 300
    assert abs(beta - 1.3) < 0.15
    assert abs(alpha - 0.0002) < 0.002


def test_compute_event_returns_cars():
    stock, mkt = _synthetic_returns(n=400)
    event_date = stock.index[300]
    ev = es.compute_event(stock, mkt, event_date, horizons=(1, 5, 30))
    assert ev is not None
    for h in (1, 5, 30):
        assert f"car_{h}" in ev
    assert ev["n_est_obs"] >= 60


def test_compute_event_insufficient_history_returns_none():
    stock, mkt = _synthetic_returns(n=400)
    ev = es.compute_event(stock, mkt, stock.index[5])  # not enough pre-window
    assert ev is None


def test_car_significance_on_positive_shift():
    df = pd.DataFrame({"car_5": np.r_[np.full(40, 0.01), np.full(40, 0.012)]})
    out = es.car_significance(df, "car_5")
    assert out["n"] == 80
    assert out["mean_car"] > 0
    assert out["p_value"] < 0.05


def test_add_terciles_labels():
    df = pd.DataFrame({"s": np.arange(30), "car_5": np.random.randn(30)})
    out = es.add_terciles(df, "s", "t")
    assert set(out["t"].unique()).issubset({"Low", "Mid", "High"})
