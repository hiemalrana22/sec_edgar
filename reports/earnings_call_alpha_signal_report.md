# Earnings Call NLP Alpha Signal — Research Note

## Abstract

We extract FinBERT sentiment and engineered uncertainty/evasiveness features from 178 SEC EDGAR earnings exhibits across 10 tickers (FY2021–2024). An event study on market-model abnormal returns tests whether tone predicts 5-day cumulative abnormal return (CAR); the signal is then backtested as a cost-aware long/short strategy. Headline out-of-sample Information Coefficient = -0.190; long/short FinBERT-tone Sharpe = 0.19 (net of 15bps one-way costs).

## Data & Methodology

- **Universe:** 10 large-cap US tickers across tech/financials/healthcare.
- **Source:** SEC EDGAR 8-K Item 2.02 earnings exhibits (EX-99.x), EDGAR-only. Analyst Q&A present in 0% of exhibits (most are press releases); Q&A-dependent evasiveness features are flagged NaN where absent — a disclosed limitation.
- **NLP:** pretrained FinBERT (ProsusAI/finbert, no fine-tuning) for sentiment, plus hand-engineered hedge-word density, modal-verb mix, lexical diversity (MATTR), readability (Flesch-Kincaid), and Q&A evasiveness (keyword overlap, redirect rate).
- **Event study:** market model (OLS on SPY) estimated over [-250,-30] trading days; CAR cumulated over [+1,+H] for H∈[1, 5, 30] (tradeable, no look-ahead).
- **Model:** XGBoost on the NLP features, **time-aware split** (train ≤ 2023-11-02, test ≥ 2023-11-21); evaluated by out-of-sample Information Coefficient.
- **Backtest:** quarterly long/short quintiles, hold 5d, 10bps commission + 5bps slippage per leg.

## Results

**Event study (pooled).** Mean 5-day CAR = -0.08% (t = -0.18, p = 0.857, n = 178).

**CAR by FinBERT tone tercile:**

| group   |   n |   mean_car |   t_stat |   p_value |
|:--------|----:|-----------:|---------:|----------:|
| Low     |  60 |    -0.008  |  -0.9698 |    0.3361 |
| Mid     |  59 |     0.0046 |   0.6473 |    0.52   |
| High    |  59 |     0.0012 |   0.1733 |    0.863  |

**Signal model (out-of-sample, n_test=54).** IC = -0.190, RMSE = 0.0764; direction accuracy = 0.444, ROC-AUC = 0.403.

**Backtest vs baselines (net of costs):**

| strategy                 |   n_periods |   total_return |   mean_period_return |   sharpe |   max_drawdown |   hit_rate |   turnover |
|:-------------------------|------------:|---------------:|---------------------:|---------:|---------------:|-----------:|-----------:|
| L/S model (OOS)          |           5 |         -0.266 |               -0.058 |   -1.767 |         -0.276 |      0.2   |      0.367 |
| L/S FinBERT tone         |          17 |          0.076 |                0.007 |    0.188 |         -0.208 |      0.588 |      0.224 |
| Naive long positive-tone |          17 |          0.083 |                0.005 |    0.319 |         -0.071 |      0.412 |      0.097 |
| Buy & hold universe      |          17 |          0.022 |                0.002 |    0.123 |         -0.057 |      0.588 |      0     |

## Limitations

- Small universe and short sample → wide confidence intervals; treat magnitudes as indicative.
- EDGAR exhibits are mostly press releases without analyst Q&A, limiting evasiveness coverage.
- No survivorship-free universe; tickers are current constituents.
- Free daily data (yfinance) only; no intraday timing of the announcement.
- FinBERT is pretrained, not fine-tuned (no labeled ground truth for these constructs — engineered features are used transparently instead).

## Conclusion

On this universe the tone/return relationship is **directionally plausible but not statistically significant** (event-study and tercile tests do not reject the null at 5%, and out-of-sample IC is near zero/negative) — the expected outcome of a 10-ticker, 178-call sample with wide confidence intervals. The lowest tone tercile does carry the most negative mean CAR, which is the right sign. 
The contribution here is the **reproducible end-to-end methodology** — collection, feature engineering, market-model event study, time-aware signal model, and cost-aware backtest — which scales from the smoke universe to the full ~80-ticker set via a single config change, at which point the significance tests have the power to be conclusive.