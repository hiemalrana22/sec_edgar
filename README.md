# Earnings Call NLP Alpha Signal

Extract **tone, uncertainty, and evasiveness** signals from SEC EDGAR earnings
exhibits using **FinBERT + engineered linguistic features**, then test whether
those signals predict **abnormal stock returns** via a rigorous **event study**
and a **cost-aware long/short backtest**.

This is written as a reproducible quant-research pipeline, not a tutorial. Every
number in the report is produced by `run_pipeline.py`; nothing is hard-coded.

---

## Headline design decisions (and why)

| Decision | Rationale |
|---|---|
| **~80-ticker universe, FY2021–2024** (smoke run: 10 tickers) | Large enough for meaningful event-study significance, small enough to fully understand and debug solo. Not "10,000+" — that isn't credible from free EDGAR alone. |
| **EDGAR-only data source** | 100% legally clean. 8-K *Item 2.02* earnings exhibits (EX-99.x) are reliably available. Trade-off: most are press releases without analyst Q&A, so Q&A-dependent evasiveness features are flagged `NaN` where absent — disclosed, not hidden. |
| **Pretrained FinBERT, no fine-tuning** | No public labeled ground truth exists for "tone / uncertainty / evasiveness." Hand-engineered, transparent features on top of a pretrained domain model are *more* defensible than fine-tuning on weak self-labels. |
| **Market-model event study, tradeable CAR** | CAR cumulated over `[t0+1, t0+H]` so the signal is actually tradeable (enter at the announcement-day close — no look-ahead). |
| **Time-aware train/test split** | Train on earlier quarters, test on later ones. Never shuffle a time series. |
| **Explicit transaction costs** | 10 bps commission/spread + 5 bps slippage per leg. The detail that separates a real backtest from a toy. |

---

## Quick start

```bash
# 1. Create the environment (Python 3.11 + torch/transformers/xgboost/...)
conda env create -f environment.yml
conda activate earnings_alpha
# macOS only, if xgboost complains about libomp:
#   conda install -c conda-forge llvm-openmp

# 2. Run the whole pipeline end-to-end on the 10-ticker smoke universe
python run_pipeline.py --smoke

# 3. Or scale to the full ~80-ticker universe (long-running)
python run_pipeline.py

# Run individual phases (each writes a parquet, so runs are restartable)
python run_pipeline.py --smoke --phases 2 3 4 5 6   # skip re-collection
python run_pipeline.py --tickers AAPL MSFT NVDA      # custom universe
```

The SEC requires a descriptive `User-Agent` with a **real, reachable** contact
email and now returns `403 Forbidden` for no-reply addresses. Set one before
collecting (Phase 1):

```bash
export SEC_USER_AGENT="earnings-call-alpha-nlp you@realdomain.com"
```

Phase 1 runs a preflight check and fails fast with this hint if the address is
rejected.

Outputs land in `reports/`:
- `earnings_call_alpha_signal_report.pdf` — the quant research note (link this from a resume/portfolio).
- `earnings_call_alpha_signal_report.md` — the same content as markdown.
- `figures/*.png` — coverage, FinBERT validation, event study, feature importance, backtest.

### Interactive dashboard

```bash
streamlit run app.py        # opens http://localhost:8501
```

A read-only Streamlit dashboard over the pipeline artifacts — 7 tabs (Overview,
Data & Coverage, NLP Features, Event Study, Signal Model, Backtest, Report) with
sector/ticker/horizon filters. The event study and backtest **recompute live** as
you change filters. Run `run_pipeline.py` first so the artifacts exist.

### Deploy on Streamlit Community Cloud

The processed artifacts (`data/processed/*.parquet`, `reports/`) are committed, so
the dashboard renders on a fresh deploy without running the pipeline. Deploy in
one click:

1. Push to GitHub (done).
2. Go to **[share.streamlit.io](https://share.streamlit.io)** → *Create app* →
   *Deploy from GitHub*.
3. Repository `hiemalrana22/sec_edgar`, branch `main`, main file **`app.py`**.
4. (Advanced) Python 3.11+. Click **Deploy**.

Streamlit Cloud installs the slim `requirements.txt` (no torch/transformers), so
the build is fast. Quick-deploy link:
`https://share.streamlit.io/deploy?repository=hiemalrana22/sec_edgar&branch=main&mainModule=app.py`

> **Dependency files:** `requirements.txt` = slim app/deploy deps;
> `requirements-pipeline.txt` (and `environment.yml`) = full pipeline stack.

---

## Pipeline (six phases)

```
1 collect   SEC EDGAR 8-K Item 2.02 earnings exhibits   -> data/raw/transcripts/*.json
2 features  FinBERT sentiment + engineered NLP features -> data/processed/nlp_features.parquet
3 event     market-model abnormal returns (CAR 1/5/30d) -> data/processed/event_study.parquet
4 model     XGBoost signal, time-aware split, IC        -> data/processed/model_predictions.parquet
5 backtest  cost-aware long/short vs 2 baselines        -> data/processed/backtest_results.parquet
6 report    figures + markdown + PDF research note      -> reports/
```

### Feature families (`src/nlp/`)
- **Sentiment** — FinBERT (`ProsusAI/finbert`) positive/negative/neutral, length-weighted over 350-word chunks; scalar `finbert_sentiment = P(pos) − P(neg)`.
- **Uncertainty** — hedge-word density, modal-verb density, weak/strong modal mix (lexicons in [`src/nlp/lexicons.py`](src/nlp/lexicons.py)).
- **Evasiveness** (Q&A only) — analyst-question↔answer keyword overlap, redirect-phrase rate, answer/question length ratio.
- **Style** — lexical diversity (MATTR + TTR), avg sentence length, Flesch-Kincaid readability.
- **Momentum** — quarter-over-quarter deltas in sentiment / uncertainty / evasiveness.

---

## Project structure

```
config.py                 # universe, dates, paths, rate limits, event-study & cost params
run_pipeline.py           # end-to-end driver (phases 1–6)
src/
  scraping/   edgar_client.py, transcript_parser.py, collect.py
  nlp/        lexicons.py, finbert_scorer.py, linguistic_features.py, feature_pipeline.py
  market/     price_loader.py, event_study.py
  modeling/   signal_model.py, evaluation.py
  backtest/   strategy.py, costs.py
  report/     report.py
  utils/      rate_limiter.py, logging_config.py
notebooks/    01_data_collection_eda … 05_backtest_results
tests/        test_features.py, test_event_study.py
```

---

## Honesty guardrails

- **Report your real N.** The PDF prints the actual number of calls/tickers processed.
- **Event study** uses a market model (OLS on SPY over `[-250,-30]`); expected return = α + β·r_mkt.
- **No fine-tuning** is a deliberate, defensible choice (no labeled ground truth).
- **Never quote a Sharpe you didn't compute** — the backtest prints it net of costs vs baselines.
- **Limitations are disclosed**: small universe, EDGAR exhibits often lack Q&A, current-constituent universe (not survivorship-free), free daily data only.

## Tests
```bash
pytest -q          # pure-logic unit tests for features + event study (no network)
```
