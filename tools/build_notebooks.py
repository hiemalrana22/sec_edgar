"""
Generate the five analysis notebooks under notebooks/ from code templates.

The notebooks are intentionally thin: heavy logic lives in `src/` (tested), and
each notebook loads the parquet artifacts produced by run_pipeline.py and renders
the analysis. Run `python tools/build_notebooks.py` after editing a template.
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(exist_ok=True)

_HEADER = (
    "import sys, os\n"
    "sys.path.insert(0, os.path.abspath('..'))\n"
    "import pandas as pd, numpy as np\n"
    "import matplotlib.pyplot as plt\n"
    "import config\n"
    "pd.set_option('display.float_format', lambda v: f'{v:,.4f}')"
)


def _nb(cells):
    nb = new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {
        "display_name": "Python (earnings_alpha)",
        "language": "python",
        "name": "python3",
    }
    return nb


NOTEBOOKS = {
    "01_data_collection_eda": [
        ("md", "# 01 — Data Collection & EDA\n\n"
               "Universe coverage, transcript-availability rate, missingness, and the "
               "date distribution of collected SEC EDGAR earnings exhibits. Run "
               "`python run_pipeline.py --smoke --phases 1` first."),
        ("code", _HEADER),
        ("code",
         "from src.scraping.transcript_parser import load_call_records\n"
         "cov = pd.read_parquet(config.PROCESSED_DIR/'coverage.parquet')\n"
         "print('Status counts:'); print(cov['status'].value_counts())\n"
         "avail = cov['status'].isin(['ok','cached']).mean()\n"
         "print(f'\\nTranscript availability rate: {avail:.0%}')"),
        ("code",
         "ok = cov.assign(ok=cov['status'].isin(['ok','cached']))\n"
         "ax = ok.groupby('ticker')['ok'].mean().sort_values().plot.barh(\n"
         "    figsize=(7,4), color='#1f3a5f', title='Availability rate by ticker')\n"
         "ax.set_xlabel('fraction with exhibit'); plt.tight_layout(); plt.show()"),
        ("code",
         "recs = load_call_records()\n"
         "df = pd.DataFrame([{ 'ticker':r['ticker'],'date':pd.to_datetime(r['call_date']),\n"
         "    'n_words':r['n_words'],'has_qa':r['has_qa']} for r in recs])\n"
         "print('Total calls:', len(df), '| tickers:', df.ticker.nunique())\n"
         "print('With analyst Q&A:', int(df.has_qa.sum()), f'({df.has_qa.mean():.0%})')\n"
         "df['n_words'].describe().to_frame('words_per_call')"),
        ("code",
         "q = df.assign(q=df['date'].dt.to_period('Q').astype(str)).groupby('q').size()\n"
         "q.plot.bar(figsize=(10,3), color='#2a9d8f', title='Calls per calendar quarter')\n"
         "plt.tight_layout(); plt.show()"),
    ],
    "02_finbert_feature_validation": [
        ("md", "# 02 — FinBERT & Feature Validation\n\n"
               "Sanity-check that FinBERT sentiment correlates with naive keyword "
               "sentiment, inspect feature distributions, and spot-check extremes."),
        ("code", _HEADER),
        ("code",
         "f = pd.read_parquet(config.NLP_FEATURES_PARQUET)\n"
         "print(f.shape); f[['ticker','fiscal_label','finbert_sentiment',\n"
         "    'uncertainty_score','kw_net_sentiment']].head()"),
        ("code",
         "corr = f['finbert_sentiment'].corr(f['kw_net_sentiment'])\n"
         "f.plot.scatter('kw_net_sentiment','finbert_sentiment', figsize=(6,5),\n"
         "    color='#1f3a5f', alpha=0.6, title=f'FinBERT vs keyword sentiment (r={corr:.2f})')\n"
         "plt.tight_layout(); plt.show()"),
        ("code",
         "cols=['finbert_sentiment','uncertainty_score','hedge_density','mattr','flesch_kincaid']\n"
         "f[cols].describe().T"),
        ("code",
         "print('Most positive call:');\n"
         "print(f.loc[f.finbert_sentiment.idxmax(), ['ticker','fiscal_label','finbert_sentiment']])\n"
         "print('\\nMost negative call:');\n"
         "print(f.loc[f.finbert_sentiment.idxmin(), ['ticker','fiscal_label','finbert_sentiment']])"),
    ],
    "03_event_study": [
        ("md", "# 03 — Event Study\n\n"
               "Market-model abnormal returns. Tests H0: mean CAR = 0 (pooled and by "
               "FinBERT tone tercile). CAR is cumulated over [t0+1, t0+H] so it is tradeable."),
        ("code", _HEADER),
        ("code",
         "from src.market import event_study as es\n"
         "ds = pd.read_parquet(config.DATASET_PARQUET)\n"
         "car=config.TARGET_CAR_COL\n"
         "print(es.car_significance(ds, car))"),
        ("code",
         "w = es.add_terciles(ds.dropna(subset=[car,'finbert_sentiment']), 'finbert_sentiment','tone')\n"
         "es.significance_by_group(w, car, 'tone')[['n','mean_car','t_stat','p_value']].round(4)"),
        ("code",
         "ax=(ds[car]*100).plot.hist(bins=30, figsize=(7,4), color='#1f3a5f', alpha=0.85,\n"
         "    title=f'{config.TARGET_HORIZON}-day CAR distribution')\n"
         "ax.axvline(ds[car].mean()*100, color='#c1440e', ls='--'); ax.set_xlabel('CAR %')\n"
         "plt.tight_layout(); plt.show()"),
    ],
    "04_signal_model": [
        ("md", "# 04 — Signal Model\n\n"
               "XGBoost predicts 5-day CAR (regression) and its sign (classification) "
               "with a **time-aware** split. Evaluated by out-of-sample Information Coefficient."),
        ("code", _HEADER),
        ("code",
         "from src.modeling.signal_model import build_dataset, train_signal_model\n"
         "ds = build_dataset(save=False)\n"
         "res = train_signal_model(ds)\n"
         "print('OOS regression:', {k:round(v,4) for k,v in res['reg_metrics'].items()})\n"
         "print('OOS classification:', {k:round(v,4) for k,v in res['cls_metrics'].items()})"),
        ("code",
         "res['importance'].head(15).sort_values().plot.barh(figsize=(7,5), color='#1f3a5f',\n"
         "    title='Top-15 feature importance'); plt.tight_layout(); plt.show()"),
        ("code",
         "res['predictions'].head(10)"),
    ],
    "05_backtest_results": [
        ("md", "# 05 — Backtest Results\n\n"
               "Cost-aware quarterly long/short quintile portfolio on the FinBERT tone "
               "signal vs a naive long-positive-tone rule and buy-and-hold."),
        ("code", _HEADER),
        ("code",
         "from src.backtest.strategy import run_long_short, run_naive_sentiment, run_buy_and_hold, compare\n"
         "ds = pd.read_parquet(config.DATASET_PARQUET)\n"
         "res = [run_long_short(ds, 'finbert_sentiment', name='L/S FinBERT tone'),\n"
         "       run_naive_sentiment(ds), run_buy_and_hold(ds)]\n"
         "compare(res).round(3)"),
        ("code",
         "for r in res:\n"
         "    if r['_equity']:\n"
         "        plt.plot(r['_equity'], marker='o', ms=3, label=r['strategy'])\n"
         "plt.axhline(1.0, color='k', lw=0.6); plt.legend(); plt.title('Growth of $1 (net of costs)')\n"
         "plt.xlabel('quarter'); plt.tight_layout(); plt.show()"),
    ],
}


def main():
    for name, cells in NOTEBOOKS.items():
        nb_cells = []
        for kind, src in cells:
            nb_cells.append(new_markdown_cell(src) if kind == "md" else new_code_cell(src))
        nbf.write(_nb(nb_cells), NB_DIR / f"{name}.ipynb")
        print("wrote", NB_DIR / f"{name}.ipynb")


if __name__ == "__main__":
    sys.exit(main())
