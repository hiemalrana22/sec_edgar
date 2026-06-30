"""
Phase 2 orchestration: turn raw call records into one feature row per call.

Combines:
  * FinBERT sentiment on the prepared remarks (and on the Q&A answers if present),
  * engineered uncertainty / evasiveness / style features,
  * naive keyword sentiment (for validation),
  * quarter-over-quarter momentum (delta vs the same ticker's previous call).

Output -> data/processed/nlp_features.parquet (one row per call).
"""
from __future__ import annotations

import pandas as pd

import config
from src.nlp import linguistic_features as lf
from src.nlp.finbert_scorer import FinBERTScorer
from src.scraping.transcript_parser import load_call_records, make_call_id
from src.utils.logging_config import get_logger

log = get_logger(__name__)


def _row_for_record(record: dict, scorer: FinBERTScorer) -> dict:
    prepared = record.get("prepared_remarks") or record.get("full_text", "")
    qa_pairs = record.get("qa_pairs", [])

    fb = scorer.score_text(prepared)
    unc = lf.uncertainty_features(prepared)
    sty = lf.style_features(prepared)
    eva = lf.evasiveness_features(qa_pairs)
    kw = lf.keyword_sentiment(prepared)

    # Q&A-answer sentiment (only when Q&A exists).
    if qa_pairs:
        answers = " ".join(p.get("answer", "") for p in qa_pairs)
        fb_qa = scorer.score_text(answers)["finbert_sentiment"]
    else:
        fb_qa = float("nan")

    row = {
        "call_id": make_call_id(record["ticker"], record.get("fiscal_label"),
                                record["filing_date"], record["accession"]),
        "ticker": record["ticker"],
        "sector": config.TICKER_SECTOR.get(record["ticker"], "unknown"),
        "fiscal_label": record.get("fiscal_label", ""),
        "call_date": pd.to_datetime(record["call_date"]),
        "accession": record["accession"],
        "n_words": record.get("n_words", 0),
        "has_qa": record.get("has_qa", False),
        "finbert_sentiment_qa": fb_qa,
        **fb,
        **unc,
        **sty,
        **eva,
        **kw,
    }
    return row


def build_features(save: bool = True) -> pd.DataFrame:
    records = load_call_records()
    if not records:
        log.warning("No transcript records found -- run Phase 1 first.")
        return pd.DataFrame()
    scorer = FinBERTScorer()
    rows = []
    for i, rec in enumerate(records, 1):
        rows.append(_row_for_record(rec, scorer))
        if i % 25 == 0:
            log.info("Scored %d/%d calls", i, len(records))
            scorer.flush()
    scorer.flush()

    df = pd.DataFrame(rows).sort_values(["ticker", "call_date"]).reset_index(drop=True)

    # Quarter-over-quarter momentum within each ticker.
    df["delta_sentiment"] = df.groupby("ticker")["finbert_sentiment"].diff()
    df["delta_uncertainty"] = df.groupby("ticker")["uncertainty_score"].diff()
    df["delta_evasiveness"] = df.groupby("ticker")["qa_evasiveness_score"].diff()

    if save:
        df.to_parquet(config.NLP_FEATURES_PARQUET, index=False)
        log.info("Wrote %d feature rows -> %s", len(df), config.NLP_FEATURES_PARQUET)
    return df


# Columns the downstream model is allowed to use as predictors.
FEATURE_COLUMNS = [
    "finbert_sentiment", "finbert_pos", "finbert_neg", "finbert_neu",
    "finbert_sentiment_qa",
    "hedge_density", "modal_density", "weak_modal_ratio", "uncertainty_score",
    "qa_mean_overlap", "qa_redirect_rate", "qa_mean_resp_ratio", "qa_evasiveness_score",
    "ttr", "mattr", "avg_sentence_len", "flesch_kincaid", "flesch_reading_ease",
    "kw_pos_density", "kw_neg_density", "kw_net_sentiment",
    "delta_sentiment", "delta_uncertainty", "delta_evasiveness",
    "n_words",
]
