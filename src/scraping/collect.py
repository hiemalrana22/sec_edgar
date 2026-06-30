"""
Phase 1 orchestration: collect earnings-call exhibits for a set of tickers and
persist one JSON record per call to data/raw/transcripts/.

Idempotent: filings already on disk are skipped, so re-runs only fetch new data.
"""
from __future__ import annotations

import pandas as pd

import config
from src.scraping import edgar_client as ec
from src.scraping import transcript_parser as tp
from src.utils.logging_config import get_logger

log = get_logger(__name__)


def _existing_accessions() -> set[str]:
    accs = set()
    for p in config.TRANSCRIPTS_DIR.glob("*.json"):
        # filename ends with the no-dash accession
        accs.add(p.stem.rsplit("_", 1)[-1])
    return accs


def collect_for_ticker(ticker: str, *, limit: int | None = None) -> list[dict]:
    """Download + parse all earnings exhibits for one ticker. Returns coverage rows."""
    rows: list[dict] = []
    existing = _existing_accessions()
    filings = ec.find_earnings_filings(ticker)
    if limit:
        filings = filings[-limit:]
    for f in filings:
        row = {
            "ticker": f.ticker,
            "fiscal_label": f.fiscal_label,
            "filing_date": f.filing_date,
            "accession": f.accession,
            "status": None,
            "has_qa": False,
            "n_words": 0,
        }
        if f.accession_nodash in existing:
            row["status"] = "cached"
            rows.append(row)
            continue
        html, url = ec.fetch_exhibit_html(f)
        if not html:
            row["status"] = "no_exhibit"
            rows.append(row)
            continue
        record = tp.parse_filing(f, html, url)
        if record["n_words"] < 150:
            # Too short to be a real earnings release (likely a stub/cover page).
            row["status"] = "too_short"
            row["n_words"] = record["n_words"]
            rows.append(row)
            continue
        tp.save_call_record(record)
        row["status"] = "ok"
        row["has_qa"] = record["has_qa"]
        row["n_words"] = record["n_words"]
        rows.append(row)
    return rows


def _preflight() -> None:
    """Fail fast with an actionable message if SEC rejects our User-Agent (403).

    SEC returns 403 for a missing/no-reply contact email. Without this probe a
    bad User-Agent silently turns into one 'Collection failed' per ticker.
    """
    try:
        ec.load_ticker_cik_map()
    except Exception as exc:
        if "403" in str(exc):
            raise RuntimeError(
                "SEC returned 403 Forbidden. Set a real contact email via\n"
                '  export SEC_USER_AGENT="your-app you@realdomain.com"\n'
                "(no-reply addresses such as *.noreply.github.com are rejected). "
                f"Current User-Agent: {config.SEC_USER_AGENT!r}"
            ) from exc
        raise


def collect_universe(tickers: list[str], *, limit: int | None = None) -> pd.DataFrame:
    """Collect across many tickers; returns a coverage DataFrame for the EDA notebook."""
    _preflight()
    all_rows: list[dict] = []
    for t in tickers:
        try:
            all_rows.extend(collect_for_ticker(t, limit=limit))
        except Exception as exc:  # pragma: no cover - keep going on per-ticker errors
            log.error("Collection failed for %s: %s", t, exc)
            all_rows.append({"ticker": t, "status": f"error:{exc}", "has_qa": False})
    df = pd.DataFrame(all_rows)
    if not df.empty:
        n_ok = (df["status"] == "ok").sum()
        n_cached = (df["status"] == "cached").sum()
        log.info(
            "Collection complete: %d new, %d cached, %d total rows across %d tickers",
            n_ok, n_cached, len(df), df["ticker"].nunique(),
        )
    return df
