"""
SEC EDGAR client.

Responsibilities (Phase 1):
  * Resolve ticker -> CIK (cached company_tickers.json).
  * Walk a company's full 8-K submission history.
  * Keep only 8-Ks tagged with Item 2.02 ("Results of Operations and Financial
    Condition") -- i.e. earnings releases.
  * Locate and download the EX-99.x earnings exhibit (the press release /
    prepared-remarks text) for each such filing.

We deliberately stick to EDGAR-native documents only (no third-party transcript
scraping), which is 100% legally clean. The trade-off -- most 8-K exhibits are
press releases without the analyst Q&A -- is handled downstream by the parser
(Q&A features are flagged NaN where no Q&A section exists) and disclosed as a
limitation in the report.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import date
from typing import Iterable

import config
from src.utils.logging_config import get_logger
from src.utils.rate_limiter import RateLimiter, build_session

log = get_logger(__name__)

_session = None
_limiter: RateLimiter | None = None
_CIK_MAP: dict[str, int] | None = None

# Matches the many real-world EX-99 exhibit filenames: ex99.htm, ex-99_1.htm,
# ex991.htm, exhibit991.htm, a2024q2exhibit991.htm, q4ex991.htm, ...
# The optional trailing digit (group 1) distinguishes EX-99.1 from EX-99.2.
_EX99_NAME_RE = re.compile(r"ex(?:hibit)?[\s._\-]?99[\s._\-]?(\d)?", re.IGNORECASE)
# Fallback: press-release / earnings-release named exhibits.
_PRESS_NAME_RE = re.compile(r"(press[\s_\-]?release|earnings[\s_\-]?release|earnings[\s_\-]?press)", re.IGNORECASE)
_EXHIBIT_EXT = (".htm", ".html", ".txt")


@dataclass
class EarningsFiling:
    ticker: str
    cik: int
    accession: str           # dashed form, e.g. 0000320193-24-000123
    form: str
    filing_date: str         # YYYY-MM-DD (proxy for the call/event date)
    report_date: str         # period of report, YYYY-MM-DD (may be "")
    items: str               # e.g. "2.02,9.01"
    primary_doc: str
    fiscal_label: str        # e.g. "2024Q3" derived from report_date

    @property
    def accession_nodash(self) -> str:
        return self.accession.replace("-", "")


# --------------------------------------------------------------------------- #
# Low-level HTTP
# --------------------------------------------------------------------------- #
def _ensure_session():
    global _session, _limiter
    if _session is None:
        _session = build_session(config.SEC_USER_AGENT, config.SEC_MAX_RETRIES)
        _limiter = RateLimiter(config.SEC_MAX_REQ_PER_SEC)
    return _session, _limiter


def _get(url: str, *, params: dict | None = None, as_json: bool = False):
    session, limiter = _ensure_session()
    limiter.wait()
    resp = session.get(url, params=params, timeout=config.SEC_TIMEOUT)
    resp.raise_for_status()
    return resp.json() if as_json else resp.text


# --------------------------------------------------------------------------- #
# Ticker -> CIK
# --------------------------------------------------------------------------- #
def load_ticker_cik_map(force: bool = False) -> dict[str, int]:
    """Map upper-case ticker -> integer CIK, cached to disk."""
    global _CIK_MAP
    if _CIK_MAP is not None and not force:
        return _CIK_MAP
    cache = config.CACHE_DIR / "ticker_cik_map.json"
    if cache.exists() and not force:
        _CIK_MAP = json.loads(cache.read_text())
        return _CIK_MAP
    log.info("Fetching SEC company_tickers.json ...")
    data = _get(config.TICKER_MAP_URL, as_json=True)
    mapping = {row["ticker"].upper(): int(row["cik_str"]) for row in data.values()}
    cache.write_text(json.dumps(mapping))
    _CIK_MAP = mapping
    return mapping


def get_cik(ticker: str) -> int | None:
    return load_ticker_cik_map().get(ticker.upper())


# --------------------------------------------------------------------------- #
# Submission history
# --------------------------------------------------------------------------- #
def _iter_submission_blocks(cik: int) -> Iterable[dict]:
    """Yield the `filings.recent` block plus any paginated older blocks."""
    main = _get(config.SUBMISSIONS_URL.format(cik=cik), as_json=True)
    yield main["filings"]["recent"]
    for extra in main["filings"].get("files", []):
        url = f"https://data.sec.gov/submissions/{extra['name']}"
        try:
            yield _get(url, as_json=True)
        except Exception as exc:  # pragma: no cover - network resilience
            log.warning("Could not fetch extra submission file %s: %s", extra["name"], exc)


def _fiscal_label(report_date: str, filing_date: str) -> str:
    """Calendar-quarter label from the period of report (fallback: filing date)."""
    src = report_date or filing_date
    try:
        d = date.fromisoformat(src)
    except ValueError:
        return ""
    q = (d.month - 1) // 3 + 1
    return f"{d.year}Q{q}"


def find_earnings_filings(ticker: str) -> list[EarningsFiling]:
    """All 8-K Item-2.02 earnings filings for `ticker` within the config window."""
    cik = get_cik(ticker)
    if cik is None:
        log.warning("No CIK for ticker %s", ticker)
        return []

    out: list[EarningsFiling] = []
    seen: set[str] = set()
    for block in _iter_submission_blocks(cik):
        forms = block.get("form", [])

        def col(key: str, i: int) -> str:
            """Safe parallel-array access: SEC arrays are co-indexed but we never
            want a short/ragged block to raise IndexError and drop the ticker."""
            arr = block.get(key, [])
            return arr[i] if i < len(arr) else ""

        for i, form in enumerate(forms):
            if form != "8-K":
                continue
            items = col("items", i)
            if "2.02" not in items:
                continue
            filing_date = col("filingDate", i)
            if not (config.DATE_START <= filing_date <= config.DATE_END):
                continue
            accession = col("accessionNumber", i)
            if not accession or accession in seen:
                continue
            seen.add(accession)
            report_date = col("reportDate", i)
            out.append(
                EarningsFiling(
                    ticker=ticker.upper(),
                    cik=cik,
                    accession=accession,
                    form=form,
                    filing_date=filing_date,
                    report_date=report_date,
                    items=items,
                    primary_doc=col("primaryDocument", i),
                    fiscal_label=_fiscal_label(report_date, filing_date),
                )
            )
    out.sort(key=lambda f: f.filing_date)
    log.info("%s: found %d earnings (8-K Item 2.02) filings", ticker, len(out))
    return out


# --------------------------------------------------------------------------- #
# Exhibit discovery & download
# --------------------------------------------------------------------------- #
def _filing_index(filing: EarningsFiling) -> dict:
    url = f"{config.ARCHIVES_BASE}/{filing.cik}/{filing.accession_nodash}/index.json"
    return _get(url, as_json=True)


def _rank_exhibit(name: str) -> tuple[int, int]:
    """
    Lower rank = better candidate for the earnings press release.
    Prefer EX-99.1, then EX-99.2, then any EX-99.*, then press/earnings-release
    named files; prefer HTML over txt. The index.json `type` field is just an
    icon name on EDGAR, so we rank purely on the filename.
    """
    name_l = name.lower()
    m = _EX99_NAME_RE.search(name_l)
    if m:
        sub = m.group(1)
        primary = 0 if sub == "1" else 1 if sub == "2" else 2
    elif _PRESS_NAME_RE.search(name_l):
        primary = 3
    else:
        primary = 9
    ext_pref = 0 if name_l.endswith((".htm", ".html")) else 1
    return (primary, ext_pref)


def pick_earnings_exhibit(index_json: dict) -> str | None:
    """Choose the best EX-99.x document filename from a filing's index.json."""
    items = index_json.get("directory", {}).get("item", [])
    candidates = []
    for it in items:
        name = it.get("name", "")
        nl = name.lower()
        if not nl.endswith(_EXHIBIT_EXT) or _EXCLUDE_NAME_RE.search(nl):
            continue  # skip index/XBRL/boilerplate files outright
        rank = _rank_exhibit(name)
        if rank[0] < 9:  # only keep plausible EX-99 / press-release exhibits
            candidates.append((rank, name))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


# Boilerplate / non-document files that are never the earnings release.
_EXCLUDE_NAME_RE = re.compile(
    r"(-index|index-headers|filingsummary|metalinks|financial_report|^r\d+\.htm)",
    re.IGNORECASE,
)
# Filenames that hint at an earnings document even without an EX-99 / press tag.
_EARNINGS_HINT_RE = re.compile(
    r"(\bpr\b|press|release|results|earnings|commentary|q\d|fy\d)", re.IGNORECASE
)
_EARN_KEYWORDS = (
    "revenue", "net income", "per share", "gross margin", "earnings", "quarter",
    "operating income", "guidance", "fiscal", "billion", "million",
)


def _quick_text(html: str) -> str:
    """Cheap tag strip used only to score candidate documents."""
    if "<" in html:
        html = re.sub(r"(?is)<(script|style).*?</\1>", " ", html)
        html = re.sub(r"(?s)<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", html)


def _earnings_text_score(text: str) -> float:
    """Higher = more like an earnings release (keyword hits x sufficient length)."""
    low = text.lower()
    n_words = len(text.split())
    if n_words < 150:
        return 0.0
    hits = sum(low.count(k) for k in _EARN_KEYWORDS)
    has_currency = ("$" in text) or ("usd" in low)
    return hits * min(n_words, 4000) / 1000.0 * (1.5 if has_currency else 1.0)


def _generic_candidates(index_json: dict, filing: EarningsFiling) -> list[str]:
    """Plausible document filenames to content-test when no exhibit is named clearly."""
    items = index_json.get("directory", {}).get("item", [])
    acc = filing.accession_nodash
    cands = []
    for it in items:
        name = it.get("name", "")
        nl = name.lower()
        if not nl.endswith((".htm", ".html")):
            continue
        if _EXCLUDE_NAME_RE.search(nl) or acc in nl:
            continue
        prior = 0 if _EARNINGS_HINT_RE.search(nl) else 1  # hinted names first
        cands.append((prior, name))
    cands.sort(key=lambda x: x[0])
    return [n for _, n in cands][:5]


def fetch_exhibit_html(filing: EarningsFiling) -> tuple[str | None, str | None]:
    """
    Return (raw_html, exhibit_url) for the earnings exhibit.

    Strategy: first try a recognizably-named EX-99 / press-release file; if none,
    fall back to fetching the few plausible documents and picking the one whose
    text actually reads like an earnings release. Handles inconsistent EDGAR
    naming (e.g. NVDA's `q2fy25pr.htm`).
    """
    try:
        index_json = _filing_index(filing)
    except Exception as exc:  # pragma: no cover
        log.warning("Index fetch failed for %s/%s: %s", filing.ticker, filing.accession, exc)
        return None, None

    base = f"{config.ARCHIVES_BASE}/{filing.cik}/{filing.accession_nodash}"
    exhibit = pick_earnings_exhibit(index_json)
    if exhibit is not None:
        url = f"{base}/{exhibit}"
        try:
            return _get(url), url
        except Exception as exc:  # pragma: no cover
            log.warning("Exhibit fetch failed %s: %s", url, exc)

    # Content-based fallback.
    best, best_score, best_url = None, 0.0, None
    for name in _generic_candidates(index_json, filing):
        url = f"{base}/{name}"
        try:
            html = _get(url)
        except Exception:  # pragma: no cover
            continue
        score = _earnings_text_score(_quick_text(html))
        if score > best_score:
            best, best_score, best_url = html, score, url
    if best is not None and best_score >= 5.0:
        return best, best_url
    log.info("%s %s: no earnings exhibit found", filing.ticker, filing.fiscal_label)
    return None, None


def filing_to_dict(filing: EarningsFiling) -> dict:
    return asdict(filing)
