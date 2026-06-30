"""
Turn a downloaded EX-99 exhibit (HTML or text) into a structured call record:

  * `prepared_remarks` -- the management monologue / press-release body.
  * `qa_pairs`         -- list of {analyst_question, management_answer} dicts,
                          present only when the exhibit is a full transcript that
                          contains an analyst Q&A section (uncommon on EDGAR).
  * `has_qa`           -- whether a Q&A section was detected.

Most EDGAR earnings exhibits are press releases without Q&A, so the parser is
built to degrade gracefully: it always yields clean prepared-remarks text and
simply reports `has_qa=False` when no Q&A is present.
"""
from __future__ import annotations

import json
import re
import unicodedata

from bs4 import BeautifulSoup

import config
from src.scraping.edgar_client import EarningsFiling, filing_to_dict
from src.utils.logging_config import get_logger

log = get_logger(__name__)

# Markers that indicate the start of an analyst Q&A section in a full transcript.
_QA_MARKERS = [
    r"question[-\s]and[-\s]answer session",
    r"questions?\s+and\s+answers?\s+session",
    r"q\s*&\s*a\s+session",
    r"\bquestion[-\s]and[-\s]answer\b",
]
_QA_MARKER_RE = re.compile("|".join(_QA_MARKERS), re.IGNORECASE)

# A speaker turn boundary in filed transcripts, e.g. "John Doe -- Analyst, XYZ".
# We require the em/en/double-dash delimiter (the filed-transcript standard) and
# NOT a bare colon, so labeled prose such as "Revenue:" or "Note:" is never
# mis-read as a new speaker (which would corrupt turn segmentation and Q&A pairs).
_SPEAKER_RE = re.compile(
    r"(?m)^[ \t]*(Operator|[A-Z][A-Za-z.'’-]+(?:\s+[A-Z][A-Za-z.'’-]+){0,3})[ \t]*(?:--|—|–)[ \t]*",
)
_ANALYST_HINT = re.compile(r"\b(analyst|research|securities|capital|partners|bank|llc|& co)\b", re.I)


def make_call_id(ticker: str, fiscal_label: str | None, filing_date: str, accession: str) -> str:
    """Canonical per-call identifier. Single source of truth so every producer of a
    call_id (saved record, parser, feature row) yields IDENTICAL strings and merges
    on call_id never silently drop rows."""
    return f"{ticker}_{fiscal_label or filing_date}_{accession.replace('-', '')}"


def html_to_text(html: str) -> str:
    """Strip HTML to readable text, dropping script/style and normalizing space."""
    if "<" not in html:  # already plain text
        return _normalize(html)
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "table"]):
        # Tables in press releases are financial statements -- keep their text but
        # flatten them so they don't pollute sentence-level features. We replace
        # with a single space-joined string rather than dropping entirely.
        tag.replace_with(" " + tag.get_text(" ", strip=True) + " ")
    text = soup.get_text("\n")
    return _normalize(text)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("\xa0", " ")
    # Collapse runs of blank lines / spaces.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n\s*", "\n\n", text)
    return text.strip()


def split_sections(text: str) -> tuple[str, str | None]:
    """
    Split into (prepared_remarks, qa_text_or_None).

    A Q&A marker is only honored if it appears past 25% of the document, so a
    table-of-contents mention near the top doesn't trigger a false split.
    """
    if not text:
        return "", None
    matches = list(_QA_MARKER_RE.finditer(text))
    floor = int(len(text) * 0.25)
    for m in matches:
        if m.start() >= floor:
            return text[: m.start()].strip(), text[m.end():].strip()
    return text, None


def _split_turns(qa_text: str) -> list[tuple[str, str]]:
    """Break a Q&A block into (speaker, utterance) turns."""
    turns: list[tuple[str, str]] = []
    parts = list(_SPEAKER_RE.finditer(qa_text))
    for idx, m in enumerate(parts):
        speaker = m.group(1).strip()
        start = m.end()
        end = parts[idx + 1].start() if idx + 1 < len(parts) else len(qa_text)
        utterance = qa_text[start:end].strip()
        if utterance:
            turns.append((speaker, utterance))
    return turns


def extract_qa_pairs(qa_text: str) -> list[dict]:
    """
    Best-effort pairing of analyst questions to management answers.

    Heuristic: walk speaker turns; treat a non-Operator turn that contains a
    question mark (or is followed by a longer management turn) as a question,
    and the next non-Operator turn as its answer. Robust transcript parsing is a
    research problem in itself; this is intentionally conservative.
    """
    turns = _split_turns(qa_text)
    pairs: list[dict] = []
    i = 0
    while i < len(turns) - 1:
        speaker, utt = turns[i]
        if speaker.lower() == "operator":
            i += 1
            continue
        looks_like_q = ("?" in utt) or _ANALYST_HINT.search(speaker or "")
        if looks_like_q:
            # find the next non-operator turn as the answer
            j = i + 1
            while j < len(turns) and turns[j][0].lower() == "operator":
                j += 1
            if j < len(turns):
                pairs.append(
                    {
                        "analyst": speaker,
                        "question": utt,
                        "exec": turns[j][0],
                        "answer": turns[j][1],
                    }
                )
                i = j + 1
                continue
        i += 1
    return pairs


def parse_filing(filing: EarningsFiling, html: str, source_url: str | None) -> dict:
    """Build the structured per-call record persisted to data/raw/transcripts."""
    text = html_to_text(html)
    prepared, qa_text = split_sections(text)
    qa_pairs = extract_qa_pairs(qa_text) if qa_text else []
    record = {
        **filing_to_dict(filing),
        "source_url": source_url,
        "call_date": filing.filing_date,
        "prepared_remarks": prepared,
        "qa_pairs": qa_pairs,
        "has_qa": bool(qa_pairs),
        "full_text": text,
        "n_words": len(text.split()),
        "n_qa_pairs": len(qa_pairs),
    }
    return record


def call_id(filing: EarningsFiling) -> str:
    return make_call_id(filing.ticker, filing.fiscal_label, filing.filing_date, filing.accession)


def save_call_record(record: dict) -> str:
    """Persist one call record as JSON; returns the call id used as the filename."""
    cid = make_call_id(record["ticker"], record.get("fiscal_label"),
                       record["filing_date"], record["accession"])
    path = config.TRANSCRIPTS_DIR / f"{cid}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    return cid


def load_call_records() -> list[dict]:
    out = []
    for p in sorted(config.TRANSCRIPTS_DIR.glob("*.json")):
        try:
            out.append(json.loads(p.read_text()))
        except Exception as exc:  # pragma: no cover
            log.warning("Bad transcript json %s: %s", p.name, exc)
    return out
