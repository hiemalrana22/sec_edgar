"""
Hand-engineered linguistic features layered on top of FinBERT sentiment.

Three construct families, each defined transparently from the lexicons:

  Uncertainty  -- hedge-word density, modal-verb density, weak/strong modal mix.
  Evasiveness  -- (Q&A only) answer-vs-question keyword overlap, redirect-phrase
                  rate, answer/question length ratio.
  Style        -- lexical diversity (MATTR + TTR), avg sentence length, readability
                  (Flesch-Kincaid grade, Flesch reading ease).

All functions are pure and offline (regex tokenization, no nltk downloads).
"""
from __future__ import annotations

import math
import re

import textstat

from src.nlp import lexicons

_WORD_RE = re.compile(r"[A-Za-z']+")
_SENT_RE = re.compile(r"[.!?]+(?:\s+|$)")

# Compact stopword set for content-word overlap (kept inline to avoid nltk).
_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "of", "to", "in", "on", "for",
    "with", "as", "by", "at", "from", "is", "are", "was", "were", "be", "been",
    "being", "it", "its", "this", "that", "these", "those", "we", "you", "i",
    "he", "she", "they", "them", "our", "your", "their", "his", "her", "do",
    "does", "did", "have", "has", "had", "will", "would", "can", "could", "so",
    "not", "no", "yes", "what", "how", "when", "where", "which", "who", "about",
    "just", "than", "then", "there", "here", "up", "out", "into", "over", "more",
}


def tokenize(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text or "")]


def sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENT_RE.split(text or "") if s.strip()]
    if not parts and text and text.strip():
        # No terminal punctuation (e.g. a table/bullet layout flattened from HTML):
        # fall back to line breaks, else treat the whole text as one sentence, so
        # style features are computed instead of silently returning all-NaN.
        parts = [ln.strip() for ln in text.splitlines() if ln.strip()] or [text.strip()]
    return parts


def _content_words(text: str) -> set[str]:
    return {w for w in tokenize(text) if w not in _STOPWORDS and len(w) > 2}


# --------------------------------------------------------------------------- #
# Uncertainty
# --------------------------------------------------------------------------- #
def uncertainty_features(text: str) -> dict[str, float]:
    toks = tokenize(text)
    n = len(toks)
    if n == 0:
        return {"hedge_density": float("nan"), "modal_density": float("nan"),
                "weak_modal_ratio": float("nan"), "uncertainty_score": float("nan")}
    hedges = sum(1 for t in toks if t in lexicons.UNCERTAINTY_WORDS)
    modals = [t for t in toks if t in lexicons.MODAL_VERBS]
    weak = sum(1 for t in modals if t in lexicons.WEAK_MODALS)
    hedge_density = 100.0 * hedges / n
    modal_density = 100.0 * len(modals) / n
    weak_modal_ratio = (weak / len(modals)) if modals else 0.0
    # Headline uncertainty score: hedge density blended with weak-modal pressure.
    uncertainty_score = hedge_density + 0.5 * modal_density * weak_modal_ratio
    return {
        "hedge_density": hedge_density,
        "modal_density": modal_density,
        "weak_modal_ratio": weak_modal_ratio,
        "uncertainty_score": uncertainty_score,
    }


# --------------------------------------------------------------------------- #
# Style / readability / diversity
# --------------------------------------------------------------------------- #
def _mattr(tokens: list[str], window: int = 50) -> float:
    """Moving-average type-token ratio (length-robust lexical diversity)."""
    if len(tokens) < window:
        return len(set(tokens)) / len(tokens) if tokens else float("nan")
    ratios = []
    for i in range(len(tokens) - window + 1):
        win = tokens[i : i + window]
        ratios.append(len(set(win)) / window)
    return sum(ratios) / len(ratios)


def style_features(text: str) -> dict[str, float]:
    toks = tokenize(text)
    sents = sentences(text)
    n = len(toks)
    if n == 0 or not sents:
        return {"ttr": float("nan"), "mattr": float("nan"),
                "avg_sentence_len": float("nan"), "flesch_kincaid": float("nan"),
                "flesch_reading_ease": float("nan")}
    ttr = len(set(toks)) / n
    mattr = _mattr(toks)
    avg_sentence_len = n / len(sents)
    try:
        fk = float(textstat.flesch_kincaid_grade(text))
        fre = float(textstat.flesch_reading_ease(text))
    except Exception:  # pragma: no cover - textstat edge cases on tiny text
        fk, fre = float("nan"), float("nan")
    return {
        "ttr": ttr,
        "mattr": mattr,
        "avg_sentence_len": avg_sentence_len,
        "flesch_kincaid": fk,
        "flesch_reading_ease": fre,
    }


# --------------------------------------------------------------------------- #
# Evasiveness (Q&A only)
# --------------------------------------------------------------------------- #
def _has_redirect(answer: str) -> bool:
    low = (answer or "").lower()
    return any(p in low for p in lexicons.REDIRECT_PHRASES)


def _overlap(question: str, answer: str) -> float:
    """Jaccard overlap of content words between question and answer."""
    q, a = _content_words(question), _content_words(answer)
    if not q or not a:
        return float("nan")
    return len(q & a) / len(q | a)


def evasiveness_features(qa_pairs: list[dict]) -> dict[str, float]:
    if not qa_pairs:
        return {"qa_n_pairs": 0, "qa_mean_overlap": float("nan"),
                "qa_redirect_rate": float("nan"), "qa_mean_resp_ratio": float("nan"),
                "qa_evasiveness_score": float("nan")}
    overlaps, ratios, redirects = [], [], 0
    for pair in qa_pairs:
        q, a = pair.get("question", ""), pair.get("answer", "")
        ov = _overlap(q, a)
        if not math.isnan(ov):
            overlaps.append(ov)
        qn, an = len(tokenize(q)), len(tokenize(a))
        if qn > 0:
            ratios.append(an / qn)
        if _has_redirect(a):
            redirects += 1
    mean_overlap = sum(overlaps) / len(overlaps) if overlaps else float("nan")
    mean_ratio = sum(ratios) / len(ratios) if ratios else float("nan")
    redirect_rate = redirects / len(qa_pairs)
    # Evasiveness rises with redirects and FALLS with topical overlap.
    base_overlap = mean_overlap if not math.isnan(mean_overlap) else 0.0
    qa_evasiveness_score = redirect_rate + (1.0 - base_overlap)
    return {
        "qa_n_pairs": len(qa_pairs),
        "qa_mean_overlap": mean_overlap,
        "qa_redirect_rate": redirect_rate,
        "qa_mean_resp_ratio": mean_ratio,
        "qa_evasiveness_score": qa_evasiveness_score,
    }


# --------------------------------------------------------------------------- #
# Naive keyword sentiment (validation only)
# --------------------------------------------------------------------------- #
def keyword_sentiment(text: str) -> dict[str, float]:
    toks = tokenize(text)
    n = len(toks) or 1
    pos = sum(1 for t in toks if t in lexicons.POSITIVE_WORDS)
    neg = sum(1 for t in toks if t in lexicons.NEGATIVE_WORDS)
    return {
        "kw_pos_density": 100.0 * pos / n,
        "kw_neg_density": 100.0 * neg / n,
        "kw_net_sentiment": (pos - neg) / n,
    }
