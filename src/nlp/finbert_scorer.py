"""
Pretrained FinBERT (ProsusAI/finbert) sentiment scoring -- NO fine-tuning.

FinBERT emits positive / negative / neutral probabilities for finance text. We:
  * chunk long documents into ~350-word windows (safely < 512 tokens),
  * score each chunk and length-weight-average the probabilities,
  * cache results on disk keyed by a hash of the text, so re-runs are instant.

A scalar `finbert_sentiment = P(pos) - P(neg)` in [-1, 1] is the headline score.
"""
from __future__ import annotations

import hashlib
import json

import config
from src.utils.logging_config import get_logger

log = get_logger(__name__)

_CACHE_PATH = config.FINBERT_CACHE_DIR / "scores.json"
_LABELS = ("positive", "negative", "neutral")


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _chunk_words(text: str, words_per_chunk: int = 350) -> list[str]:
    words = text.split()
    if not words:
        return []
    return [" ".join(words[i : i + words_per_chunk]) for i in range(0, len(words), words_per_chunk)]


class FinBERTScorer:
    def __init__(self, model_name: str = config.FINBERT_MODEL, batch_size: int = config.FINBERT_BATCH_SIZE):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._cache: dict[str, list[float]] = {}
        if _CACHE_PATH.exists():
            try:
                self._cache = json.loads(_CACHE_PATH.read_text())
            except Exception:  # pragma: no cover
                self._cache = {}
        self._dirty = False
        # Version the cache by (model, max_tokens): scores are only valid for the
        # model that produced them. A legacy cache with no signature is assumed to
        # match the current config (it does), so we don't force a needless rescore.
        sig = f"{model_name}|{config.FINBERT_MAX_TOKENS}"
        if self._cache.get("__meta__", sig) != sig:
            log.info("FinBERT cache signature changed -> discarding stale scores")
            self._cache = {}
        if self._cache.get("__meta__") != sig:
            self._cache["__meta__"] = sig
            self._dirty = True

    # -- lazy model load (keeps import cheap; only pays cost when first scoring) --
    def _ensure_model(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        log.info("Loading FinBERT model '%s' (first run downloads ~440MB)...", self.model_name)
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.eval()
        # ProsusAI/finbert label order is positive/negative/neutral; map explicitly.
        self._label_index = {v.lower(): k for k, v in self._model.config.id2label.items()}

    def _score_chunks(self, chunks: list[str]) -> list[list[float]]:
        """Return [P(pos), P(neg), P(neu)] for each chunk."""
        self._ensure_model()
        torch = self._torch
        out: list[list[float]] = []
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i : i + self.batch_size]
            enc = self._tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=config.FINBERT_MAX_TOKENS,
            )
            with torch.no_grad():
                logits = self._model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
            for row in probs:
                out.append(
                    [
                        float(row[self._label_index["positive"]]),
                        float(row[self._label_index["negative"]]),
                        float(row[self._label_index["neutral"]]),
                    ]
                )
        return out

    def score_text(self, text: str) -> dict[str, float]:
        """Length-weighted FinBERT probabilities + scalar sentiment for one document."""
        text = (text or "").strip()
        if not text:
            return {"finbert_pos": float("nan"), "finbert_neg": float("nan"),
                    "finbert_neu": float("nan"), "finbert_sentiment": float("nan")}
        key = _hash(text)
        if key in self._cache:
            pos, neg, neu = self._cache[key]
        else:
            chunks = _chunk_words(text)
            chunk_probs = self._score_chunks(chunks)
            weights = [len(c.split()) for c in chunks]
            total = sum(weights) or 1
            pos = sum(p[0] * w for p, w in zip(chunk_probs, weights)) / total
            neg = sum(p[1] * w for p, w in zip(chunk_probs, weights)) / total
            neu = sum(p[2] * w for p, w in zip(chunk_probs, weights)) / total
            self._cache[key] = [pos, neg, neu]
            self._dirty = True
        return {
            "finbert_pos": pos,
            "finbert_neg": neg,
            "finbert_neu": neu,
            "finbert_sentiment": pos - neg,
        }

    def flush(self) -> None:
        if self._dirty:
            _CACHE_PATH.write_text(json.dumps(self._cache))
            self._dirty = False
