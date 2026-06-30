"""
Explicit linguistic lexicons used by the engineered NLP features.

These are deliberately spelled out (not hidden inside functions) so they can be
shown, audited, and tweaked. Word lists draw on the uncertainty / modality
literature and the Loughran-McDonald finance sentiment dictionary spirit, kept
small and transparent rather than exhaustive.
"""
from __future__ import annotations

# Hedging / uncertainty cues -- soften commitment or signal imprecision.
UNCERTAINTY_WORDS: set[str] = {
    "may", "might", "could", "would", "should", "possibly", "perhaps",
    "approximately", "around", "roughly", "somewhat", "likely", "unlikely",
    "uncertain", "uncertainty", "potential", "potentially", "expect", "expects",
    "expected", "anticipate", "anticipated", "believe", "believes", "estimate",
    "estimated", "assume", "assumes", "think", "hope", "guess", "depends",
    "depend", "contingent", "tentative", "preliminary", "unclear", "probable",
    "probably", "presumably", "seemingly", "appears", "appear", "indicative",
    "tend", "tends", "generally", "broadly", "subject",
}

# Modal verbs; the "weak" subset signals tentativeness/uncertainty.
MODAL_VERBS: set[str] = {
    "can", "could", "may", "might", "must", "shall", "should", "will", "would",
}
WEAK_MODALS: set[str] = {"may", "might", "could", "would", "should"}
STRONG_MODALS: set[str] = {"will", "must", "shall", "can"}

# Phrases an executive uses to deflect / decline / defer an analyst's question.
REDIRECT_PHRASES: list[str] = [
    "i'll let", "i will let", "i'll turn it over", "i'll hand it over",
    "turn it over to", "hand it over to", "we don't guide", "we do not guide",
    "we don't provide guidance", "we do not provide guidance",
    "we don't break out", "we do not break out", "we don't disclose",
    "we do not disclose", "we can't comment", "we cannot comment",
    "not going to comment", "not in a position to", "i'm not going to",
    "we'll have to get back", "we will have to get back", "take that offline",
    "offline", "won't get into", "will not get into", "decline to",
    "as i mentioned", "as i said", "as we said", "as we mentioned",
    "i don't have that in front of me", "we'll follow up", "we will follow up",
    "that's not something we", "we don't typically", "we do not typically",
]

# Compact finance sentiment word lists -- used ONLY to sanity-check that FinBERT
# scores move sensibly with naive keyword counts (Phase 2 validation notebook).
POSITIVE_WORDS: set[str] = {
    "growth", "strong", "record", "improved", "improvement", "increase",
    "increased", "higher", "gain", "gains", "profit", "profitable", "success",
    "successful", "opportunity", "opportunities", "outperform", "exceed",
    "exceeded", "robust", "momentum", "favorable", "positive", "confident",
    "accelerate", "accelerated", "expansion", "upside", "beat",
}
NEGATIVE_WORDS: set[str] = {
    "decline", "declined", "decrease", "decreased", "lower", "weak", "weakness",
    "loss", "losses", "challenge", "challenges", "challenging", "headwind",
    "headwinds", "risk", "risks", "uncertain", "uncertainty", "pressure",
    "soft", "softness", "miss", "missed", "shortfall", "disappointing",
    "negative", "concern", "concerns", "slowdown", "impairment", "litigation",
}
