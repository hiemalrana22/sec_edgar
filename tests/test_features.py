"""Unit tests for the engineered NLP features (no network / model needed)."""
import math

from src.nlp import linguistic_features as lf
from src.scraping import transcript_parser as tp


def test_split_turns_ignores_labeled_prose():
    # "Revenue:" / "Note:" must NOT be parsed as speakers; only dash-delimited names.
    qa = ("John Smith -- Analyst, Big Bank\n"
          "How did cloud do? Revenue: was strong. Note: see slides.\n"
          "Jane Doe -- Chief Financial Officer\n"
          "Cloud revenue grew twenty percent.")
    turns = tp._split_turns(qa)
    speakers = [s for s, _ in turns]
    assert speakers == ["John Smith", "Jane Doe"]
    assert "Revenue" not in speakers and "Note" not in speakers


def test_sentences_fallback_no_terminal_punctuation():
    # A flattened table/headline layout with no .!? still yields sentences + features.
    text = "Revenue 5 billion dollars\nGross margin 45 percent\nOperating income up"
    assert lf.sentences(text)  # non-empty
    s = lf.style_features(text)
    assert not math.isnan(s["avg_sentence_len"])
    assert not math.isnan(s["ttr"])


def test_uncertainty_detects_hedging():
    hedged = "We may possibly see growth, and we believe results could perhaps improve."
    plain = "We grew revenue. We shipped the product. Margins expanded."
    u_hedged = lf.uncertainty_features(hedged)
    u_plain = lf.uncertainty_features(plain)
    assert u_hedged["hedge_density"] > u_plain["hedge_density"]
    assert u_hedged["uncertainty_score"] > u_plain["uncertainty_score"]


def test_uncertainty_empty_text_is_nan():
    u = lf.uncertainty_features("")
    assert math.isnan(u["hedge_density"])


def test_weak_modal_ratio_bounds():
    u = lf.uncertainty_features("We will win and we might lose and we could try.")
    assert 0.0 <= u["weak_modal_ratio"] <= 1.0


def test_style_features_reasonable():
    text = ("Revenue increased this quarter. The team executed well. "
            "We expect continued momentum into next year.")
    s = lf.style_features(text)
    assert 0 < s["ttr"] <= 1
    assert s["avg_sentence_len"] > 0
    assert not math.isnan(s["flesch_kincaid"])


def test_evasiveness_redirect_and_overlap():
    pairs = [
        # on-topic, direct answer -> high overlap, no redirect
        {"question": "How did cloud revenue grow this quarter?",
         "answer": "Cloud revenue grew twenty percent this quarter driven by enterprise demand."},
        # evasive -> redirect phrase + low overlap
        {"question": "What is your gross margin guidance for next year?",
         "answer": "We don't guide on that. I'll let the operator take the next question."},
    ]
    e = lf.evasiveness_features(pairs)
    assert e["qa_n_pairs"] == 2
    assert e["qa_redirect_rate"] == 0.5
    assert 0.0 <= e["qa_mean_overlap"] <= 1.0
    assert not math.isnan(e["qa_evasiveness_score"])


def test_evasiveness_empty():
    e = lf.evasiveness_features([])
    assert e["qa_n_pairs"] == 0
    assert math.isnan(e["qa_mean_overlap"])


def test_keyword_sentiment_sign():
    pos = lf.keyword_sentiment("record growth strong profit beat momentum")
    neg = lf.keyword_sentiment("decline weak loss miss litigation impairment")
    assert pos["kw_net_sentiment"] > 0 > neg["kw_net_sentiment"]
