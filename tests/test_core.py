"""Tests for text cleaning and the evidence rule. No network or API key needed."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import factcheck  # noqa: E402
from textclean import clean  # noqa: E402

SOURCES = [{"title": "Eiffel Tower", "url": "https://example.org",
            "text": "The Eiffel Tower is a lattice tower in Paris, France."}]


@pytest.mark.parametrize("dirty, clue", [
    ("WASHINGTON (Reuters) - The Senate voted.", "reuters"),
    ("The vote happened on Tuesday.", "tuesday"),
    ("He left. Featured image via Getty Images.", "getty"),
    ("See https://example.com/story for more.", "example.com"),
])
def test_clean_removes_source_clues(dirty, clue):
    assert clue not in clean(dirty).lower()


def test_clean_keeps_ordinary_text():
    assert clean("The Senate passed the bill.") == "The Senate passed the bill."


def judge_with(monkeypatch, reply):
    monkeypatch.setattr(factcheck, "ask_json", lambda system, user: reply)
    return factcheck.judge("The Eiffel Tower is in Paris.", SOURCES)


def test_verdict_accepted_when_quote_is_in_source(monkeypatch):
    result = judge_with(monkeypatch, {"verdict": "SUPPORTED", "source": 1,
                                      "quote": "a lattice tower in Paris"})
    assert result["verdict"] == "SUPPORTED"
    assert result["source"] == SOURCES[0]


@pytest.mark.parametrize("reply", [
    {"verdict": "SUPPORTED", "source": 1, "quote": "the tower was built in Rome"},
    {"verdict": "SUPPORTED", "source": 1, "quote": ""},
    {"verdict": "REFUTED", "source": 7, "quote": "a lattice tower in Paris"},
    {"verdict": "DEFINITELY_TRUE", "source": 1, "quote": "a lattice tower in Paris"},
])
def test_verdict_rejected_without_real_evidence(monkeypatch, reply):
    result = judge_with(monkeypatch, reply)
    assert result["verdict"] == "NOT_ENOUGH_EVIDENCE"
    assert result["source"] is None


def test_no_sources_means_not_enough_evidence():
    assert factcheck.judge("Anything.", [])["verdict"] == "NOT_ENOUGH_EVIDENCE"
