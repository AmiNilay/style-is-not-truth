"""Tests for text cleaning and the evidence rule. No network or API key needed."""
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import factcheck  # noqa: E402
from limits import SharedChecks  # noqa: E402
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


def test_best_passages_finds_a_fact_deep_in_the_page():
    filler = "This paragraph talks about the town and its ordinary daily life there.\n"
    page = ("Ada Example was a scientist who worked in a small laboratory.\n" + filler * 60
            + "In 1950 Ada Example was awarded the national chemistry medal.\n")
    passages = factcheck.best_passages(page, "Ada Example was awarded a chemistry medal")
    assert "chemistry medal" in passages
    assert passages.startswith("Ada Example was a scientist")
    assert len(passages) <= 3100


def test_daily_budget_is_shared_and_resets_next_day():
    day = [date(2026, 1, 1)]
    shared = SharedChecks(daily_limit=2, today=lambda: day[0])
    assert [shared.take(), shared.take(), shared.take()] == [True, True, False]
    day[0] = date(2026, 1, 2)
    assert shared.take()


def test_saved_answer_is_reused_for_the_same_text():
    shared = SharedChecks(daily_limit=1)
    assert shared.get("Some article") is None
    shared.save("Some   article", [])
    assert shared.get("Some article") == []


def test_quote_with_page_title_in_front_is_accepted(monkeypatch):
    result = judge_with(monkeypatch, {"verdict": "SUPPORTED", "source": 1,
                                      "quote": "Eiffel Tower: The Eiffel Tower is a lattice tower"})
    assert result["verdict"] == "SUPPORTED"
    assert result["quote"] == "The Eiffel Tower is a lattice tower"


class FakeReply:
    status_code, headers = 200, {}

    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


BUSY = {"error": {"code": "cirrussearch-too-busy-error"}}


def test_wikipedia_retries_when_search_is_busy(monkeypatch):
    replies = iter([FakeReply(BUSY), FakeReply({"query": {"search": ["hit"]}})])
    monkeypatch.setattr(factcheck.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(factcheck.requests, "get", lambda *a, **k: next(replies))
    assert factcheck._wikipedia(list="search") == {"search": ["hit"]}


def test_wikipedia_raises_instead_of_returning_nothing(monkeypatch):
    monkeypatch.setattr(factcheck.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(factcheck.requests, "get", lambda *a, **k: FakeReply(BUSY))
    with pytest.raises(RuntimeError):
        factcheck._wikipedia(list="search")


def test_failed_check_is_given_back():
    shared = SharedChecks(daily_limit=1)
    assert shared.take()
    shared.refund()
    assert shared.take()
    assert not shared.take()


def test_refund_never_goes_below_zero():
    shared = SharedChecks(daily_limit=1)
    shared.refund()
    assert shared.take()
    assert not shared.take()
