"""Tests for text cleaning and the evidence rule. No network or API key needed."""
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import factcheck  # noqa: E402
import llm  # noqa: E402
import view  # noqa: E402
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


def test_page_escapes_text_from_users_and_sources():
    bad = "<script>alert(1)</script>"
    item = {"claim": bad, "verdict": "REFUTED", "quote": bad, "reason": bad,
            "source": {"title": bad, "url": "javascript:alert(1)"}}
    html = (view.claim(item) + view.claim({**item, "source": None})
            + view.highlight(bad + " watch", {"script": -1.0, "watch": -1.0}))
    assert "<script" not in html
    assert "href" not in html


def test_highlight_marks_each_direction():
    html = view.highlight("Just a statement.", {"just": -2.0, "statement": 1.0})
    assert html == '<mark class="fake">Just</mark> a <mark class="real">statement</mark>.'


@pytest.mark.parametrize("p_real, label", [(0.9, "real"), (0.1, "fake"), (0.6, "unsure"), (None, None)])
def test_style_label(p_real, label):
    assert view.style_label(p_real) == label


def test_summary_puts_refuted_claims_first():
    facts = [{"verdict": "SUPPORTED"}, {"verdict": "REFUTED"}, {"verdict": "NOT_ENOUGH_EVIDENCE"}]
    assert "refutes 1 of 3 claims" in view.summary("real", facts)


def test_visitors_are_told_each_ai_step(monkeypatch):
    monkeypatch.setattr(factcheck, "extract_claims", lambda text: [{"claim": "A"}, {"claim": "B"}])
    monkeypatch.setattr(factcheck, "search_wikipedia", lambda query, claim: [])
    seen = []
    factcheck.check_article("story", lambda *step: seen.append(view.step_label("Gemini", *step)))
    assert seen == ["Gemini is reading the story",
                    "Searching Wikipedia for claim 1 of 2", "Gemini is judging claim 1 of 2",
                    "Searching Wikipedia for claim 2 of 2", "Gemini is judging claim 2 of 2"]


def test_empty_result_names_the_ai():
    assert "Gemini read this story" in view.claims([], "Gemini")


@pytest.mark.parametrize("status, headers, text, message", [
    (429, {}, '"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"', "Today's free AI limit"),
    (429, {"retry-after": "3600"}, "", "Today's free AI limit"),
    (503, {}, "", "The AI is busy"),
])
def test_ai_limits_give_a_message_for_visitors(monkeypatch, status, headers, text, message):
    reply = FakeReply({})
    reply.status_code, reply.headers, reply.text, reply.ok = status, headers, text, False
    waits = []
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: reply)
    with pytest.raises(llm.ServiceBusy, match=message):
        llm.ask_json("system", "user")
    assert not (status == 429 and waits)  # a daily limit is not worth waiting for
