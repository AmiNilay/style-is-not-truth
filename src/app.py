"""Streamlit app: writing-style classifier plus source-backed claim checking."""
import json
import os
import sys
from pathlib import Path

import joblib
import streamlit as st

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

import factcheck  # noqa: E402
import llm  # noqa: E402
import view  # noqa: E402
from limits import SharedChecks  # noqa: E402
from textclean import clean  # noqa: E402

MIN_WORDS = 30
MAX_CHECKS_PER_SESSION = 3
MAX_CHECKS_PER_DAY = 30  # shared by all visitors, to protect the free LLM limit

st.set_page_config(page_title="Style is not truth", layout="wide")

EXAMPLES = {
    "A sensational rumour": (
        "WATCH: You just won't believe what this senator did! America is furious after the "
        "video went viral. The mainstream media does not want you to see this, but we have the "
        "truth. Just look at how they react. Share this before it gets deleted!"),
    "An invented but serious story": (
        "The transport committee said in a statement on Tuesday that it would delay a vote on "
        "the infrastructure bill until next month. A spokesman told reporters that lawmakers "
        "needed more time to review the costs. The Republican chairman said talks with "
        "Democratic members were continuing and that officials expected an agreement."),
    "False facts in a calm voice": (
        "Marie Curie won two Nobel Prizes, a museum spokesman told reporters on Tuesday. "
        "He said in a statement that the Eiffel Tower is located in Berlin and that the Great "
        "Wall of China is in Brazil, and officials added that the exhibition would open next month."),
}


def load_secrets() -> str:
    """Copy API keys from Streamlit secrets. Returns a hint for when no key is found."""
    try:
        found = dict(st.secrets)
    except Exception as error:
        # Never show the error text itself: it could quote part of a key
        if "parsing" in str(error).lower():
            return ('The secrets could not be read. Put the value in quotes: '
                    'GEMINI_API_KEY = "..."')
        return "No secrets are saved for this app."
    for value in list(found.values()):
        if hasattr(value, "items"):  # keys placed under a [section] heading
            found.update(value)
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "GOOGLE_FACTCHECK_KEY"):
        value = str(found.get(name, "")).strip()
        if value:
            os.environ[name] = value
    return "The saved secrets have no filled-in key with either name."


# On Streamlit Cloud the keys come from the app's secrets
SECRET_HINT = load_secrets()


@st.cache_resource
def shared_checks() -> SharedChecks:
    return SharedChecks(MAX_CHECKS_PER_DAY)


@st.cache_resource
def load_baseline():
    return joblib.load(ROOT / "models" / "baseline.joblib")


@st.cache_resource
def load_bert():
    """Return (tokenizer, model), or None where torch or the model is missing."""
    path = ROOT / "models" / "distilbert"
    if not (path / "config.json").exists():
        return None
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError:
        return None
    return (AutoTokenizer.from_pretrained(path),
            AutoModelForSequenceClassification.from_pretrained(path).eval())


def bert_probability_real(text: str, bert) -> float:
    import torch
    tokenizer, model = bert
    inputs = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        return float(model(**inputs).logits.softmax(1)[0, 1])


def word_pulls(model, text: str) -> dict[str, float]:
    """How far each word pulled the simple model: above zero is toward real."""
    vectorizer, classifier = model[0], model[1]
    row = vectorizer.transform([text]).multiply(classifier.coef_[0]).tocsr()
    names = vectorizer.get_feature_names_out()
    pulls = {}
    for index, value in zip(row.indices, row.data):
        words = names[index].split()  # share a two-word phrase between its words
        for word in words:
            pulls[word] = pulls.get(word, 0) + float(value) / len(words)
    return pulls


def check_style(article: str) -> dict:
    text = clean(article)
    if len(text.split()) < MIN_WORDS:
        return {"models": [], "pulls": {}}
    model = load_baseline()
    models = [("Simple model", float(model.predict_proba([text])[0, 1]))]
    bert = load_bert()
    if bert:
        models.append(("DistilBERT", bert_probability_real(text, bert)))
    return {"models": models, "pulls": word_pulls(model, text)}


def check_facts(article: str, on_step) -> tuple[list | None, str]:
    """Return (results, ""), or (None, why the facts were not checked)."""
    if not llm.api_key():
        return None, f"Fact checking needs a GEMINI_API_KEY or GROQ_API_KEY. {SECRET_HINT}"
    shared = shared_checks()
    saved = shared.get(article)
    if saved is not None:  # asked before: costs nothing
        return saved, ""
    used = st.session_state.get("checks", 0)
    if used >= MAX_CHECKS_PER_SESSION:
        return None, "You have used this visit's fact checks. The style check still works."
    if not shared.take():
        return None, "Today's free fact checks are used up. Please try again tomorrow."
    try:
        results = factcheck.check_article(article, on_step)
    except Exception as error:
        shared.refund()  # a failed check does not count against the limits
        if isinstance(error, llm.ServiceBusy):
            return None, str(error)
        print(f"Fact check failed: {error!r}", file=sys.stderr)  # details go to the log only
        return None, "The fact check did not work this time. Please try again in a few minutes."
    st.session_state["checks"] = used + 1
    shared.save(article, results)
    return results, ""


def show_results(article: str):
    """Show the style at once, then fill in the evidence when it arrives."""
    result = st.session_state["result"]
    models = result["style"]["models"]
    headline = st.empty()
    left, right = st.columns(2, gap="large")
    left.html(view.style_column(models, article, result["style"]["pulls"]))
    with right:
        st.html(view.evidence_head(llm.ai_name()))
        if "facts" not in result:
            slot = st.empty()
            status = slot.status("Starting the fact check")
            result["facts"], result["problem"] = check_facts(
                article, lambda *step: status.update(label=view.step_label(llm.ai_name(), *step)))
            slot.empty()
        if result["facts"] is None:
            st.info(result["problem"])
        else:
            st.html(view.claims(result["facts"], llm.ai_name()))
    label = view.style_label(models[0][1] if models else None)
    headline.html(view.summary(label, result["facts"]))


def use_example(text: str):
    st.session_state["article"] = text


st.html(view.CSS)
st.html(view.MASTHEAD)

with st.container(horizontal=True, vertical_alignment="center", gap="small"):
    st.markdown("Try one:", width="content")
    for name, text in EXAMPLES.items():
        st.button(name, on_click=use_example, args=(text,))

article = st.text_area("News story, in English", height=190, max_chars=10000, key="article",
                       placeholder="Paste a story here, or try one of the examples above.")

if st.button("Check this story", type="primary"):
    if article.strip():
        st.session_state["result"] = {"article": article, "style": check_style(article)}
    else:
        st.warning("Paste a story first, or pick an example.")

# Results belong to one text, so they are hidden once it changes
if article.strip() and st.session_state.get("result", {}).get("article") == article:
    show_results(article)

st.html(view.how_it_works(llm.ai_name()))
reports = ROOT / "reports"
st.html(view.finding(json.loads((reports / "baseline.json").read_text()),
                     json.loads((reports / "distilbert.json").read_text())))
