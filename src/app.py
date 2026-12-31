"""Streamlit app: writing-style classifier plus source-backed claim checking."""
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
from limits import SharedChecks  # noqa: E402
from textclean import clean  # noqa: E402

UNSURE_BELOW = 0.70
MIN_WORDS = 30
MAX_CHECKS_PER_SESSION = 3
MAX_CHECKS_PER_DAY = 30  # shared by all visitors, to protect the free LLM limit

st.set_page_config(page_title="Fake News Detector", layout="centered")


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


def influential_words(model, text: str, toward_real: bool, limit: int = 8) -> list[str]:
    """Words that pushed the simple model toward its answer, strongest first."""
    vectorizer, classifier = model[0], model[1]
    row = vectorizer.transform([text])
    contribution = row.multiply(classifier.coef_[0]).tocsr()
    pairs = zip(contribution.indices, contribution.data)
    wanted = [(i, v) for i, v in pairs if (v > 0) == toward_real]
    wanted.sort(key=lambda p: abs(p[1]), reverse=True)
    names = vectorizer.get_feature_names_out()
    return [names[i] for i, _ in wanted[:limit]]


def show_style(name: str, p_real: float):
    confidence = max(p_real, 1 - p_real)
    if confidence < UNSURE_BELOW:
        st.warning(f"**{name}:** not sure")
    elif p_real >= 0.5:
        st.success(f"**{name}:** reads like real reporting ({confidence:.0%})")
    else:
        st.error(f"**{name}:** reads like fake news ({confidence:.0%})")


def run_style_check(text: str) -> list:
    """Return (model name, probability of real, influential words) for each model."""
    model = load_baseline()
    p_real = float(model.predict_proba([text])[0, 1])
    found = [("Simple model (TF-IDF)", p_real, influential_words(model, text, p_real >= 0.5))]
    bert = load_bert()
    if bert:
        found.append(("DistilBERT", bert_probability_real(text, bert), []))
    return found


def run_fact_check(text: str):
    """Return the results, or None after showing why there are none."""
    shared = shared_checks()
    saved = shared.get(text)
    if saved is not None:  # asked before: costs nothing
        return saved
    used = st.session_state.get("checks", 0)
    if used >= MAX_CHECKS_PER_SESSION:
        st.warning("Demo limit reached for this visit.")
        return None
    if not shared.take():
        st.warning("The demo has used today's free checks. Please try again tomorrow.")
        return None
    try:
        with st.spinner("Searching for evidence..."):
            results = factcheck.check_article(text)
    except Exception as error:  # show API problems instead of crashing
        shared.refund()  # a failed check does not count against the limits
        st.error(f"Could not check facts: {error}")
        return None
    st.session_state["checks"] = used + 1
    shared.save(text, results)
    return results


def show_facts(results: list):
    if not results:
        st.info("No checkable claims found.")
    for item in results:
        label = {"SUPPORTED": "✅ Supported", "REFUTED": "❌ Refuted"}.get(
            item["verdict"], "❔ Not enough evidence")
        st.markdown(f"**{label}**")
        st.text(item["claim"])
        if item["source"]:
            st.text(f"Evidence: \"{item['quote']}\"")
            st.link_button(item["source"]["title"], item["source"]["url"])
        else:
            st.caption(item["reason"])


st.title("📰 Fake News Detector")
st.caption("Trained on US political news from around 2016 to 2017. It can be wrong.")
article = st.text_area("Paste a news article (English):", height=220, max_chars=10000)

style_tab, fact_tab = st.tabs(["Writing style", "Fact check"])

# Results are kept in the session so that using one tab does not wipe the other.
# Each is stored with its article and hidden once the text changes.
with style_tab:
    st.write("Judges **how** the text is written, not whether it is true.")
    st.caption("In testing on news from another collection, this check was right only "
               "about half the time. Use Fact check for anything that matters.")
    if st.button("Check style"):
        text = clean(article)
        if len(text.split()) < MIN_WORDS:
            st.warning(f"Please paste at least {MIN_WORDS} words.")
        else:
            st.session_state["style"] = (article, run_style_check(text))
    checked, found = st.session_state.get("style", (None, []))
    if checked == article:
        for name, p_real, words in found:
            show_style(name, p_real)
            if words:
                st.write("Words that pushed it that way: " + ", ".join(words))

with fact_tab:
    st.write("Picks out claims and looks for evidence, with links.")
    if not llm.api_key():
        st.info("Fact checking needs a free GEMINI_API_KEY or GROQ_API_KEY.")
        st.caption(SECRET_HINT)
    else:
        if st.button("Check facts"):
            if not article.strip():
                st.warning("Please paste some text first.")
            else:
                results = run_fact_check(article)
                if results is not None:
                    st.session_state["facts"] = (article, results)
        checked, results = st.session_state.get("facts", (None, []))
        if checked == article:
            show_facts(results)
