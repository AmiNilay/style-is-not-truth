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
from textclean import clean  # noqa: E402

UNSURE_BELOW = 0.70
MIN_WORDS = 30
MAX_CHECKS_PER_SESSION = 3

st.set_page_config(page_title="Fake News Detector", layout="centered")


def load_secrets() -> int:
    """Copy API keys from Streamlit secrets. Returns how many secrets the app sees."""
    try:
        found = dict(st.secrets)
    except Exception:  # no secrets file, or it cannot be read
        return 0
    for value in list(found.values()):
        if hasattr(value, "items"):  # keys placed under a [section] heading
            found.update(value)
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "GOOGLE_FACTCHECK_KEY"):
        value = str(found.get(name, "")).strip()
        if value:
            os.environ[name] = value
    return len(found)


# On Streamlit Cloud the keys come from the app's secrets
SECRET_COUNT = load_secrets()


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


st.title("📰 Fake News Detector")
st.caption("Trained on US political news from around 2016 to 2017. It can be wrong.")
article = st.text_area("Paste a news article (English):", height=220, max_chars=10000)

style_tab, fact_tab = st.tabs(["Writing style", "Fact check"])

with style_tab:
    st.write("Judges **how** the text is written, not whether it is true.")
    st.caption("In testing on news from another collection, this check was right only "
               "about half the time. Use Fact check for anything that matters.")
    if st.button("Check style"):
        text = clean(article)
        if len(text.split()) < MIN_WORDS:
            st.warning(f"Please paste at least {MIN_WORDS} words.")
        else:
            model = load_baseline()
            p_real = float(model.predict_proba([text])[0, 1])
            show_style("Simple model (TF-IDF)", p_real)
            words = influential_words(model, text, p_real >= 0.5)
            if words:
                st.write("Words that pushed it that way: " + ", ".join(words))
            bert = load_bert()
            if bert:
                show_style("DistilBERT", bert_probability_real(text, bert))

with fact_tab:
    st.write("Picks out claims and looks for evidence, with links.")
    used = st.session_state.get("checks", 0)
    if not llm.api_key():
        st.info("Fact checking needs a free GEMINI_API_KEY or GROQ_API_KEY.")
        # A count only: never show names or values, which could expose a key
        st.caption(f"Saved secrets this app can see: {SECRET_COUNT}. "
                   "None of them is a filled-in key with either name.")
    elif st.button("Check facts"):
        if not article.strip():
            st.warning("Please paste some text first.")
        elif used >= MAX_CHECKS_PER_SESSION:
            st.warning("Demo limit reached for this visit.")
        else:
            st.session_state["checks"] = used + 1
            try:
                with st.spinner("Searching for evidence..."):
                    results = factcheck.check_article(article)
            except Exception as error:  # show API problems instead of crashing
                st.error(f"Could not check facts: {error}")
                results = None
            if results == []:
                st.info("No checkable claims found.")
            for item in results or []:
                label = {"SUPPORTED": "✅ Supported", "REFUTED": "❌ Refuted"}.get(
                    item["verdict"], "❔ Not enough evidence")
                st.markdown(f"**{label}**")
                st.text(item["claim"])
                if item["source"]:
                    st.text(f"Evidence: \"{item['quote']}\"")
                    st.link_button(item["source"]["title"], item["source"]["url"])
                else:
                    st.caption(item["reason"])
