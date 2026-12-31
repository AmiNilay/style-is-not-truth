# Fake News Detector

A classifier that scores 98% on its own test set, why that number is misleading,
and a source-backed fact checker built as the response.

## The finding

The usual approach (TF-IDF + logistic regression on the popular Fake/True news
dataset) looks excellent until it meets news from a different collection.

| Simple model | Same collection | Different collection |
|---|---|---|
| Leaked clues left in | 98.4% | 57.0% |
| Leaked clues removed | 97.3% | 55.7% |

Guessing at random would score about 50%.

- 99% of the "real" articles contain `(Reuters)` and almost no fake ones do.
  `reuters` was the strongest signal in the first version of this model.
- Removing that and other obvious clues did **not** fix the problem. The model
  still learns the writing style of the sources, not whether a story is true.

## What the app does

- **Writing style:** says whether text reads like the fake or real articles it
  was trained on, shows the words behind the decision, and answers "not sure"
  when confidence is low.
- **Fact check:** an LLM picks out claims, the app searches Wikipedia (and
  optionally Google Fact Check), and the LLM judges each claim using only that
  evidence. A verdict is accepted only if the quoted sentence really appears in
  the cited source. Otherwise it answers "Not enough evidence".

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/app.py
```

For fact checking, put a free [Gemini](https://aistudio.google.com/apikey) or
[Groq](https://console.groq.com) key in a `.env` file: `GEMINI_API_KEY=...` or
`GROQ_API_KEY=...`

## Reproduce the results

1. Download `Fake.csv` and `True.csv` from the
   [Fake and Real News dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
   into `data/`.
2. Save
   [fake_or_real_news.csv](https://github.com/lutzhamel/fake-news/blob/master/data/fake_or_real_news.csv)
   into `data/external/`. It is used only for testing.
3. Run:

```bash
python src/prepare_data.py
python src/train.py
pip install -r requirements-train.txt
python src/train_bert.py          # GPU recommended
python src/evaluate_llm.py        # needs an LLM key
python src/evaluate_factcheck.py  # needs an LLM key
```

## Limits

- English only, trained on US political news from around 2016 to 2017.
- The style check is not a truth check.
- **Work in progress:** the fact checker and the LLM comparison have not been
  measured yet, and DistilBERT results are not in this file yet.
- Fact checking covers only what its sources cover. Recent or local events will
  usually come back as "Not enough evidence".
- Both test collections are from a similar period and topic, so performance on
  today's news is likely to differ.
