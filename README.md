# Style Is Not Truth

[![tests](https://github.com/AmiNilay/style-is-not-truth/actions/workflows/tests.yml/badge.svg)](https://github.com/AmiNilay/style-is-not-truth/actions/workflows/tests.yml)

A fake news classifier that scores **99.7%** on its own test set and **43.5%** on
news from a different collection, and the source-backed fact checker built in
response.

**Live demo:** https://style-is-not-truth.streamlit.app/

![A calm story with false facts: it sounds like real reporting, but the evidence refutes 2 of 3 claims](docs/calm-but-false.png)

The story above sounds like real reporting, and two of its three claims are false.
Screenshots are from a local run. The online demo leaves out DistilBERT to stay
within its memory limit.

<details>
<summary>Another example: a sensational rumour</summary>

![A sensational rumour that sounds like fake news and has no checkable claims](docs/sensational.png)

</details>

## The finding

Models trained on the popular Fake/True news dataset look excellent until they
meet news collected by someone else.

| Model | Same collection | Different collection (5,919 articles) |
|---|---|---|
| TF-IDF + logistic regression, leaked clues left in | 98.4% | 57.0% |
| TF-IDF + logistic regression, leaked clues removed | 97.3% | 55.7% |
| DistilBERT, fine-tuned, leaked clues removed | 99.7% | 43.5% |

The two classes are close to equal in size, so guessing scores about 50%.

- 99% of the "real" articles contain `(Reuters)` and almost no fake ones do.
  `reuters` was the strongest signal in the first version of this project.
- Removing that and other obvious clues did **not** fix the problem.
- A bigger model did not fix it either. DistilBERT fitted the training sources
  even better and did worse on new ones.
- These models learn how particular sources write, not whether a story is true.

### Against an LLM

The same 80 articles (40 fake, 40 real) from the different collection:

| Model | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + logistic regression | 48.8% | 0.44 |
| DistilBERT | 42.5% | 0.41 |
| `gemini-flash-lite-latest`, no training | 86.3% | 0.86 |

This is a small sample, and these are old news stories that the LLM may have
seen during its own training, which would flatter its score.

## Fact checking

```mermaid
flowchart LR
    A[Article] --> B[LLM picks up to 3 claims]
    B --> C[Search Wikipedia and Google Fact Check]
    C --> D[LLM judges using only the most relevant passages]
    D --> E{Is the quote really in the source?}
    E -- yes --> F[Supported or Refuted, with link]
    E -- no --> G[Not enough evidence]
```

On [12 hand-written claims](eval/claims.csv), two runs scored 11 and 12 correct,
with no confident wrong answers. The miss was answered "Not enough evidence".

This is a small, easy test, and answers vary between runs. It also exposed real
bugs: a busy Wikipedia search was silently treated as "no evidence", and correct
quotes were rejected when the model put the page title in front. Runs before
those were fixed scored between 9 and 11.

### On claims it did not choose: FEVER

[FEVER](https://fever.ai/dataset/fever.html) is a public set of labelled claims. On
a fixed random sample of 96, the fact checker got **64.6%** right, where guessing
scores about 33%.

| Correct answer | Claims | Got it right |
|---|---|---|
| Supported | 32 | 22 (69%) |
| Refuted | 31 | 17 (55%) |
| Not enough evidence | 33 | 23 (70%) |

- When it committed to Supported or Refuted, it was right 39 times out of 53 (74%).
- It mixed up Supported and Refuted 4 times. Its most common mistake, 20 times,
  was missing evidence and answering "Not enough evidence".
- FEVER was labelled from 2017 Wikipedia pages and this app reads today's, so some
  differences may come from changed pages or debatable labels.
- 102 claims were planned. The free LLM limit ran out before the last 6.
- This was one run, and nothing was tuned after seeing the results. Every answer is
  in [fever_results.jsonl](reports/fever_results.jsonl).

## The app

One button runs both checks and shows them side by side:

- **How it sounds:** where the story falls between fake news and real reporting,
  with the words that pulled the simple model each way highlighted in the text.
  It says "not sure" when confidence is low. DistilBERT appears too if you have
  trained it.
- **What the evidence says:** the fact checking pipeline above, with a quote and a
  link for each verdict.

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

On Streamlit Community Cloud, add the key under the app's **Secrets**, with quotes:
`GEMINI_API_KEY = "..."`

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
python src/train_bert.py          # about 27 minutes on a GTX 1650
python src/evaluate_llm.py        # needs an LLM key
python src/evaluate_factcheck.py  # needs an LLM key
python src/evaluate_fever.py      # needs an LLM key, can be resumed
```

## Limits

- English only, trained on US political news from around 2016 to 2017.
- The style check is not a truth check, and on unfamiliar sources it is
  unreliable.
- Fact checking covers only what its sources cover. Recent or local events will
  usually come back as "Not enough evidence".
- Each model was trained once with one random seed.
- The quote check proves the quoted words are in the source. It cannot prove that
  they really support the verdict, so open the link before relying on it.

## Tests

```bash
pip install pytest
pytest tests
```

## License

[MIT](LICENSE) (c) 2026 Nilay Naha. The datasets are not included and have their
own terms.
