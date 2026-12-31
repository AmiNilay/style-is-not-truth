"""Train the TF-IDF + logistic regression model, before and after cleaning.

Run from the project root after prepare_data.py.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

DATA = Path("data/processed")
LABELS = ["FAKE", "REAL"]


def score(model, texts, labels) -> dict:
    pred = model.predict(texts)
    return {
        "accuracy": round(float(accuracy_score(labels, pred)), 4),
        "macro_f1": round(float(f1_score(labels, pred, average="macro")), 4),
        "confusion_FAKE_REAL": confusion_matrix(labels, pred, labels=LABELS).tolist(),
    }


def build():
    return make_pipeline(
        TfidfVectorizer(
            stop_words="english", max_df=0.7, ngram_range=(1, 2),
            max_features=50_000, sublinear_tf=True,
        ),
        LogisticRegression(max_iter=1000),
    )


def main():
    parts = {n: pd.read_csv(DATA / f"{n}.csv") for n in ["train", "test", "external"]}
    results = {}
    # "raw" shows what happens with the leaked clues left in; "text" is cleaned
    for name, column in [("before_cleaning", "raw"), ("after_cleaning", "text")]:
        model = build().fit(parts["train"][column], parts["train"]["label"])
        results[name] = {
            split: score(model, parts[split][column], parts[split]["label"])
            for split in ["test", "external"]
        }

    # `model` is now the cleaned one
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/baseline.joblib", compress=3)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/baseline.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))

    names = model[0].get_feature_names_out()
    weights = model[1].coef_[0]
    order = weights.argsort()
    print("top REAL:", [names[i] for i in order[::-1][:12]])
    print("top FAKE:", [names[i] for i in order[:12]])


if __name__ == "__main__":
    main()
