"""Clean, deduplicate and split the data. Run from the project root."""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from textclean import clean

DATA = Path("data")
OUT = DATA / "processed"
EXTERNAL = DATA / "external" / "fake_or_real_news.csv"
MIN_WORDS = 30
SEED = 42


def key(series: pd.Series) -> pd.Series:
    """Normalised text used to spot duplicates."""
    return series.str.lower().str.replace(r"\W+", "", regex=True).str[:500]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["text", "label"]).copy()
    df["raw"] = df["text"]
    df["text"] = df["text"].map(clean)
    df = df[df["text"].str.split().str.len() >= MIN_WORDS]
    df["key"] = key(df["text"])
    # The same text labelled both ways cannot be trusted
    conflicting = df.groupby("key")["label"].nunique()
    df = df[~df["key"].isin(conflicting[conflicting > 1].index)]
    return df.drop_duplicates(subset="key")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fake = pd.read_csv(DATA / "Fake.csv").assign(label="FAKE")
    real = pd.read_csv(DATA / "True.csv").assign(label="REAL")
    raw = pd.concat([fake, real], ignore_index=True)
    df = prepare(raw[["text", "label"]])

    train, rest = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=SEED)

    external = prepare(pd.read_csv(EXTERNAL)[["text", "label"]])
    external = external[~external["key"].isin(df["key"])]

    stats = {"raw_rows": len(raw), "after_cleaning": len(df)}
    for name, part in [("train", train), ("val", val), ("test", test), ("external", external)]:
        part[["text", "label", "raw"]].to_csv(OUT / f"{name}.csv", index=False)
        stats[name] = part["label"].value_counts().to_dict()

    Path("reports").mkdir(exist_ok=True)
    Path("reports/data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
