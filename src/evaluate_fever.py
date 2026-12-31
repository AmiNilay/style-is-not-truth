"""Measure the fact checker on claims from the public FEVER dataset.

Each claim costs two LLM requests. Answers are saved as they arrive, so if the
free limit runs out, run the same command again later and it carries on.
Run from the project root:  python src/evaluate_fever.py
"""
import json
import random
from pathlib import Path

import requests

from factcheck import HEADERS, check_claim, extract_claims
from llm import model_name

URL = "https://fever.ai/download/fever/paper_dev.jsonl"
DATA = Path("data/external/fever/paper_dev.jsonl")
RESULTS = Path("reports/fever_results.jsonl")
SUMMARY = Path("reports/fever.json")
PER_LABEL = 34
SEED = 42
LABELS = {"SUPPORTS": "SUPPORTED", "REFUTES": "REFUTED",
          "NOT ENOUGH INFO": "NOT_ENOUGH_EVIDENCE"}
UNSURE = "NOT_ENOUGH_EVIDENCE"


def read_lines(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def sample() -> list[dict]:
    """The same claims every time, alternating labels so a partial run stays balanced."""
    if not DATA.exists():
        DATA.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(URL, headers=HEADERS, timeout=120)
        response.raise_for_status()
        DATA.write_bytes(response.content)
    rows = read_lines(DATA)
    picker = random.Random(SEED)
    groups = [picker.sample([r for r in rows if r["label"] == label], PER_LABEL)
              for label in LABELS]
    return [row for trio in zip(*groups) for row in trio]


def summarise(rows: list[dict], total: int) -> dict:
    confident = [r for r in rows if r["got"] != UNSURE]
    right = sum(r["expected"] == r["got"] for r in confident)
    return {
        "model": model_name(),
        "claims_done": len(rows),
        "claims_planned": total,
        "accuracy": round(sum(r["expected"] == r["got"] for r in rows) / len(rows), 4),
        # When it does commit to Supported or Refuted, how often is that right?
        "confident_answers": len(confident),
        "confident_correct": right,
        "confident_precision": round(right / len(confident), 4) if confident else None,
        "by_label": {
            label: {"claims": sum(r["expected"] == label for r in rows),
                    "correct": sum(r["expected"] == label == r["got"] for r in rows)}
            for label in LABELS.values()
        },
    }


def main():
    claims = sample()
    done = read_lines(RESULTS) if RESULTS.exists() else []
    seen = {r["id"] for r in done}
    RESULTS.parent.mkdir(exist_ok=True)
    failures = 0

    for row in claims:
        if row["id"] in seen:
            continue
        claim = row["claim"]
        try:
            found = extract_claims(claim)
            answer = check_claim(claim, found[0].get("search") if found else None)
        except Exception as error:  # skip it; it is retried on the next run
            failures += 1
            print(f"skipped ({type(error).__name__}): {str(error)[:200]}", flush=True)
            if failures >= 5:
                print("Five failures in a row, probably the daily limit. Run again later.")
                break
            continue
        failures = 0
        result = {"id": row["id"], "claim": claim, "expected": LABELS[row["label"]],
                  "got": answer["verdict"], "reason": answer["reason"]}
        done.append(result)
        with RESULTS.open("a", encoding="utf-8") as file:
            file.write(json.dumps(result) + "\n")
        if len(done) % 10 == 0:
            print(f"{len(done)}/{len(claims)}", flush=True)

    if done:
        summary = summarise(done, len(claims))
        SUMMARY.write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
