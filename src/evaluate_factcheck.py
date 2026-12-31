"""Measure the fact checker on claims whose answers are known.

Run from the project root:  python src/evaluate_factcheck.py
"""
import json
from pathlib import Path

import pandas as pd

from factcheck import check_claim, extract_claims


def main():
    claims = pd.read_csv("eval/claims.csv")
    rows = []
    for claim, expected in claims[["claim", "expected"]].itertuples(index=False):
        # Build the search phrase the same way the app does
        found = extract_claims(claim)
        answer = check_claim(claim, found[0].get("search") if found else None)
        got = answer["verdict"]
        rows.append({"claim": claim, "expected": expected, "got": got,
                     "reason": answer["reason"]})
        print(f"{expected:>20} -> {got:<20} {claim}", flush=True)

    result = {
        "claims": len(rows),
        "correct": sum(r["expected"] == r["got"] for r in rows),
        # The worst mistake: a confident answer that is wrong
        "confident_and_wrong": sum(
            r["got"] != "NOT_ENOUGH_EVIDENCE" and r["got"] != r["expected"] for r in rows),
        "details": rows,
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/factcheck.json").write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if k != "details"})


if __name__ == "__main__":
    main()
