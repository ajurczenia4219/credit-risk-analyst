"""Check how often the AI makes things up.

1. python review_memos.py          writes reports/memo_review.csv (makes 30 API calls)
2. Read each memo. Put 1 in has_unsupported_claim if anything isn't in the facts, else 0.
3. python review_memos.py score    prints your error rate
"""
import json
import os
import sys

import pandas as pd

from explain import assess, load_model
from memo import unsupported_numbers, write_memo

PATH = "reports/memo_review.csv"


def create(n=30):
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise SystemExit("Set ANTHROPIC_API_KEY first. Reviewing templates would tell you nothing.")
    if os.path.exists(PATH):
        raise SystemExit(f"{PATH} already exists. Rename it so your review isn't overwritten.")
    bundle, rows = load_model(), []
    for loan in pd.read_csv("data/test_loans.csv", dtype={"NaicsCode": str, "RevolverStatus": str}).head(n).to_dict("records"):
        facts = assess(bundle, loan)
        memo = write_memo(facts)
        rows.append({"facts": json.dumps(facts), "memo": memo,
                     "flagged_numbers": unsupported_numbers(memo, facts), "has_unsupported_claim": ""})
    pd.DataFrame(rows).to_csv(PATH, index=False)
    print(f"Wrote {len(rows)} memos to {PATH}")


def score():
    marks = pd.to_numeric(pd.read_csv(PATH)["has_unsupported_claim"], errors="coerce")
    if marks.isna().any():
        raise SystemExit(f"{marks.isna().sum()} memos still need a 0 or 1.")
    print(f"{int(marks.sum())} of {len(marks)} memos had an unsupported claim ({100 * marks.mean():.1f}%)")


if __name__ == "__main__":
    score() if sys.argv[1:] == ["score"] else create()
