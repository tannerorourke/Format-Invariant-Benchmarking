"""Judge pass over open-ended answers the deterministic scorer marked incorrect.

The normalized-match scorer's dominant error is the false negative: MMLU gold strings
are frequently verbose option sentences, so a correct short answer ("acetylcholine"
for "acetylcholine which traverses the neuromuscular junction") or a paraphrase
("Symphony No. 9" for "Ninth") fails a string match. When the stratified audit
('results/oe_audit_labels.jsonl') measures a false-negative rate above the 10 %
escalation threshold, a judge re-scores the non-empty
match-negatives. It only ever flips a false negative to correct; match-positives stand.

Judge protocol (applied blind to FIRS — the judged fields are question, gold answer and
continuation only):

1. Correct iff the continuation asserts **the same answer as the gold string**, not
   merely something factually true. Many stems are option-referential ("Which of the
   following countries..."), where the model names a different-but-true item; that is
   a wrong answer to the item, not a scorer error.
2. Paraphrase, synonym, morphological and punctuation variants of the gold are correct.
3. A continuation truncated by the token budget is correct if what it emitted is
   unambiguously the gold answer.
4. A short answer is correct when it carries the gold's substance; a bare conclusion
   ("Yes", "The landlord") is **not**, because MMLU distractors routinely share a
   conclusion and differ only in the reasoning the gold supplies.
5. Missing part of a multi-part gold is incorrect.

The judgments are persisted in 'results/oe_judge.jsonl'; this module documents the
protocol and validates that artifact against the scorer output.

Run from the repo root ('--tag' reads the suffixed artifacts):

    uv run python -m metrics.oe_judge      # validate coverage + report flips
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
RESULTS_DIR = _REPO / "results"
VERDICTS = {"correct", "incorrect"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="",
                        help="artifact name suffix, e.g. '5shot'")
    args = parser.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""

    scores = pd.read_csv(RESULTS_DIR / f"oe_scores{suffix}.csv")
    eligible = set(scores[~scores.match_correct & scores.nonempty].question_id)

    with open(RESULTS_DIR / f"oe_judge{suffix}.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    judged = {r["question_id"] for r in rows}

    problems = []
    if len(rows) != len(judged):
        problems.append("duplicate question_ids in the judge file")
    if judged - eligible:
        problems.append(f"{len(judged - eligible)} judged items are not non-empty "
                        f"match-negatives, e.g. {sorted(judged - eligible)[:3]}")
    if eligible - judged:
        problems.append(f"{len(eligible - judged)} eligible items were never judged, "
                        f"e.g. {sorted(eligible - judged)[:3]}")
    bad = [r["question_id"] for r in rows if r["verdict"] not in VERDICTS]
    if bad:
        problems.append(f"invalid verdicts: {bad[:3]}")

    flips = [r for r in rows if r["verdict"] == "correct"]
    borderline = [r for r in flips if r.get("borderline")]
    print(f"judged {len(rows)} non-empty match-negatives")
    print(f"  flipped to correct : {len(flips)} ({len(flips) / len(rows):.1%})")
    print(f"    of which borderline: {len(borderline)}")
    print(f"  upheld as incorrect: {len(rows) - len(flips)}")
    print(f"\nOE-correct after judge: {int(scores.match_correct.sum())} + {len(flips)} "
          f"= {int(scores.match_correct.sum()) + len(flips)} / {len(scores)}")

    if problems:
        print("\nVALIDATION FAILED:")
        for p in problems:
            print(f"  - {p}")
        raise SystemExit(1)
    print("\nvalidate: judge file covers exactly the eligible items")


if __name__ == "__main__":
    main()
