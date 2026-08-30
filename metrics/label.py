"""Hand-label the stratified open-ended audit set, and report its error rates.

The audit decides whether the deterministic match scorer is trustworthy on its own:
match-positives measure the false-positive rate, non-empty match-negatives measure the
paraphrase false-negative rate, and an FN rate above the pre-committed 10% threshold is
what licenses the LLM-judge escalation. The verdicts must be human, because labelling
them with a model would make the rate that authorizes a judge a product of a judge.

Reads 'oe_audit_sample{tag}.jsonl' and appends verdicts to 'oe_audit_labels{tag}.jsonl'
as they are entered, so an interrupted session resumes where it stopped rather than
starting over.

Run from the repo root:

    uv run python -m metrics.label --tag 5shot     # label, resumable
    uv run python -m metrics.label --rates         # rates from existing labels
"""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path
from typing import Dict, List

_REPO = Path(__file__).resolve().parent.parent
RESULTS_DIR = _REPO / "results"

VERDICTS = {"y": (True, False), "n": (False, False),
            "y?": (True, True), "n?": (False, True)}


def load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def audit_rates(rows: List[dict]) -> Dict[str, dict]:
    out = {}
    for stratum, key in (("match_positive", "fp"), ("match_negative", "fn")):
        sub = [r for r in rows if r["stratum"] == stratum]
        # -- an FP is a match the human rejects, an FN a non-match the human accepts;
        #    'strict' keeps only non-borderline errors, the conservative reading
        errors = [r for r in sub if r["actually_correct"] != r["match_correct"]]
        strict = [r for r in errors if not r["borderline"]]
        out[key] = {
            "n": len(sub),
            "errors": len(errors),
            "rate": round(len(errors) / len(sub), 4) if sub else None,
            "errors_strict": len(strict),
            "rate_strict": round(len(strict) / len(sub), 4) if sub else None,
        }
    return out


def report(rows: List[dict], tag: str) -> None:
    rates = audit_rates(rows)
    print(f"\n--- audit rates ({tag or '0shot'}, n={len(rows)} labelled) ---")
    for key, label in (("fp", "false positive (match-positives)"),
                       ("fn", "false negative (match-negatives)")):
        d = rates[key]
        if d["rate"] is None:
            print(f"  {label}: no labelled items")
            continue
        print(f"  {label}: {d['errors']}/{d['n']} = {d['rate']:.0%} "
              f"(strict {d['errors_strict']}/{d['n']} = {d['rate_strict']:.0%})")
    fn = rates["fn"]["rate"]
    if fn is not None:
        verdict = "above" if fn > 0.10 else "at or below"
        print(f"  -> FN rate is {verdict} the 10% escalation threshold")


def prompt_one(row: dict, i: int, total: int) -> str:
    print(f"\n{'=' * 78}\n[{i}/{total}]  {row['question_id']}  ({row['stratum']})")
    print(textwrap.fill(row["question"], width=78, initial_indent="  Q: ",
                        subsequent_indent="     "))
    print(f"  gold:  {row['gold_text']}")
    print(f"  model: {row['continuation'].strip()!r}")
    print(f"  deterministic match said: "
          f"{'CORRECT' if row['match_correct'] else 'INCORRECT'}")
    return input("  actually correct? [y/n, add ? for borderline, s=skip, q=quit] ").strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="", help="artifact name suffix, e.g. '5shot'")
    parser.add_argument("--rates", action="store_true",
                        help="report rates from the existing labels and exit")
    args = parser.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""

    labels_path = RESULTS_DIR / f"oe_audit_labels{suffix}.jsonl"
    labelled = load_jsonl(labels_path)

    if args.rates:
        report(labelled, args.tag)
        return

    sample = load_jsonl(RESULTS_DIR / f"oe_audit_sample{suffix}.jsonl")
    done = {r["question_id"] for r in labelled}
    todo = [r for r in sample if r["question_id"] not in done]
    print(f"{len(sample)} audit items, {len(done)} already labelled, {len(todo)} to go")

    with open(labels_path, "a", encoding="utf-8") as f:
        for i, row in enumerate(todo, start=len(done) + 1):
            while True:
                key = prompt_one(row, i, len(sample))
                if key in ("q", "s") or key in VERDICTS:
                    break
                print("  unrecognized; expected y, n, y?, n?, s, or q")
            if key == "q":
                break
            if key == "s":
                continue
            actually_correct, borderline = VERDICTS[key]
            f.write(json.dumps({
                "question_id": row["question_id"],
                "stratum": row["stratum"],
                "gold_text": row["gold_text"],
                "continuation": row["continuation"],
                "match_correct": row["match_correct"],
                "actually_correct": actually_correct,
                "borderline": borderline,
            }) + "\n")
            f.flush()

    report(load_jsonl(labels_path), args.tag)


if __name__ == "__main__":
    main()
