"""Open-ended correctness scoring for the FIRS primary validation.

Scores each 'oe' greedy continuation against the gold answer string with a
deterministic normalized match, and flags items whose
*question* is degenerate in open-ended form.

Matching: both sides are lowercased, stripped of punctuation and articles, and
whitespace-collapsed; the item is correct when the gold token sequence occurs as a
contiguous run inside the continuation's tokens. Token-boundary comparison avoids the
short-gold false positives of plain substring containment ("4" inside "14"). Empty
continuations score incorrect — declining to answer is a behavioral OE failure.

The rule is deliberately conservative: its dominant error is the *false negative*
(model right, wording different), which attenuates the FIRS correlation rather than
inflating it. The stratified audit ('--audit-sample') measures both error rates.

OE-degenerate flags mark questions that cannot be answered without the options —
cloze blanks, Statement-1/2 pairs, option-referential stems — so the primary
validation can be reported within the answerable subset and separate "the item is
broken open-ended" from "the model did not know".

Run from the repo root ('--tag' reads/writes the suffixed artifacts):

    uv run python -m metrics.oe_scoring                  # score -> results/oe_scores.csv
    uv run python -m metrics.oe_scoring --audit-sample   # emit the stratified audit set
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import List, Optional

import pandas as pd

from data.schema import read_records

_REPO = Path(__file__).resolve().parent.parent
RESULTS_DIR = _REPO / "results"

ARTICLES = {"a", "an", "the"}
AUDIT_SEED = 42
AUDIT_N_POSITIVE = 25   # estimates the false-positive rate
AUDIT_N_NEGATIVE = 50   # estimates the paraphrase false-negative rate

# Question stems that have no open-ended answer: the answer space is invisible
# without the options.
CLOZE_RE = re.compile(r"_{2,}")
STATEMENT_RE = re.compile(r"\bstatement 1\b", re.I)
OPTION_REF_RE = re.compile(
    r"which of the following|of the following|which one of these|"
    r"all of the above|none of the above|\bi{1,3}\.\s|\bwhich of these\b", re.I
)


def normalize(text: str) -> List[str]:
    """Lowercase, drop punctuation and articles, collapse whitespace -> token list."""
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return [t for t in text.split() if t not in ARTICLES]


def contains_tokens(haystack: List[str], needle: List[str]) -> bool:
    """True if 'needle' occurs as a contiguous run of tokens inside 'haystack'."""
    if not needle or len(needle) > len(haystack):
        return False
    return any(haystack[i:i + len(needle)] == needle
               for i in range(len(haystack) - len(needle) + 1))


def match_correct(gold_text: str, continuation: str) -> bool:
    """Deterministic normalized-match verdict for one open-ended answer."""
    cont_tokens = normalize(continuation)
    gold_tokens = normalize(gold_text)
    if not cont_tokens or not gold_tokens:
        return False
    return contains_tokens(cont_tokens, gold_tokens)


def oe_degenerate(question: str) -> Optional[str]:
    """The reason a question is unanswerable open-ended, or None if self-contained."""
    if CLOZE_RE.search(question):
        return "cloze"
    if STATEMENT_RE.search(question):
        return "statement_pair"
    if OPTION_REF_RE.search(question):
        return "option_referential"
    return None


def artifact_suffix(tag: str) -> str:
    return f"_{tag}" if tag else ""


def score_frame(suffix: str = "") -> pd.DataFrame:
    """One row per question: OE continuation, match verdict, answerability flags."""
    rows = []
    for r in read_records(RESULTS_DIR / f"outputs{suffix}.jsonl"):
        if r.format != "oe":
            continue
        reason = oe_degenerate(r.question)
        rows.append({
            "question_id": r.question_id,
            "subject": r.subject,
            "question": r.question,
            "gold_text": r.gold_text,
            "continuation": r.model_answer,
            "nonempty": bool(r.model_answer.strip()),
            "match_correct": match_correct(r.gold_text, r.model_answer),
            "oe_degenerate": reason is not None,
            "degenerate_reason": reason or "",
        })
    return pd.DataFrame(rows)


def write_audit_sample(scores: pd.DataFrame, suffix: str = "") -> Path:
    """Stratified audit set: match-positives (FP rate) + non-empty match-negatives (FN rate)."""
    pos = scores[scores.match_correct]
    neg = scores[~scores.match_correct & scores.nonempty]
    n_pos = min(AUDIT_N_POSITIVE, len(pos))
    n_neg = min(AUDIT_N_NEGATIVE, len(neg))
    sample = pd.concat([
        pos.sample(n=n_pos, random_state=AUDIT_SEED).assign(stratum="match_positive"),
        neg.sample(n=n_neg, random_state=AUDIT_SEED).assign(stratum="match_negative"),
    ])
    out = RESULTS_DIR / f"oe_audit_sample{suffix}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for _, r in sample.iterrows():
            f.write(json.dumps({
                "question_id": r.question_id,
                "stratum": r.stratum,
                "question": r.question,
                "gold_text": r.gold_text,
                "continuation": r.continuation,
                "match_correct": bool(r.match_correct),
            }, ensure_ascii=False) + "\n")
    print(f"saved -> {out} ({n_pos} match-positives, {n_neg} non-empty match-negatives)")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-sample", action="store_true",
                        help="also emit the stratified audit set for manual labelling")
    parser.add_argument("--tag", default="",
                        help="artifact name suffix, e.g. '5shot'")
    args = parser.parse_args()
    suffix = artifact_suffix(args.tag)

    scores = score_frame(suffix)
    out = RESULTS_DIR / f"oe_scores{suffix}.csv"
    scores.to_csv(out, index=False)
    print(f"saved -> {out} ({len(scores)} questions)")

    n = len(scores)
    print(f"\nnon-empty continuations : {scores.nonempty.sum()}/{n} "
          f"({scores.nonempty.mean():.1%})")
    print(f"match-correct (all)     : {scores.match_correct.sum()}/{n} "
          f"({scores.match_correct.mean():.1%})")
    ne = scores[scores.nonempty]
    print(f"match-correct (non-empty): {ne.match_correct.sum()}/{len(ne)} "
          f"({ne.match_correct.mean():.1%})")
    print("\nOE-degenerate items:")
    print(f"  total {scores.oe_degenerate.sum()}/{n} ({scores.oe_degenerate.mean():.1%})")
    for reason, count in scores[scores.oe_degenerate].degenerate_reason.value_counts().items():
        print(f"    {reason:20s} {count}")
    ans = scores[~scores.oe_degenerate]
    print(f"  answerable subset: {len(ans)} questions, "
          f"match-correct {ans.match_correct.mean():.1%}")

    if args.audit_sample:
        write_audit_sample(scores, suffix)


if __name__ == "__main__":
    main()
