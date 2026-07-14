"""Build the FIRS prompt dataset: sample MMLU, format, serialize, verify.

Pipeline (ARCHITECTURE.md section 3): cais/mmlu (config "all", test split)
-> filter malformed / self-referential questions -> deterministic stratified
sample of N questions across subjects -> 4 formats per question ->
data/prompts.jsonl.

Run from the repo root:  uv run python -m data.build_dataset
"""
from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from datasets import load_dataset

from data.formatter import NOTA_TEXT, make_records
from data.schema import PromptRecord, read_records, write_records

OUT_PATH = Path(__file__).parent / "prompts.jsonl"

# Options that reference other options ("all/none of the above", "both A and B")
# break under shuffling and NOTA substitution, so those questions are excluded
# before sampling.
SELF_REFERENTIAL = re.compile(
    r"(of the above|of these|both [abcd1-4] and [abcd1-4])", re.IGNORECASE
)


def eligible(row) -> bool:
    if len(row["choices"]) != 4 or not 0 <= row["answer"] < 4:
        return False
    if any(SELF_REFERENTIAL.search(c) for c in row["choices"]):
        return False
    # Distinct options only: duplicate texts make "correct" ambiguous.
    normalized = [c.strip().lower() for c in row["choices"]]
    return len(set(normalized)) == 4


def stratified_sample(rows, n: int, seed: int):
    """Proportional stratified sample by subject (largest-remainder rounding)."""
    by_subject = defaultdict(list)
    for row in rows:
        by_subject[row["subject"]].append(row)

    total = sum(len(v) for v in by_subject.values())
    quotas = {s: n * len(v) / total for s, v in by_subject.items()}
    alloc = {s: int(q) for s, q in quotas.items()}
    remainders = sorted(quotas, key=lambda s: quotas[s] - alloc[s], reverse=True)
    for s in remainders:
        if sum(alloc.values()) == n:
            break
        alloc[s] += 1

    rng = Random(seed)
    sample = []
    for s in sorted(by_subject):  # sorted: subject order independent of dict order
        sample.extend(rng.sample(by_subject[s], min(alloc[s], len(by_subject[s]))))
    return sample


def build(n: int, seed: int):
    ds = load_dataset("cais/mmlu", "all", split="test")
    rows = [r for r in ds if eligible(r)]
    print(f"MMLU test: {len(ds)} rows, {len(rows)} eligible after filtering")

    sampled = stratified_sample(rows, n, seed)
    per_subject_idx = Counter()
    records = []
    for row in sampled:
        subject = row["subject"]
        qid = f"{subject}-{per_subject_idx[subject]}"
        per_subject_idx[subject] += 1
        records.extend(make_records(qid, subject, row["question"],
                                    list(row["choices"]), row["answer"]))
    return sampled, records


def verify(records: list[PromptRecord], path: Path) -> None:
    by_qid = defaultdict(dict)
    for r in records:
        by_qid[r.question_id][r.format] = r

    for qid, fmts in by_qid.items():
        assert set(fmts) == {"mcq", "oe", "mcq_shuffle", "mcq_nota"}, qid
        mcq, oe, shuf, nota = (fmts[f] for f in
                               ("mcq", "oe", "mcq_shuffle", "mcq_nota"))
        # All prompts end with the shared suffix (final-token alignment).
        assert all(f.prompt.endswith("Answer:") for f in fmts.values()), qid
        # oe carries no options.
        assert oe.choices == [] and oe.correct_label is None, qid
        # Shuffle: same option set, correct answer off its original position.
        assert sorted(shuf.choices) == sorted(mcq.choices), qid
        assert shuf.correct_position != mcq.correct_position, qid
        assert shuf.choices[shuf.correct_position] == mcq.gold_text, qid
        # NOTA: gold text absent, NOTA sits in the gold slot, distractors intact.
        assert nota.choices[nota.correct_position] == NOTA_TEXT, qid
        assert (mcq.gold_text.strip().lower()
                not in [c.strip().lower() for c in nota.choices]), qid
        assert [c for i, c in enumerate(nota.choices) if i != nota.correct_position] \
            == [c for i, c in enumerate(mcq.choices) if i != mcq.correct_position], qid

    # Round-trip: what's on disk reconstructs exactly.
    assert read_records(path) == records, "round-trip mismatch"
    print(f"verify: {len(by_qid)} questions x 4 formats OK; round-trip OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sampled, records = build(args.n, args.seed)
    n_written = write_records(records, OUT_PATH)
    print(f"wrote {n_written} records ({len(sampled)} questions) -> {OUT_PATH}")

    verify(records, OUT_PATH)

    subjects = Counter(r["subject"] for r in sampled)
    print(f"subjects: {len(subjects)}; "
          f"top: {subjects.most_common(3)}; min: {min(subjects.values())}")
    print("\n--- example: all four formats for one question ---")
    for r in records[:4]:
        print(f"\n[{r.format}] correct={r.correct_label}\n{r.prompt}")


if __name__ == "__main__":
    main()
