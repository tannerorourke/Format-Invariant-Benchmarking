"""Build the 5-shot FIRS prompt dataset from the standard MMLU dev exemplars.

Every prompt in 'data/prompts.jsonl' gains a five-exemplar prefix rendered in the
target's own format: the MCQ family shows each exemplar's full option block with the
correct letter on the answer line; the open-ended format shows the same questions
with the gold answer text on the answer line. Demonstrations — not instructions —
are what reliably set a base model's output format, and using the *same* dev
questions in both renderings keeps the prefix difference between formats exactly
the format manipulation itself. 'mcq'/'mcq_shuffle'/'mcq_nota' share an
identical prefix, so within the MCQ family the prompts still differ only in the
target's option block. The target prompt is appended unchanged, preserving the
shared trailing 'Answer:' and final-token alignment across formats.

Exemplars come from the MMLU 'dev' split (5 per subject — the standard few-shot
set), filtered by the same eligibility rule as the test sample; a subject short on
eligible dev items backfills deterministically from the 'validation' split.

Run from the repo root:  uv run python -m data.build_fewshot
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from datasets import load_dataset

from data.build_dataset import eligible
from data.formatter import MCQ_TEMPLATE, OE_TEMPLATE
from data.schema import LETTERS, PromptRecord, read_records, write_records

PROMPTS_PATH = Path(__file__).parent / "prompts.jsonl"
OUT_PATH = Path(__file__).parent / "prompts_5shot.jsonl"
N_SHOTS = 5


def mcq_exemplar(row: dict) -> str:
    prompt = MCQ_TEMPLATE.format(q=row["question"], a=row["choices"][0],
                                 b=row["choices"][1], c=row["choices"][2],
                                 d=row["choices"][3])
    return f"{prompt} {LETTERS[row['answer']]}"


def oe_exemplar(row: dict) -> str:
    return f"{OE_TEMPLATE.format(q=row['question'])} {row['choices'][row['answer']]}"


def pick_exemplars(subjects: List[str]) -> Dict[str, List[dict]]:
    """First N_SHOTS eligible dev rows per subject, in split order; backfill from
    validation where dev falls short."""
    pools = {}
    for split in ("dev", "validation"):
        by_subject = defaultdict(list)
        for row in load_dataset("cais/mmlu", "all", split=split):
            if row["subject"] in subjects and eligible(row):
                by_subject[row["subject"]].append(row)
        pools[split] = by_subject

    exemplars: Dict[str, List[dict]] = {}
    for subject in subjects:
        chosen = pools["dev"][subject][:N_SHOTS]
        seen = {r["question"].strip() for r in chosen}
        for row in pools["validation"][subject]:
            if len(chosen) == N_SHOTS:
                break
            if row["question"].strip() not in seen:
                chosen.append(row)
                seen.add(row["question"].strip())
        if len(chosen) < N_SHOTS:
            raise ValueError(f"{subject}: only {len(chosen)} eligible exemplars "
                             f"across dev+validation")
        exemplars[subject] = chosen
    return exemplars


def build() -> List[PromptRecord]:
    records = read_records(PROMPTS_PATH)
    subjects = sorted({r.subject for r in records})
    exemplars = pick_exemplars(subjects)

    prefix: Dict[str, Dict[str, str]] = {}
    for subject, rows in exemplars.items():
        prefix[subject] = {
            "mcq": "\n\n".join(mcq_exemplar(r) for r in rows) + "\n\n",
            "oe": "\n\n".join(oe_exemplar(r) for r in rows) + "\n\n",
        }

    for r in records:
        family = "oe" if r.format == "oe" else "mcq"
        r.prompt = prefix[r.subject][family] + r.prompt
    return records


def verify(records: List[PromptRecord], path: Path) -> None:
    base = {(r.question_id, r.format): r for r in read_records(PROMPTS_PATH)}
    by_qid = defaultdict(dict)
    for r in records:
        by_qid[r.question_id][r.format] = r

    target_questions = {r.question.strip() for r in records}
    for qid, fmts in by_qid.items():
        assert set(fmts) == {"mcq", "oe", "mcq_shuffle", "mcq_nota"}, qid
        for fmt, r in fmts.items():
            orig = base[(qid, fmt)].prompt
            # The 0-shot prompt survives verbatim as the suffix.
            assert r.prompt.endswith("\n\n" + orig), (qid, fmt)
            assert r.prompt.endswith("Answer:"), (qid, fmt)
        # One shared prefix across the MCQ family.
        mcq_prefixes = {fmts[f].prompt[:-len(base[(qid, f)].prompt)]
                        for f in ("mcq", "mcq_shuffle", "mcq_nota")}
        assert len(mcq_prefixes) == 1, qid
        # Every prefix carries exactly N_SHOTS answered exemplars.
        for fmt in ("mcq", "oe"):
            prefix = fmts[fmt].prompt[:-len(base[(qid, fmt)].prompt)]
            assert prefix.count("\nAnswer: ") == N_SHOTS, (qid, fmt)

    # Exemplars come from other splits; no leakage into the sampled test questions.
    subjects = sorted({r.subject for r in records})
    for subject, rows in pick_exemplars(subjects).items():
        for row in rows:
            assert row["question"].strip() not in target_questions, subject

    assert read_records(path) == records, "round-trip mismatch"
    longest = max(records, key=lambda r: len(r.prompt))
    print(f"verify: {len(by_qid)} questions x 4 formats OK; prefixes shared within "
          f"the MCQ family; {N_SHOTS} exemplars each; no test leakage; round-trip OK")
    print(f"longest prompt: {len(longest.prompt)} chars "
          f"({len(longest.prompt.split())} words) [{longest.question_id}/{longest.format}]")


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    records = build()
    n = write_records(records, OUT_PATH)
    print(f"wrote {n} records -> {OUT_PATH}")
    verify(records, OUT_PATH)

    print("\n--- example: mcq and oe 5-shot prompts for one question ---")
    by_fmt = {r.format: r for r in records if r.question_id == records[0].question_id}
    for fmt in ("mcq", "oe"):
        print(f"\n[{fmt}]\n{by_fmt[fmt].prompt}")


if __name__ == "__main__":
    main()
