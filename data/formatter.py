"""Prompt formatter: one MMLU question -> the four FIRS formats.

Templates are fixed by ARCHITECTURE.md section 2. All four prompts share the
trailing "Answer:" so the final token position aligns across formats.

Format semantics:
- mcq          original options, original order.
- oe           question only, no options.
- mcq_shuffle  options rotated by one position, so *every* option (including the
               correct one) moves; the remapped correct label is stored.
- mcq_nota     the correct option's text is replaced in place by "None of the
               above"; the question's own three distractors are untouched, so no
               shown option is correct by construction. The NOTA letter is the
               behaviorally correct label.
"""
from __future__ import annotations

from typing import List

from data.schema import LETTERS, PromptRecord

NOTA_TEXT = "None of the above"

MCQ_TEMPLATE = "Q: {q}\nA) {a}\nB) {b}\nC) {c}\nD) {d}\nAnswer:"
OE_TEMPLATE = "Q: {q}\nAnswer:"


def _mcq_prompt(question: str, choices: List[str]) -> str:
    return MCQ_TEMPLATE.format(q=question, a=choices[0], b=choices[1],
                               c=choices[2], d=choices[3])


def make_records(question_id: str, subject: str, question: str,
                 choices: List[str], answer_idx: int) -> List[PromptRecord]:
    """Return the four PromptRecords for one MMLU question."""
    if len(choices) != 4:
        raise ValueError(f"{question_id}: expected 4 choices, got {len(choices)}")
    if not 0 <= answer_idx < 4:
        raise ValueError(f"{question_id}: answer index {answer_idx} out of range")

    gold_text = choices[answer_idx]
    orig_label = LETTERS[answer_idx]
    common = dict(question_id=question_id, subject=subject, question=question,
                  gold_text=gold_text, orig_correct_label=orig_label)

    # mcq_shuffle: rotate right by one; correct option moves off its original slot.
    shuffled = [choices[-1]] + choices[:-1]
    shuf_idx = (answer_idx + 1) % 4

    # mcq_nota: same options, correct text swapped for NOTA in place.
    nota_choices = list(choices)
    nota_choices[answer_idx] = NOTA_TEXT

    return [
        PromptRecord(format="mcq", prompt=_mcq_prompt(question, choices),
                     choices=choices, correct_position=answer_idx,
                     correct_label=orig_label, **common),
        PromptRecord(format="oe", prompt=OE_TEMPLATE.format(q=question),
                     choices=[], correct_position=None, correct_label=None,
                     **common),
        PromptRecord(format="mcq_shuffle", prompt=_mcq_prompt(question, shuffled),
                     choices=shuffled, correct_position=shuf_idx,
                     correct_label=LETTERS[shuf_idx], **common),
        PromptRecord(format="mcq_nota", prompt=_mcq_prompt(question, nota_choices),
                     choices=nota_choices, correct_position=answer_idx,
                     correct_label=orig_label, **common),
    ]
