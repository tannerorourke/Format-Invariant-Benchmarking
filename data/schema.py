"""Record schema for FIRS prompt datasets.

One :class:`PromptRecord` per (question x format). See ARCHITECTURE.md section 3.

The approved core schema is (question_id, subject, correct_label, format, prompt,
model_answer, activation_path). This is a *superset*: it additionally carries the
raw question, the options actually shown in this format, the correct option's
position/text, and the original (unshuffled) correct label -- all needed for
verification here and for scoring/analysis in later checkpoints.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import List, Optional

# Letters used for MCQ option labelling, index-aligned to a 4-choice list.
LETTERS = ("A", "B", "C", "D")

# The four prompt formats (ARCHITECTURE.md section 2).
FORMATS = ("mcq", "oe", "mcq_shuffle", "mcq_nota")


@dataclass
class PromptRecord:
    question_id: str                  # stable id, f"{subject}-{orig_index}"
    subject: str                      # MMLU subject label
    format: str                       # one of FORMATS
    prompt: str                       # exact string fed to the model
    question: str                     # raw question text
    choices: List[str]                # options shown in THIS format ([] for oe)
    correct_position: Optional[int]   # index of the behaviorally-correct choice; None for oe.
                                      # For mcq_nota this is the "None of the above" slot.
    correct_label: Optional[str]      # LETTERS[correct_position]; None for oe
    gold_text: str                    # correct answer text from the original question
    orig_correct_label: str           # correct letter in the original unshuffled MCQ
    model_answer: str = ""            # filled during extraction (Checkpoint 3)
    activation_path: str = ""         # filled during extraction (Checkpoint 3)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "PromptRecord":
        return cls(**json.loads(line))


def write_records(records, path) -> int:
    """Serialize records to a JSONL file; returns the number written."""
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(r.to_json() + "\n")
            n += 1
    return n


def read_records(path) -> List[PromptRecord]:
    """Load records from a JSONL file (round-trips :func:`write_records`)."""
    out: List[PromptRecord] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(PromptRecord.from_json(line))
    return out
