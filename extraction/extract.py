"""Activation extraction: formatted prompt -> residual stream at the final token.

Checkpoint 2 (ARCHITECTURE.md sections 5 & 7). For each prompt we run one forward
pass with a ``resid_post`` cache and capture, at the **final token position** (the
token after the shared ``Answer:`` suffix), the residual-stream vector of **every**
layer -> ``(n_layers, d_model)``. We also record the greedy single-token decode.

Capture point is ``resid_post`` (block output), decided here: it is the vector that
propagates to the next block and, at the final block, feeds ``ln_final`` -> unembed.
``resid_pre`` would double-count the same vectors across adjacent layers.

This module is the only code that touches the model; downstream metrics run over the
saved tensors. Run from the repo root:

    uv run python -m extraction.extract --subset 10      # Checkpoint 2 validation subset
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from transformer_lens import HookedTransformer

from data.schema import PromptRecord, read_records

DEFAULT_MODEL = "google/gemma-2-2b"
_REPO = Path(__file__).resolve().parent.parent
PROMPTS_PATH = _REPO / "data" / "prompts.jsonl"
RESULTS_DIR = _REPO / "results"


def load_model(model_name: str = DEFAULT_MODEL) -> HookedTransformer:
    """Load the model in bfloat16 (ARCHITECTURE.md section 5: float32 will not fit 8 GB)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HookedTransformer.from_pretrained(model_name, device=device,
                                              dtype=torch.bfloat16)
    model.eval()
    return model


def _resid_post_filter(name: str) -> bool:
    return name.endswith("hook_resid_post")


@torch.no_grad()
def extract_one(model: HookedTransformer, prompt: str) -> Tuple[np.ndarray, int, str]:
    """Extract one prompt.

    Returns ``(acts, final_token_id, next_token)``:
    - ``acts``           float32 ndarray ``(n_layers, d_model)`` — resid_post at the
                         final token position, stacked low->high layer.
    - ``final_token_id`` id of the prompt's last token (final-token alignment check).
    - ``next_token``     greedy next-token decode (the model's answer for MCQ formats).
    """
    tokens = model.to_tokens(prompt)  # (1, seq); BOS prepended by default
    logits, cache = model.run_with_cache(
        tokens, names_filter=_resid_post_filter, return_type="logits"
    )
    acts = torch.stack(
        [cache[f"blocks.{layer}.hook_resid_post"][0, -1, :]
         for layer in range(model.cfg.n_layers)]
    )  # (n_layers, d_model)
    acts = acts.to(torch.float32).cpu().numpy()
    final_token_id = int(tokens[0, -1].item())
    next_token = model.tokenizer.decode([int(logits[0, -1].argmax())])
    return acts, final_token_id, next_token


def extract_records(
    model: HookedTransformer, records: List[PromptRecord]
) -> Tuple[np.ndarray, List[int], List[PromptRecord]]:
    """Extract a list of records. Fills ``model_answer`` in place.

    Returns ``(acts_stack, final_token_ids, records)`` where ``acts_stack`` is a
    float32 ndarray ``(len(records), n_layers, d_model)``.
    """
    acts_list, final_ids = [], []
    for r in records:
        acts, final_id, next_token = extract_one(model, r.prompt)
        r.model_answer = next_token
        acts_list.append(acts)
        final_ids.append(final_id)
    return np.stack(acts_list), final_ids, records


def first_n_questions(records: List[PromptRecord], n: int) -> List[PromptRecord]:
    """The records of the first ``n`` distinct question_ids, in file order (all formats)."""
    order: List[str] = []
    for r in records:
        if r.question_id not in order:
            order.append(r.question_id)
    keep = set(order[:n])
    return [r for r in records if r.question_id in keep]


def verify_subset(model: HookedTransformer, records: List[PromptRecord],
                  acts: np.ndarray, final_ids: List[int]) -> None:
    """Checkpoint 2 verification gate (ARCHITECTURE.md section 7, decision 2)."""
    n_layers, d_model = model.cfg.n_layers, model.cfg.d_model
    assert acts.shape == (len(records), n_layers, d_model), acts.shape
    assert not np.isnan(acts).any(), "NaNs in activations"

    # Final-token alignment: all four formats of a question end on the same token.
    by_qid = defaultdict(dict)
    for r, fid in zip(records, final_ids):
        by_qid[r.question_id][r.format] = fid
    for qid, fmts in by_qid.items():
        assert set(fmts) == {"mcq", "oe", "mcq_shuffle", "mcq_nota"}, qid
        assert len(set(fmts.values())) == 1, f"{qid}: final token differs across formats {fmts}"

    shared = model.tokenizer.decode([final_ids[0]])
    print(f"verify: acts {acts.shape} float32, no NaNs; "
          f"final token aligned across all 4 formats for {len(by_qid)} questions "
          f"(shared last token = {shared!r})")


def run_subset(n: int, model_name: str) -> None:
    records = read_records(PROMPTS_PATH)
    subset = first_n_questions(records, n)
    print(f"subset: {n} questions x 4 formats = {len(subset)} prompts", flush=True)

    model = load_model(model_name)
    print(f"model: {model_name} | n_layers={model.cfg.n_layers} "
          f"d_model={model.cfg.d_model} | device={model.cfg.device}", flush=True)

    acts, final_ids, subset = extract_records(model, subset)
    verify_subset(model, subset, acts, final_ids)

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"subset_act_n{n}.pt"
    torch.save({"acts": torch.from_numpy(acts),
                "records": [r.to_json() for r in subset]}, out)
    print(f"saved -> {out}")

    # Show a couple of decoded answers as a spot-check.
    print("\n--- sample greedy decodes ---")
    for r in subset[:8]:
        print(f"[{r.question_id}] {r.format:11s} answer={r.model_answer!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--subset", type=int, default=10,
                        help="number of questions (x4 formats each) to extract")
    args = parser.parse_args()
    run_subset(args.subset, args.model)


if __name__ == "__main__":
    main()
