"""Activation extraction: formatted prompt -> residual stream at the final token.

Checkpoint 2 (ARCHITECTURE.md sections 5 & 7). For each prompt we run one forward
pass with a ``resid_post`` cache and capture, at the **final token position** (the
token after the shared ``Answer:`` suffix), the residual-stream vector of **every**
layer -> ``(n_layers, d_model)``. We also record the greedy single-token decode.

Capture point is ``resid_post`` (block output), decided here: it is the vector that
propagates to the next block and, at the final block, feeds ``ln_final`` -> unembed.
``resid_pre`` would double-count the same vectors across adjacent layers.

Checkpoint 3 adds the full run: every question x every format, per-format float16
tensors ``results/act_{format}.pt`` of shape ``(n_questions, n_layers, d_model)``,
model outputs (``results/outputs.jsonl``) and behavioral accuracy
(``results/behavioral_summary.json``). For ``oe`` prompts the behavioral output is a
greedy continuation of <= 16 new tokens truncated at the first newline
(ARCHITECTURE.md section 5); for the MCQ formats it is the greedy next token.

This module is the only code that touches the model; downstream metrics run over the
saved tensors. Run from the repo root:

    uv run python -m extraction.extract --subset 10      # Checkpoint 2 validation subset
    uv run python -m extraction.extract --full           # Checkpoint 3 full run
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformer_lens import HookedTransformer

from data.schema import FORMATS, LETTERS, PromptRecord, read_records, write_records

DEFAULT_MODEL = "google/gemma-2-2b"
_REPO = Path(__file__).resolve().parent.parent
PROMPTS_PATH = _REPO / "data" / "prompts.jsonl"
RESULTS_DIR = _REPO / "results"


def load_model(model_name: str = DEFAULT_MODEL) -> HookedTransformer:
    """Load the model in bfloat16 (ARCHITECTURE.md section 5: float32 will not fit 8 GB).

    Loaded without TransformerLens weight processing: ``from_pretrained`` upcasts the
    full state dict to float32 while folding (>27 GB peak for Gemma-2-2B, beyond this
    machine), and of the processing steps only ``center_writing_weights`` would alter
    ``resid_post`` — Gemma's RMSNorm fold is resid-preserving and ``center_unembed``
    is disabled by logit softcapping. Activations are therefore in the raw-weight
    basis (mean direction retained).
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HookedTransformer.from_pretrained_no_processing(
        model_name, device=device, dtype=torch.bfloat16
    )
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


# --- Checkpoint 3: full run & behavioral outputs ---------------------------------

GEN_MAX_NEW_TOKENS = 16  # oe continuation budget (ARCHITECTURE.md section 5)


@torch.no_grad()
def greedy_continuation(model: HookedTransformer, prompt: str,
                        max_new_tokens: int = GEN_MAX_NEW_TOKENS) -> str:
    """Greedy short continuation for ``oe`` prompts, truncated at the first newline.

    Correctness scoring over this string lands in Checkpoint 5; here we only record it.
    """
    tokens = model.to_tokens(prompt)
    out = model.generate(tokens, max_new_tokens=max_new_tokens, do_sample=False,
                         stop_at_eos=True, verbose=False, return_type="tokens")
    continuation = model.tokenizer.decode(out[0, tokens.shape[1]:],
                                          skip_special_tokens=True)
    return continuation.split("\n")[0].strip()


def parse_letter(model_answer: str) -> Optional[str]:
    """The A-D letter in a greedy MCQ decode (e.g. ' A' -> 'A'), or None."""
    s = model_answer.strip().upper()
    return s[0] if s and s[0] in LETTERS else None


def behavioral_summary(records: List[PromptRecord], model_name: str) -> dict:
    """Per-format behavioral accuracy (MCQ letter match) + oe output coverage."""
    summary: dict = {"model": model_name, "n_records": len(records)}
    for fmt in ("mcq", "mcq_shuffle", "mcq_nota"):
        rows = [r for r in records if r.format == fmt]
        parsed = [(parse_letter(r.model_answer), r.correct_label) for r in rows]
        n_correct = sum(p == gold for p, gold in parsed)
        summary[fmt] = {
            "n": len(rows),
            "n_letter_parsed": sum(p is not None for p, _ in parsed),
            "n_correct": n_correct,
            "accuracy": n_correct / len(rows) if rows else None,
            "letter_distribution": {str(k): v for k, v in
                                    Counter(p for p, _ in parsed).items()},
        }
    oe_rows = [r for r in records if r.format == "oe"]
    summary["oe"] = {
        "n": len(oe_rows),
        "n_nonempty": sum(bool(r.model_answer) for r in oe_rows),
        "note": "oe correctness scoring is Checkpoint 5",
    }
    return summary


def run_full(model_name: str) -> None:
    """Extract all questions x all formats; save tensors + outputs + accuracy."""
    records = read_records(PROMPTS_PATH)

    # Canonical question order = first appearance in prompts.jsonl; row i of every
    # per-format tensor is question q_order[i] (activation_path keys into this).
    q_order: List[str] = []
    seen = set()
    for r in records:
        if r.question_id not in seen:
            seen.add(r.question_id)
            q_order.append(r.question_id)
    row = {qid: i for i, qid in enumerate(q_order)}
    n_q = len(q_order)
    print(f"full run: {n_q} questions x {len(FORMATS)} formats = {len(records)} prompts",
          flush=True)

    model = load_model(model_name)
    n_layers, d_model = model.cfg.n_layers, model.cfg.d_model
    print(f"model: {model_name} | n_layers={n_layers} d_model={d_model} "
          f"| device={model.cfg.device}", flush=True)

    acts = {fmt: np.zeros((n_q, n_layers, d_model), dtype=np.float32)
            for fmt in FORMATS}
    filled = {fmt: np.zeros(n_q, dtype=bool) for fmt in FORMATS}
    final_by_qid: Dict[str, Dict[str, int]] = defaultdict(dict)

    for r in tqdm(records, desc="extract", unit="prompt"):
        a, final_id, next_token = extract_one(model, r.prompt)
        i = row[r.question_id]
        acts[r.format][i] = a
        filled[r.format][i] = True
        final_by_qid[r.question_id][r.format] = final_id
        r.model_answer = (greedy_continuation(model, r.prompt)
                          if r.format == "oe" else next_token)
        r.activation_path = f"act_{r.format}.pt:{i}"

    # Save first, verify after: extraction is the expensive artifact, a failed
    # check should not throw it away (ARCHITECTURE.md section 7, decision 4).
    RESULTS_DIR.mkdir(exist_ok=True)
    for fmt in FORMATS:
        t = torch.from_numpy(acts[fmt]).to(torch.float16)
        out = RESULTS_DIR / f"act_{fmt}.pt"
        torch.save({"acts": t, "question_ids": q_order, "format": fmt,
                    "model": model_name, "hook": "resid_post"}, out)
        print(f"saved -> {out}  {tuple(t.shape)} float16")

    write_records(records, RESULTS_DIR / "outputs.jsonl")
    summary = behavioral_summary(records, model_name)
    with open(RESULTS_DIR / "behavioral_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"saved -> {RESULTS_DIR / 'outputs.jsonl'} ({len(records)} records)")
    print(f"saved -> {RESULTS_DIR / 'behavioral_summary.json'}")

    verify_full(model, acts, filled, final_by_qid, summary, n_q)


def verify_full(model, acts, filled, final_by_qid, summary, n_q) -> None:
    """Checkpoint 3 verification gate: shapes, NaNs/inf, alignment, believable accuracy."""
    problems: List[str] = []
    n_layers, d_model = model.cfg.n_layers, model.cfg.d_model
    for fmt in FORMATS:
        if not filled[fmt].all():
            problems.append(f"{fmt}: {int((~filled[fmt]).sum())} rows never filled")
        if acts[fmt].shape != (n_q, n_layers, d_model):
            problems.append(f"{fmt}: bad shape {acts[fmt].shape}")
        if np.isnan(acts[fmt]).any():
            problems.append(f"{fmt}: NaNs in activations")
        max_abs = float(np.abs(acts[fmt]).max())
        if max_abs >= 65504:  # float16 max — the saved tensor would contain inf
            problems.append(f"{fmt}: float16 overflow (max |x| = {max_abs:.3g})")
    misaligned = [qid for qid, fmts in final_by_qid.items()
                  if len(set(fmts.values())) != 1]
    if misaligned:
        problems.append(f"final token misaligned across formats for {len(misaligned)} "
                        f"questions, e.g. {misaligned[:3]}")

    print("\n--- behavioral accuracy ---")
    for fmt in ("mcq", "mcq_shuffle", "mcq_nota"):
        s = summary[fmt]
        print(f"{fmt:12s} acc={s['accuracy']:.3f}  "
              f"({s['n_correct']}/{s['n']}, letters parsed {s['n_letter_parsed']})")
    if not 0.25 <= summary["mcq"]["accuracy"] <= 0.90:
        problems.append(f"mcq accuracy {summary['mcq']['accuracy']:.3f} outside "
                        f"believable range [0.25, 0.90] for Gemma-2-2B on MMLU")
    print(f"{'oe':12s} {summary['oe']['n_nonempty']}/{summary['oe']['n']} "
          f"non-empty continuations (scored in Checkpoint 5)")

    if problems:
        print("\nVERIFY FAILED (artifacts were still saved):")
        for p in problems:
            print(f"  - {p}")
        raise SystemExit(1)
    print("\nverify: all Checkpoint 3 gates passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--subset", type=int, default=10,
                        help="number of questions (x4 formats each) to extract")
    parser.add_argument("--full", action="store_true",
                        help="run every question and save per-format tensors")
    args = parser.parse_args()
    if args.full:
        run_full(args.model)
    else:
        run_subset(args.subset, args.model)


if __name__ == "__main__":
    main()
