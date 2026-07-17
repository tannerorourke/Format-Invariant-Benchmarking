"""FIRS core metric: per-question cosine similarity between format representations.

Pure post-processing over the saved extraction tensors — no model required.
For each question q and layer l:

    firs[q, l]         = cos( act_mcq[q, l],  act_oe[q, l] )
    firs_shuffle[q, l] = cos( act_mcq[q, l],  act_mcq_shuffle[q, l] )
    firs_nota[q, l]    = cos( act_oe[q, l],   act_mcq_nota[q, l] )

Per-question scalars average the layer scores over a mid-to-late depth window
(default 50-80%), exposed as CLI flags and
sanity-checked against the layer-wise profile (analysis/layer_profile.py).

Outputs:
    results/scores.csv      one row per question: id, subject, the three scalars
    results/firs_layers.npz full (n_questions, n_layers) score matrices + window info

'--tag' reads and writes the correspondingly suffixed artifacts
('act_{format}_{tag}.pt' -> 'scores_{tag}.csv', 'firs_layers_{tag}.npz').

Run from the repo root:

    uv run python -m metrics.firs [--window-lo 0.5] [--window-hi 0.8] [--tag 5shot]
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from data.schema import read_records

_REPO = Path(__file__).resolve().parent.parent
RESULTS_DIR = _REPO / "results"

# (score name, format A, format B) — cosine is taken between A and B activations.
METRIC_PAIRS = (
    ("firs", "mcq", "oe"),
    ("firs_shuffle", "mcq", "mcq_shuffle"),
    ("firs_nota", "oe", "mcq_nota"),
)


def artifact_suffix(tag: str) -> str:
    return f"_{tag}" if tag else ""


def load_activations(formats: Tuple[str, ...],
                     suffix: str = "") -> Tuple[Dict[str, np.ndarray], List[str]]:
    """Load per-format activation tensors as float32, aligned on question order.

    Every 'act_{fmt}.pt' stores its row-order 'question_ids'; alignment across
    formats is asserted rather than assumed.
    """
    acts: Dict[str, np.ndarray] = {}
    question_ids: List[str] = []
    for fmt in formats:
        payload = torch.load(RESULTS_DIR / f"act_{fmt}{suffix}.pt", map_location="cpu",
                             weights_only=False)
        acts[fmt] = payload["acts"].to(torch.float32).numpy()
        if not question_ids:
            question_ids = list(payload["question_ids"])
        elif list(payload["question_ids"]) != question_ids:
            raise ValueError(f"question order in act_{fmt}{suffix}.pt differs "
                             f"from other formats")
    return acts, question_ids


def layerwise_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity for stacks shaped (n_questions, n_layers, d_model)."""
    dot = np.einsum("qld,qld->ql", a, b)
    norm = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return dot / norm


def window_layers(n_layers: int, lo: float, hi: float) -> np.ndarray:
    """Layer indices whose depth fraction lies in [lo, hi].

    'resid_post' of block l is the representation after l+1 of the n_layers blocks,
    so its depth fraction is (l+1) / n_layers.
    """
    depth = (np.arange(n_layers) + 1) / n_layers
    idx = np.where((depth >= lo) & (depth <= hi))[0]
    if idx.size == 0:
        raise ValueError(f"window [{lo}, {hi}] selects no layers out of {n_layers}")
    return idx


def subject_map(suffix: str = "") -> Dict[str, str]:
    """question_id -> MMLU subject, from the extraction record dump."""
    outputs = RESULTS_DIR / f"outputs{suffix}.jsonl"
    return {r.question_id: r.subject for r in read_records(outputs)}


def verify(layer_scores: Dict[str, np.ndarray], scores: pd.DataFrame,
           window: np.ndarray, n_layers: int) -> None:
    """Gate: finite scores in [-1, 1], sane distributions, window inside the profile."""
    problems: List[str] = []
    for name, mat in layer_scores.items():
        if not np.isfinite(mat).all():
            problems.append(f"{name}: non-finite layer scores")
        if mat.min() < -1.0001 or mat.max() > 1.0001:
            problems.append(f"{name}: cosine outside [-1, 1] "
                            f"(min {mat.min():.4f}, max {mat.max():.4f})")

    print("\n--- score distributions (aggregated over window "
          f"layers {window[0]}-{window[-1]} of {n_layers}) ---")
    for name, _, _ in METRIC_PAIRS:
        s = scores[name]
        print(f"{name:13s} mean={s.mean():.4f} std={s.std():.4f} "
              f"min={s.min():.4f} p25={s.quantile(.25):.4f} "
              f"median={s.median():.4f} p75={s.quantile(.75):.4f} max={s.max():.4f}")
        if s.std() < 1e-4:
            problems.append(f"{name}: degenerate distribution (std ~ 0)")

    # firs_shuffle compares two same-template MCQ prompts; firs crosses templates.
    # A shuffle distribution not clearly above firs would say the metric is not
    # picking up format at all.
    if scores["firs_shuffle"].median() <= scores["firs"].median():
        problems.append("firs_shuffle median not above firs median — same-format "
                        "similarity should exceed cross-format similarity")

    if problems:
        print("\nVERIFY FAILED (artifacts were still saved):")
        for p in problems:
            print(f"  - {p}")
        raise SystemExit(1)
    print("\nverify: all FIRS metric gates passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window-lo", type=float, default=0.5,
                        help="lower depth fraction of the aggregation window")
    parser.add_argument("--window-hi", type=float, default=0.8,
                        help="upper depth fraction of the aggregation window")
    parser.add_argument("--tag", default="",
                        help="artifact name suffix, e.g. '5shot'")
    args = parser.parse_args()
    suffix = artifact_suffix(args.tag)

    formats = tuple(dict.fromkeys(f for _, a, b in METRIC_PAIRS for f in (a, b)))
    acts, question_ids = load_activations(formats, suffix)
    n_q, n_layers, d_model = acts[formats[0]].shape
    print(f"loaded {len(acts)} tensors: {n_q} questions x {n_layers} layers "
          f"x {d_model} dims")

    layer_scores = {name: layerwise_cosine(acts[a], acts[b])
                    for name, a, b in METRIC_PAIRS}
    window = window_layers(n_layers, args.window_lo, args.window_hi)
    print(f"aggregation window: depth [{args.window_lo}, {args.window_hi}] -> "
          f"layers {[int(l) for l in window]}")

    subjects = subject_map(suffix)
    scores = pd.DataFrame({
        "question_id": question_ids,
        "subject": [subjects[qid] for qid in question_ids],
        **{name: layer_scores[name][:, window].mean(axis=1)
           for name, _, _ in METRIC_PAIRS},
    })

    scores_path = RESULTS_DIR / f"scores{suffix}.csv"
    scores.to_csv(scores_path, index=False)
    print(f"saved -> {scores_path} ({len(scores)} rows)")

    layers_path = RESULTS_DIR / f"firs_layers{suffix}.npz"
    np.savez_compressed(
        layers_path,
        question_ids=np.array(question_ids),
        window_layers=window,
        window_fractions=np.array([args.window_lo, args.window_hi]),
        **{f"{name}_layers": layer_scores[name] for name, _, _ in METRIC_PAIRS},
    )
    print(f"saved -> {layers_path}")

    verify(layer_scores, scores, window, n_layers)


if __name__ == "__main__":
    main()
