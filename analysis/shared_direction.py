"""Is the mcq-to-oe representational gap a single direction, and does removing it help?

FIRS is low across formats. Two readings compete: the gap is a broad, content-bearing
shift, or it is one dominant output-mode direction sitting on top of representations
that are otherwise aligned. The second reading is the interesting one, because if the
gap were a separable additive component then projecting it out should expose whatever
knowledge signal lies underneath.

For each layer in the aggregation window this module forms the per-question difference
stack D = act_mcq - act_oe, takes its leading singular direction, and reports:

- the share of D's total energy (squared Frobenius norm) that direction carries, plus
  the same share for the mean-difference direction as a weaker baseline;
- the window-mean cosine before and after projecting that direction out of *both*
  format activations;
- the construct-validity correlations recomputed on the projected score, which is the
  test that matters. A higher cosine with unchanged correlations means the direction
  was output mode and nothing was hiding beneath it.

Pure post-processing over the saved extraction tensors, no model required. Reads the
same artifacts as metrics.firs and reuses its window definition, so the pre-projection
window mean is checked against scores.csv as an integrity anchor.

Outputs:
    results/shared_direction.json   energy shares, cosines, correlations before/after

'--tag' reads and writes the correspondingly suffixed artifacts.

Run from the repo root:

    uv run python -m analysis.shared_direction [--window-lo 0.5] [--window-hi 0.8] [--tag 5shot]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from metrics.confounds import build_frame
from metrics.firs import artifact_suffix, layerwise_cosine, load_activations, window_layers

_REPO = Path(__file__).resolve().parent.parent
RESULTS_DIR = _REPO / "results"

# -- outcomes and covariates the projected score is re-tested against
OUTCOMES = ("mcq_correct", "shuffle_correct", "match_correct", "correct_on_oe")
COVARIATES = ("option_fraction", "question_len")


def energy_share(d: np.ndarray, direction: np.ndarray) -> float:
    return float(np.sum((d @ direction) ** 2) / np.sum(d ** 2))


def project_out(a: np.ndarray, direction: np.ndarray) -> np.ndarray:
    return a - np.outer(a @ direction, direction)


def analyse_layer(mcq: np.ndarray, oe: np.ndarray) -> dict:
    """Leading-direction energy shares and post-projection cosine for one layer."""
    d = mcq - oe
    # -- economy SVD: D is (n_questions, d_model) with n_questions the smaller side
    _, s, vt = np.linalg.svd(d, full_matrices=False)
    top = vt[0]

    mean_dir = d.mean(axis=0)
    mean_dir = mean_dir / np.linalg.norm(mean_dir)

    mcq_p, oe_p = project_out(mcq, top), project_out(oe, top)
    cos_after = (np.einsum("qd,qd->q", mcq_p, oe_p)
                 / (np.linalg.norm(mcq_p, axis=-1) * np.linalg.norm(oe_p, axis=-1)))

    return {
        "top_direction_energy_share": float(s[0] ** 2 / np.sum(s ** 2)),
        "mean_direction_energy_share": energy_share(d, mean_dir),
        "cos_after": cos_after,
    }


def correlations(firs: np.ndarray, df: pd.DataFrame) -> dict:
    out: Dict[str, float] = {}
    for label in OUTCOMES:
        out[label] = round(float(stats.pointbiserialr(df[label].astype(int), firs)[0]), 4)
    for col in COVARIATES:
        out[col] = round(float(stats.pearsonr(df[col].astype(float), firs)[0]), 4)
    return out


def verify(mean_before: float, scores_mean: float, shares: List[float]) -> None:
    """Gate: the reconstruction must reproduce the published window mean."""
    problems: List[str] = []
    if abs(mean_before - scores_mean) > 1e-4:
        problems.append(f"pre-projection window mean {mean_before:.6f} does not match "
                        f"mean firs in scores.csv {scores_mean:.6f}")
    if not all(0.0 <= v <= 1.0 for v in shares):
        problems.append("an energy share fell outside [0, 1]")

    if problems:
        print("\nVERIFY FAILED:")
        for p in problems:
            print(f"  - {p}")
        raise SystemExit(1)
    print("\nverify: window mean matches scores.csv; energy shares in range")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window-lo", type=float, default=0.5)
    parser.add_argument("--window-hi", type=float, default=0.8)
    parser.add_argument("--tag", default="", help="artifact name suffix, e.g. '5shot'")
    args = parser.parse_args()
    suffix = artifact_suffix(args.tag)

    acts, question_ids = load_activations(("mcq", "oe"), suffix)
    mcq, oe = acts["mcq"], acts["oe"]
    n_q, n_layers, d_model = mcq.shape
    window = window_layers(n_layers, args.window_lo, args.window_hi)
    print(f"loaded mcq/oe: {n_q} questions x {n_layers} layers x {d_model} dims")
    print(f"window: depth [{args.window_lo}, {args.window_hi}] -> "
          f"layers {[int(l) for l in window]}")

    cos_before = layerwise_cosine(mcq, oe)

    print("\n=== leading direction of the mcq-to-oe difference, per layer ===")
    per_layer, cos_after_cols = [], []
    for l in window:
        res = analyse_layer(mcq[:, l], oe[:, l])
        cos_after_cols.append(res["cos_after"])
        per_layer.append({
            "layer": int(l),
            "top_direction_energy_share": round(res["top_direction_energy_share"], 4),
            "mean_direction_energy_share": round(res["mean_direction_energy_share"], 4),
            "mean_cos_before": round(float(cos_before[:, l].mean()), 4),
            "mean_cos_after": round(float(res["cos_after"].mean()), 4),
        })
        e = per_layer[-1]
        print(f"  layer {e['layer']:2d}  top dir {e['top_direction_energy_share']:.1%} "
              f"of energy (mean dir {e['mean_direction_energy_share']:.1%})  "
              f"cos {e['mean_cos_before']:.4f} -> {e['mean_cos_after']:.4f}")

    shares = [e["top_direction_energy_share"] for e in per_layer]
    firs_before = cos_before[:, window].mean(axis=1)
    firs_after = np.stack(cos_after_cols, axis=1).mean(axis=1)

    print(f"\ntop-direction energy share across the window: "
          f"{min(shares):.1%} to {max(shares):.1%}")
    print(f"window-mean cosine: {firs_before.mean():.4f} -> {firs_after.mean():.4f}")

    df = build_frame(suffix).set_index("question_id").loc[list(question_ids)]
    before, after = correlations(firs_before, df), correlations(firs_after, df)

    print("\n=== do the correlations move? ===")
    for key in OUTCOMES + COVARIATES:
        print(f"  firs ~ {key:16s} {before[key]:+.3f} -> {after[key]:+.3f} "
              f"(delta {after[key] - before[key]:+.3f})")
    print(f"  corr(firs, firs_projected) = {np.corrcoef(firs_before, firs_after)[0, 1]:.4f}")

    report = {
        "n_questions": n_q,
        "window_layers": [int(l) for l in window],
        "per_layer": per_layer,
        "top_direction_energy_share_range": [round(min(shares), 4), round(max(shares), 4)],
        "mean_cos_before": round(float(firs_before.mean()), 4),
        "mean_cos_after": round(float(firs_after.mean()), 4),
        "corr_before_after": round(float(np.corrcoef(firs_before, firs_after)[0, 1]), 4),
        "correlations_before": before,
        "correlations_after": after,
    }
    out = RESULTS_DIR / f"shared_direction{suffix}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nsaved -> {out}")

    scores_mean = float(pd.read_csv(RESULTS_DIR / f"scores{suffix}.csv")["firs"].mean())
    verify(float(firs_before.mean()), scores_mean, shares)


if __name__ == "__main__":
    main()
