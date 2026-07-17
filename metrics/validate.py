"""Primary validation: does FIRS predict open-ended correctness?

Tests the central claim — a question whose representation
shifts little between MCQ and open-ended form is one the model could answer from the
question alone. Regresses OE correctness on the per-question FIRS score and reports
the point-biserial correlation, a logistic fit, and AUC with a bootstrap CI.

Results are reported over three cuts, because "wrong" has three different meanings
here and they must not be conflated:

- 'all'        every question; an empty continuation counts as an OE failure.
- 'nonempty'   questions the model actually attempted — separates "won't answer"
                 from "answers wrongly".
- 'answerable' questions that are self-contained open-ended (not cloze /
                 Statement-1/2 / option-referential). This is the control for the
                 confound that degenerate items are low-FIRS *and* OE-unanswerable
                 for the same item-level reason, independent of model knowledge.

Run from the repo root ('--tag' reads/writes the suffixed artifacts):

    uv run python -m metrics.validate [--scorer match|judge]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

_REPO = Path(__file__).resolve().parent.parent
RESULTS_DIR = _REPO / "results"
BOOTSTRAP_N = 10000
BOOTSTRAP_SEED = 42


def load_joined(scorer: str, suffix: str = "") -> pd.DataFrame:
    """FIRS scores joined to OE outcomes, one row per question."""
    firs = pd.read_csv(RESULTS_DIR / f"scores{suffix}.csv")
    oe = pd.read_csv(RESULTS_DIR / f"oe_scores{suffix}.csv")
    df = firs.merge(oe.drop(columns=["subject"]), on="question_id", validate="1:1")

    df["correct_on_oe"] = df["match_correct"]
    if scorer == "judge":
        judge_path = RESULTS_DIR / f"oe_judge{suffix}.jsonl"
        verdicts: Dict[str, bool] = {}
        with open(judge_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                verdicts[r["question_id"]] = r["verdict"] == "correct"
        # The judge only re-scores non-empty match-negatives, so it can only flip
        # a false negative to correct; match-positives stand.
        flipped = df["question_id"].map(verdicts).fillna(False).astype(bool)
        df["correct_on_oe"] = df["correct_on_oe"] | flipped
    return df


def auc_bootstrap(score: np.ndarray, label: np.ndarray) -> tuple:
    """AUC of FIRS as a predictor of OE correctness, with a percentile bootstrap CI."""
    auc = roc_auc_score(label, score)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(score)
    boots = []
    for _ in range(BOOTSTRAP_N):
        idx = rng.integers(0, n, n)
        if label[idx].min() == label[idx].max():
            continue  # a resample with one class has no defined AUC
        boots.append(roc_auc_score(label[idx], score[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, lo, hi


def analyse(df: pd.DataFrame, name: str) -> dict:
    """Correlation + logistic fit + AUC for one cut of the data."""
    score = df["firs"].to_numpy()
    label = df["correct_on_oe"].to_numpy().astype(int)
    n, n_correct = len(df), int(label.sum())

    if n_correct == 0 or n_correct == n:
        print(f"\n[{name}] n={n}: only one outcome class — skipped")
        return {"cut": name, "n": n, "n_correct": n_correct, "skipped": True}

    r, p = stats.pointbiserialr(label, score)
    auc, lo, hi = auc_bootstrap(score, label)
    lr = LogisticRegression().fit(score.reshape(-1, 1), label)
    coef = float(lr.coef_[0][0])

    print(f"\n[{name}] n={n}, OE-correct {n_correct} ({n_correct / n:.1%})")
    print(f"  point-biserial r = {r:+.3f}  (p = {p:.3g})")
    print(f"  logistic coef    = {coef:+.3f} per unit FIRS "
          f"({'higher FIRS -> more OE-correct' if coef > 0 else 'higher FIRS -> less OE-correct'})")
    print(f"  AUC              = {auc:.3f}  [95% CI {lo:.3f}, {hi:.3f}]")
    print(f"  mean FIRS        = {df.loc[df.correct_on_oe, 'firs'].mean():.4f} (correct) "
          f"vs {df.loc[~df.correct_on_oe, 'firs'].mean():.4f} (incorrect)")
    return {"cut": name, "n": n, "n_correct": n_correct,
            "pointbiserial_r": round(float(r), 4), "p_value": float(p),
            "logistic_coef": round(coef, 4), "auc": round(float(auc), 4),
            "auc_ci95": [round(float(lo), 4), round(float(hi), 4)],
            "mean_firs_correct": round(float(df.loc[df.correct_on_oe, "firs"].mean()), 4),
            "mean_firs_incorrect": round(float(df.loc[~df.correct_on_oe, "firs"].mean()), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scorer", choices=("match", "judge"), default="match",
                        help="deterministic normalized match, or match + LLM-judge flips")
    parser.add_argument("--tag", default="",
                        help="artifact name suffix, e.g. '5shot'")
    args = parser.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""

    df = load_joined(args.scorer, suffix)
    print(f"scorer: {args.scorer} | {len(df)} questions | "
          f"OE-correct {int(df.correct_on_oe.sum())}")

    cuts = {
        "all": df,
        "nonempty": df[df.nonempty],
        "answerable": df[~df.oe_degenerate],
        "answerable_nonempty": df[~df.oe_degenerate & df.nonempty],
    }
    report = {"scorer": args.scorer,
              "results": [analyse(d, name) for name, d in cuts.items()]}

    out = RESULTS_DIR / f"validation_{args.scorer}{suffix}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nsaved -> {out}")

    verify(report)


def verify(report: dict) -> None:
    """Integrity gate, then claim assessment.

    These are separate on purpose. The gate asks whether the statistics were computed
    validly and fails the run when they were not. Whether the hypothesis holds is a
    *result*, reported either way — a refuted claim is a finding, not a broken pipeline,
    and a gate that exits non-zero on an unwelcome direction would only invite tuning
    until it passes.
    """
    problems: List[str] = []
    by_cut = {r["cut"]: r for r in report["results"] if not r.get("skipped")}
    for cut in ("all", "nonempty", "answerable"):
        r = by_cut.get(cut)
        if r is None:
            problems.append(f"cut '{cut}' missing or single-class")
            continue
        if not 0.0 <= r["auc"] <= 1.0 or np.isnan(r["auc"]):
            problems.append(f"{cut}: AUC out of range ({r['auc']})")
        lo, hi = r["auc_ci95"]
        if not lo <= r["auc"] <= hi:
            problems.append(f"{cut}: AUC {r['auc']} outside its own CI [{lo}, {hi}]")
    if problems:
        print("\nVERIFY FAILED (artifacts were still saved):")
        for p in problems:
            print(f"  - {p}")
        raise SystemExit(1)
    print("verify: statistics computed validly for every cut")

    print("\n--- claim assessment ---")
    print("claim: high FIRS (stable representation) -> more likely correct open-ended")
    for cut in ("all", "nonempty", "answerable", "answerable_nonempty"):
        r = by_cut.get(cut)
        if r is None:
            continue
        lo, hi = r["auc_ci95"]
        if lo > 0.5:
            verdict = "SUPPORTED"
        elif hi < 0.5:
            verdict = "CONTRADICTED (effect is significant in the opposite direction)"
        else:
            verdict = "not supported (CI includes chance)"
        print(f"  {cut:20s} r={r['pointbiserial_r']:+.3f}  AUC={r['auc']:.3f} "
              f"[{lo:.3f}, {hi:.3f}]  -> {verdict}")


if __name__ == "__main__":
    main()
