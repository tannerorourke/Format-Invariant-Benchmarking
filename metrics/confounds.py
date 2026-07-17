"""Construct-validity checks on FIRS: what does the score actually measure?

The primary validation (metrics/validate.py) contradicts the central claim —
higher FIRS goes with *worse* open-ended performance.
This module asks whether FIRS carries format-exploitation information at all, by
testing what else it tracks. Each check is a prediction the construct makes:

1. **Prompt geometry.** FIRS should reflect representational content, not the shape
   of the prompt. Correlating it with the option fraction of the MCQ prompt
   (options / total tokens) tests whether it is partly a length artefact.

2. **Format specificity.** FIRS is supposed to predict *open-ended* fragility. If it
   predicts plain MCQ accuracy as strongly, it is tracking general question
   difficulty rather than anything about format.

3. **Option-content sensitivity.** 'mcq_nota' destroys the correct option's text
   while keeping the template. If FIRS measures how much the options contribute to
   the representation, 'firs_nota' must differ from 'firs' substantially. If the
   two are near-identical, the score is driven by the template rather than by what
   the options say.

4. **The claim, conditioned.** Format exploitation is defined on items the model gets
   *right* on MCQ: an exploiter is MCQ-correct but OE-wrong, a knower is correct on
   both. Restricted to MCQ-correct items, FIRS must separate the two.

Writes 'results/confound_report.json'.

Run from the repo root ('--tag' reads/writes the suffixed artifacts):

    uv run python -m metrics.confounds
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from data.schema import LETTERS, read_records

_REPO = Path(__file__).resolve().parent.parent
RESULTS_DIR = _REPO / "results"


def build_frame(suffix: str = "") -> pd.DataFrame:
    """FIRS scores + OE outcomes + MCQ behaviour + prompt geometry, per question."""
    by_qid: Dict[str, dict] = {}
    for r in read_records(RESULTS_DIR / f"outputs{suffix}.jsonl"):
        by_qid.setdefault(r.question_id, {})[r.format] = r

    def letter(ans: str):
        s = ans.strip().upper()
        return s[0] if s and s[0] in LETTERS else None

    rows = []
    for qid, fmts in by_qid.items():
        oe_len = len(fmts["oe"].prompt.split())
        mcq_len = len(fmts["mcq"].prompt.split())
        rows.append({
            "question_id": qid,
            "mcq_correct": letter(fmts["mcq"].model_answer) == fmts["mcq"].correct_label,
            "shuffle_correct": (letter(fmts["mcq_shuffle"].model_answer)
                                == fmts["mcq_shuffle"].correct_label),
            "question_len": oe_len,
            "option_len": mcq_len - oe_len,
            "option_fraction": (mcq_len - oe_len) / mcq_len,
        })
    behaviour = pd.DataFrame(rows)

    firs = pd.read_csv(RESULTS_DIR / f"scores{suffix}.csv")
    oe = pd.read_csv(RESULTS_DIR / f"oe_scores{suffix}.csv").drop(columns=["subject"])
    df = firs.merge(oe, on="question_id", validate="1:1") \
             .merge(behaviour, on="question_id", validate="1:1")

    judge = {}
    with open(RESULTS_DIR / f"oe_judge{suffix}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            judge[r["question_id"]] = r["verdict"] == "correct"
    df["correct_on_oe"] = (df["match_correct"]
                           | df["question_id"].map(judge).fillna(False).astype(bool))
    return df


def partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Correlation of x and y with the linear effect of z removed from both."""
    rxy = stats.pearsonr(x, y)[0]
    rxz = stats.pearsonr(x, z)[0]
    ryz = stats.pearsonr(y, z)[0]
    return float((rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="",
                        help="artifact name suffix, e.g. '5shot'")
    args = parser.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""

    df = build_frame(suffix)
    report: dict = {"n_questions": len(df)}

    print("=== 1. prompt geometry ===")
    geom = {}
    for col in ("question_len", "option_len", "option_fraction"):
        r, p = stats.pearsonr(df[col], df["firs"])
        rho, _ = stats.spearmanr(df[col], df["firs"])
        geom[col] = {"pearson_r": round(float(r), 4), "p_value": float(p),
                     "spearman_rho": round(float(rho), 4),
                     "r_squared": round(float(r ** 2), 4)}
        print(f"  firs ~ {col:16s} r={r:+.3f} (p={p:.2g})  rho={rho:+.3f}  "
              f"R^2={r ** 2:.3f}")
    report["prompt_geometry"] = geom
    print(f"  -> option_fraction alone explains "
          f"{geom['option_fraction']['r_squared']:.0%} of FIRS variance")

    print("\n=== 2. format specificity ===")
    spec = {}
    for label in ("mcq_correct", "shuffle_correct", "correct_on_oe"):
        r, p = stats.pointbiserialr(df[label].astype(int), df["firs"])
        spec[label] = {"pointbiserial_r": round(float(r), 4), "p_value": float(p)}
        print(f"  firs ~ {label:16s} r={r:+.3f} (p={p:.2g})")
    report["format_specificity"] = spec
    print("  -> a format-exploitation score should track OE outcome, not MCQ accuracy")

    print("\n=== 3. option-content sensitivity ===")
    content = {
        "mean_firs_mcq_vs_oe": round(float(df["firs"].mean()), 4),
        "mean_firs_nota_oe_vs_nota": round(float(df["firs_nota"].mean()), 4),
        "mean_firs_shuffle_mcq_vs_mcq": round(float(df["firs_shuffle"].mean()), 4),
        "corr_firs_firs_nota": round(float(df["firs"].corr(df["firs_nota"])), 4),
        "template_gap": round(float(df["firs_shuffle"].mean() - df["firs"].mean()), 4),
        "option_content_gap": round(float(df["firs_nota"].mean() - df["firs"].mean()), 4),
    }
    print(f"  same template      (mcq vs mcq_shuffle) mean cos = "
          f"{content['mean_firs_shuffle_mcq_vs_mcq']:.4f}")
    print(f"  cross template     (mcq vs oe)          mean cos = "
          f"{content['mean_firs_mcq_vs_oe']:.4f}")
    print(f"  cross template,\n"
          f"    correct option gutted (oe vs nota)    mean cos = "
          f"{content['mean_firs_nota_oe_vs_nota']:.4f}")
    print(f"  -> template switch moves cosine by {content['template_gap']:+.3f}; "
          f"destroying the correct option's text moves it by "
          f"{content['option_content_gap']:+.3f}")
    print(f"  -> corr(firs, firs_nota) = {content['corr_firs_firs_nota']:.4f}")
    report["option_content_sensitivity"] = content

    print("\n=== 4. the claim, conditioned on MCQ-correct ===")
    cond = []
    cuts = {
        "mcq_correct": df[df.mcq_correct],
        "mcq_correct_attempted_oe": df[df.mcq_correct & df.nonempty],
        "mcq_correct_answerable": df[df.mcq_correct & ~df.oe_degenerate],
    }
    for name, sub in cuts.items():
        knower = sub[sub.correct_on_oe]
        exploiter = sub[~sub.correct_on_oe]
        if len(knower) < 5 or len(exploiter) < 5:
            print(f"  [{name}] too few in a cell — skipped")
            continue
        r, p = stats.pointbiserialr(sub.correct_on_oe.astype(int), sub.firs)
        auc = float(roc_auc_score(sub.correct_on_oe.astype(int), sub.firs))
        entry = {"cut": name, "n": len(sub), "n_knower": len(knower),
                 "n_exploiter": len(exploiter),
                 "mean_firs_knower": round(float(knower.firs.mean()), 4),
                 "mean_firs_exploiter": round(float(exploiter.firs.mean()), 4),
                 "pointbiserial_r": round(float(r), 4), "p_value": float(p),
                 "auc": round(auc, 4),
                 "claim_supported": bool(r > 0 and p < 0.05)}
        cond.append(entry)
        print(f"  [{name}] n={len(sub)} knower={len(knower)} exploiter={len(exploiter)}")
        print(f"    mean FIRS {knower.firs.mean():.4f} (knower) vs "
              f"{exploiter.firs.mean():.4f} (exploiter)  r={r:+.3f} (p={p:.3g})  "
              f"AUC={auc:.3f} -> "
              f"{'SUPPORTED' if entry['claim_supported'] else 'NOT SUPPORTED'}")
    report["claim_conditioned_on_mcq_correct"] = cond

    print("\n=== 5. does the OE effect survive the geometry control? ===")
    ne = df[df.nonempty]
    surv = {
        "n": len(ne),
        "raw_r": round(float(stats.pointbiserialr(ne.correct_on_oe.astype(int),
                                                  ne.firs)[0]), 4),
        "partial_r_given_option_fraction": round(partial_corr(
            ne.firs.values, ne.correct_on_oe.astype(float).values,
            ne.option_fraction.values), 4),
        "partial_r_given_question_len": round(partial_corr(
            ne.firs.values, ne.correct_on_oe.astype(float).values,
            ne.question_len.values.astype(float)), 4),
    }
    print(f"  non-empty subset (n={surv['n']}): raw r={surv['raw_r']:+.3f}, "
          f"controlling option_fraction r={surv['partial_r_given_option_fraction']:+.3f}, "
          f"controlling question_len r={surv['partial_r_given_question_len']:+.3f}")
    report["geometry_control"] = surv

    out = RESULTS_DIR / f"confound_report{suffix}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
