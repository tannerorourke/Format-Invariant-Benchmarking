"""Paper figures: four 300-dpi PNGs over the saved 0-shot and 5-shot artifacts.

  fig1_layer_profile.png   layer-wise cosine profiles with the aggregation window
  fig2_paraphrase_gap.png  FIRS by open-ended correctness group, 5-shot
  fig3_auc_forest.png      primary AUC with bootstrap CIs, scorer x condition x cut
  fig4_diagnostics.png     template dominance vs option-content blindness; prompt
                           geometry contamination

Pure post-processing over saved scores and JSON reports; no model, no GPU, no
activation tensors. Figures go to analysis/figures/ unless '--out' redirects them,
which is how a paper build collects them into its own source directory.

Run from the repo root:

    uv run python -m analysis.figures [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # -- headless; the default backend blocks on the WSLg display socket
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
RESULTS = _REPO / "results"
FIGURES_DIR = _REPO / "analysis" / "figures"

# -- reference categorical palette, slots 1-3 (validated all-pairs, light mode)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.edgecolor": BASELINE, "axes.linewidth": 0.8,
    "axes.labelcolor": INK, "axes.titlesize": 9.5, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "legend.fontsize": 8,
})


def despine(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def fig1_layer_profile(out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, suffix, title in zip(axes, ["", "_5shot"], ["0-shot", "5-shot"]):
        z = np.load(RESULTS / f"firs_layers{suffix}.npz")
        layers = np.arange(z["firs_layers"].shape[1])
        lo, hi = z["window_layers"].min(), z["window_layers"].max()
        ax.axvspan(lo, hi, color=GRID, alpha=0.45, lw=0, zorder=0)
        for key, color, label, style in [
            ("firs_shuffle_layers", ORANGE, "mcq vs mcq_shuffle", {"lw": 1.6}),
            ("firs_layers", BLUE, "mcq vs oe (FIRS)", {"lw": 1.6}),
            ("firs_nota_layers", AQUA, "oe vs mcq_nota", {"lw": 1.2, "ls": (0, (3, 2))}),
        ]:
            m = z[key]
            med = np.median(m, axis=0)
            q1, q3 = np.percentile(m, [25, 75], axis=0)
            ax.fill_between(layers, q1, q3, color=color, alpha=0.15, lw=0)
            ax.plot(layers, med, color=color, label=label, **style)
        ax.set_title(title, loc="left")
        ax.set_xlabel("layer")
        ax.set_xlim(0, 25)
        ax.set_ylim(0.38, 1.02)
        despine(ax)
    axes[0].set_ylabel("cosine similarity (median, IQR)")
    axes[0].text(15.5, 0.43, "aggregation\nwindow", ha="center",
                 color=INK2, fontsize=7.2)
    # -- direct labels on the left panel; legend on the right covers both
    axes[0].annotate("same template", xy=(20, 0.955), color=ORANGE,
                     fontsize=7.5, ha="center", va="top")
    axes[0].annotate("cross template", xy=(6.2, 0.60), color=BLUE,
                     fontsize=7.5, ha="left")
    axes[1].legend(loc="lower left")
    fig.savefig(out / "fig1_layer_profile.png")
    plt.close(fig)


def fig2_paraphrase_gap(out: Path):
    scores = pd.read_csv(RESULTS / "scores_5shot.csv").set_index("question_id")
    oe = pd.read_csv(RESULTS / "oe_scores_5shot.csv").set_index("question_id")
    judge_ok = set()
    with open(RESULTS / "oe_judge_5shot.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["verdict"] == "correct":
                judge_ok.add(r["question_id"])

    firs = scores["firs"]
    match = oe["match_correct"].astype(bool)
    groups = [
        ("verbatim correct\n(exact match)", firs[match], BLUE),
        ("correct paraphrase\n(judge-recovered)", firs[~match & firs.index.isin(judge_ok)], ORANGE),
        ("incorrect\n(judge-confirmed)", firs[~match & ~firs.index.isin(judge_ok)], MUTED),
    ]

    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    rng = np.random.default_rng(42)
    for i, (label, vals, color) in enumerate(groups):
        y = i + rng.uniform(-0.16, 0.16, len(vals))
        ax.scatter(vals, y, s=6, color=color, alpha=0.45, lw=0, zorder=2)
        m = vals.mean()
        ax.plot([m, m], [i - 0.28, i + 0.28], color=color if color != MUTED else INK2,
                lw=2.2, zorder=3)
        ax.annotate(f"mean {m:.3f}  (n={len(vals)})", xy=(m, i + 0.34),
                    ha="center", color=INK, fontsize=7.8, zorder=4)
    ax.set_yticks(range(len(groups)), [g[0] for g in groups], color=INK)
    ax.set_xlabel("FIRS  (cosine, mcq vs oe, layers 12-19)")
    ax.set_ylim(-0.55, 2.75)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    despine(ax)
    fig.savefig(out / "fig2_paraphrase_gap.png")
    plt.close(fig)


def fig3_auc_forest(out: Path):
    rows = []
    for suffix, cond in [("", "0-shot"), ("_5shot", "5-shot")]:
        for scorer in ("match", "judge"):
            d = json.load(open(RESULTS / f"validation_{scorer}{suffix}.json"))
            by_cut = {r["cut"]: r for r in d["results"]}
            for cut in ("all", "answerable"):
                r = by_cut[cut]
                rows.append((cond, scorer, cut, r["auc"], *r["auc_ci95"]))

    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.axvline(0.5, color=BASELINE, lw=1.0, ls="--", zorder=1)
    ypos, ylabels, seen = [], [], set()
    y = 0
    for cond, scorer, cut, auc, lo, hi in rows:
        if cond not in seen:
            seen.add(cond)
            ax.text(0.208, y + 0.45, cond, color=INK, fontsize=8.5,
                    fontweight="bold", va="center")
        color = ORANGE if scorer == "match" else BLUE
        ax.plot([lo, hi], [y, y], color=color, lw=1.6, zorder=2)
        ax.scatter([auc], [y], s=22, color=color, zorder=3)
        ax.annotate(f"{auc:.3f}", xy=(hi + 0.012, y), va="center",
                    color=INK2, fontsize=7.5)
        ypos.append(y)
        ylabels.append(f"{scorer}, {cut}")
        y -= 1
        if cut == "answerable" and scorer == "judge":
            y -= 0.8  # -- gap between conditions
    ax.set_yticks(ypos, ylabels, color=INK)
    ax.set_xlabel("AUC of FIRS predicting open-ended correctness  (95% bootstrap CI)")
    ax.set_xlim(0.2, 0.9)
    ax.grid(axis="y", visible=False)
    despine(ax)
    handles = [plt.Line2D([], [], color=ORANGE, marker="o", lw=1.6, markersize=4,
                          label="exact string match"),
               plt.Line2D([], [], color=BLUE, marker="o", lw=1.6, markersize=4,
                          label="match + blind judge")]
    ax.legend(handles=handles, loc="center", bbox_to_anchor=(0.56, 0.485), ncols=2,
              columnspacing=1.4, handletextpad=0.6)
    fig.savefig(out / "fig3_auc_forest.png")
    plt.close(fig)


def fig4_diagnostics(out: Path):
    reports = {s: json.load(open(RESULTS / f"confound_report{'_5shot' if s else ''}.json"))
               for s in (0, 1)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6),
                                   gridspec_kw={"width_ratios": [1, 1.25]})

    # -- (a) mean cosine by comparison pair, both conditions
    pairs = [("same template\nmcq vs mcq_shuffle", "mean_firs_shuffle_mcq_vs_mcq"),
             ("cross template\nmcq vs oe", "mean_firs_mcq_vs_oe"),
             ("cross template,\ncorrect option gutted\noe vs mcq_nota", "mean_firs_nota_oe_vs_nota")]
    x = np.arange(len(pairs))
    w = 0.36
    for s, (color, label) in enumerate([(BLUE, "0-shot"), (ORANGE, "5-shot")]):
        vals = [reports[s]["option_content_sensitivity"][k] for _, k in pairs]
        bars = ax1.bar(x + (s - 0.5) * w, vals, w * 0.94, color=color, label=label)
        for b, v in zip(bars, vals):
            ax1.annotate(f"{v:.3f}", xy=(b.get_x() + b.get_width() / 2, v + 0.015),
                         ha="center", color=INK2, fontsize=7)
    ax1.set_xticks(x, [p[0] for p in pairs], fontsize=7, color=INK)
    ax1.set_ylabel("mean cosine")
    ax1.set_ylim(0, 1.12)
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper right")
    ax1.set_title("(a) template switch vs option content", loc="left", fontsize=8.5)
    despine(ax1)

    # -- (b) option fraction vs FIRS, 0-shot, replicating confounds.build_frame
    lens = {}
    with open(RESULTS / "outputs.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["format"] in ("mcq", "oe"):
                lens.setdefault(r["question_id"], {})[r["format"]] = len(r["prompt"].split())
    scores = pd.read_csv(RESULTS / "scores.csv")
    frac = scores["question_id"].map(
        lambda q: (lens[q]["mcq"] - lens[q]["oe"]) / lens[q]["mcq"])
    firs = scores["firs"]
    ax2.scatter(frac, firs, s=6, color=MUTED, alpha=0.5, lw=0)
    coef = np.polyfit(frac, firs, 1)
    xs = np.linspace(frac.min(), frac.max(), 20)
    ax2.plot(xs, np.polyval(coef, xs), color=BLUE, lw=1.8)
    r = np.corrcoef(frac, firs)[0, 1]
    ax2.annotate(f"r = {r:.3f}", xy=(0.97, 0.94), xycoords="axes fraction",
                 ha="right", color=BLUE, fontsize=8.5)
    ax2.set_xlabel("option fraction of MCQ prompt (option tokens / total)")
    ax2.set_ylabel("FIRS")
    ax2.set_title("(b) option fraction vs FIRS (0-shot)", loc="left", fontsize=8.5)
    despine(ax2)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(out / "fig4_diagnostics.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FIGURES_DIR,
                        help="directory to write the PNGs into")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for fn in (fig1_layer_profile, fig2_paraphrase_gap, fig3_auc_forest, fig4_diagnostics):
        fn(args.out)
    print("wrote", *sorted(p.name for p in args.out.glob("fig*.png")), "->", args.out)


if __name__ == "__main__":
    main()
