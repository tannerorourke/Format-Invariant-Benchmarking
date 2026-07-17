"""Layer-wise FIRS profile figure: sanity check for the aggregation window.

Consumes the per-layer score matrices saved by metrics/firs.py and plots, for each
of the three metrics, the across-question mean with an interquartile band at every
layer. The shaded region marks the depth window used for the per-question scalars —
the plot exists to justify (or revise) that window.

Run from the repo root ('--tag' reads/writes the suffixed artifacts):

    uv run python -m analysis.layer_profile
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO = Path(__file__).resolve().parent.parent
FIGURES_DIR = _REPO / "analysis" / "figures"

SERIES = (
    ("firs_layers", "FIRS  cos(mcq, oe)", "tab:blue"),
    ("firs_shuffle_layers", "FIRS-shuffle  cos(mcq, mcq_shuffle)", "tab:orange"),
    ("firs_nota_layers", "FIRS-nota  cos(oe, mcq_nota)", "tab:green"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="",
                        help="artifact name suffix, e.g. '5shot'")
    args = parser.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""

    data = np.load(_REPO / "results" / f"firs_layers{suffix}.npz", allow_pickle=False)
    window = data["window_layers"]
    lo_frac, hi_frac = data["window_fractions"]
    n_layers = data[SERIES[0][0]].shape[1]
    layers = np.arange(n_layers)

    fig, ax = plt.subplots(figsize=(8, 5))
    for key, label, color in SERIES:
        mat = data[key]
        ax.plot(layers, mat.mean(axis=0), color=color, label=label)
        ax.fill_between(layers, np.quantile(mat, 0.25, axis=0),
                        np.quantile(mat, 0.75, axis=0), color=color, alpha=0.18)

    ax.axvspan(window[0], window[-1], color="grey", alpha=0.15,
               label=f"aggregation window ({lo_frac:.0%}-{hi_frac:.0%} depth)")
    ax.set_xlabel("layer (resid_post)")
    ax.set_ylabel("cosine similarity")
    ax.set_title("Layer-wise format-similarity profile (mean, IQR band; "
                 f"n={data[SERIES[0][0]].shape[0]} questions)")
    ax.set_xlim(0, n_layers - 1)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3)

    FIGURES_DIR.mkdir(exist_ok=True)
    out = FIGURES_DIR / f"layer_profile{suffix}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
