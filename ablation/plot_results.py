"""plot_results.py -- figure for the IDW ablation (three panels, no legends).

Dark bars = regular synthetic drilling layout, light bars = irregular layout;
the convention is stated in the LaTeX caption rather than in a legend, which
keeps the panels uncluttered.

(a) bias of the interpolator alone (no network): apparent range of a naive fit
    on the reconstructed grid, relative to the parent field;
(b) accuracy of the canonical network under the nine inference-time operators;
(c) accuracy of three networks, each run with the operator it was trained on.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OPKEY = ["NN (k=1)", "IDW k=4, p=2", "IDW k=8, p=2", "IDW k=12, p=2 (canonical)",
         "IDW k=24, p=2", "IDW k=48, p=2", "IDW k=12, p=1", "IDW k=12, p=3", "IDW k=12, p=0.5"]
TICK = ["NN", "k=4", "k=8", "k=12*", "k=24", "k=48", "p=1", "p=3", "p=0.5"]
DARK, LIGHT, HL = "#1f6fb4", "#93c4ea", "#c0392b"
MATCHED = [("IDW k=12, p=2 (canonical)", "results/canonical", "k=12\np=2"),
           ("NN (k=1)", "results/nn_model", "NN\n(k=1)"),
           ("IDW k=48, p=2", "results/smooth_model", "k=48\np=2")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures/fig_idw_ablation")
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(Path(args.results) / "canonical" / "summary.csv")
    reg = df[df.layout == "regular"].set_index("operator").loc[OPKEY]
    irr = df[df.layout == "irregular"].set_index("operator").loc[OPKEY]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.0,
                         "axes.linewidth": 0.7, "axes.labelsize": 7.4,
                         "xtick.labelsize": 6.6, "ytick.labelsize": 6.6,
                         "axes.titlesize": 7.8})
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.45), constrained_layout=True)
    x = np.arange(9)
    w = 0.4

    # (a) raw bias of the interpolator
    ax = axes[0]
    ax.bar(x - w / 2, (reg["apparent_range_ratio"].values - 1) * 100, w,
           color=DARK, edgecolor="black", linewidth=0.35)
    ax.bar(x + w / 2, (irr["apparent_range_ratio"].values - 1) * 100, w,
           color=LIGHT, edgecolor="black", linewidth=0.35)
    ax.axvline(3, color=HL, linewidth=0.7, linestyle="--", zorder=0)
    ax.set_ylabel("apparent range of a naive fit\nvs. true range (%)")
    ax.set_title("(a) bias of the interpolator", loc="left")

    # (b) network accuracy across inference operators
    ax = axes[1]
    ax.bar(x - w / 2, reg["err_major"].values * 100, w,
           color=DARK, edgecolor="black", linewidth=0.35)
    ax.bar(x + w / 2, irr["err_major"].values * 100, w,
           color=LIGHT, edgecolor="black", linewidth=0.35)
    ax.axvline(3, color=HL, linewidth=0.7, linestyle="--", zorder=0)
    ax.set_ylabel("major-axis error of the CNN (%)")
    ax.set_title("(b) one training operator", loc="left")
    ax.set_ylim(0, 34)

    # (c) matched training operator
    ax = axes[2]
    names, rv, iv = [], [], []
    for op, path, short in MATCHED:
        p = Path(path) / "summary.csv"
        if not p.exists():
            continue
        s = pd.read_csv(p)
        rv.append(s[(s.layout == "regular") & (s.operator == op)]["err_major"].values[0] * 100)
        iv.append(s[(s.layout == "irregular") & (s.operator == op)]["err_major"].values[0] * 100)
        names.append(short)
    xx = np.arange(len(names))
    ax.bar(xx - w / 2, rv, w, color=DARK, edgecolor="black", linewidth=0.35)
    ax.bar(xx + w / 2, iv, w, color=LIGHT, edgecolor="black", linewidth=0.35)
    ax.set_xticks(xx)
    ax.set_xticklabels(names)
    ax.set_ylabel("major-axis error of the CNN (%)")
    ax.set_title("(c) matched training operator", loc="left")
    ax.set_ylim(0, 34)

    for ax in axes[:2]:
        ax.set_xticks(x)
        ax.set_xticklabels(TICK, rotation=40, ha="right", rotation_mode="anchor")
    for ax in axes:
        ax.grid(axis="y", linewidth=0.3, alpha=0.45)
        ax.set_axisbelow(True)

    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=400, bbox_inches="tight")
    print(f"wrote {args.out}.png / .pdf")


if __name__ == "__main__":
    main()
