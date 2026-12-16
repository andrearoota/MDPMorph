"""Figures for the report: candidate funnel per model (RQ1) and held-out MDR (RQ2).

Usage (from cartpole/):  python analysis/figures.py
Writes report/figures/funnel.pdf and report/figures/mdr.pdf.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT.parent / "report" / "figures"

MODELS = ["2B", "4B", "9B"]
# Categorical slots 1-3 of the reference palette (validated all-pairs, light mode).
COLORS = {"2B": "#2a78d6", "4B": "#eb6834", "9B": "#1baf7a"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BASELINE = MUTED
# Same list as common.STAGES, repeated here so that plotting does not import the harness (torch)
STAGES = ["extracted", "executes", "deterministic", "threshold", "detects", "no_val_fp"]
STAGE_LABELS = ["Ex-\ntracted", "Exe-\ncutes", "Deter-\nministic", "Thres-\nhold", "Detects", "No val.\nFP"]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def funnel():
    df = pd.read_csv(DATA / "funnel.csv")
    df = df[df["duplicate_of"].isna()]  # identical code counted once per configuration
    counts = {m: [int(df.loc[df.model == m, s].sum()) for s in STAGES] for m in MODELS}
    totals = {m: int((df.model == m).sum()) for m in MODELS}

    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    x = np.arange(len(STAGES))
    w = 0.27
    for i, m in enumerate(MODELS):
        bars = ax.bar(x + (i - 1) * w, counts[m], w - 0.03, color=COLORS[m],
                      label=f"{m} (n = {totals[m]})", zorder=3)
        # Label only the last stage (the valid MRs).
        last = bars[-1]
        ax.text(last.get_x() + last.get_width() / 2, last.get_height() + 2,
                str(counts[m][-1]), ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x, STAGE_LABELS)
    ax.set_ylabel("Unique candidates passing")
    ax.set_ylim(0, 160)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.legend(frameon=False, fontsize=7, loc="upper right", ncol=3,
              bbox_to_anchor=(1.0, 1.12), handlelength=1, columnspacing=1)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "funnel.pdf")
    fig.savefig(OUT / "funnel.png", dpi=200)
    plt.close(fig)
    return counts


def mdr():
    df = pd.read_csv(DATA / "rq2" / "per_mr.csv")
    base = df[df.kind == "baseline"].sort_values("mdr_mean", ascending=False)
    llm = df[df.kind != "baseline"]
    with open(DATA / "rq2" / "negative_rule.json", encoding="utf-8") as f:  # as used in condition (1)
        rule = json.load(f)
    median, margin = rule["median_baseline_mdr"], rule["margin"]

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    rng = np.random.default_rng(0)
    for i, m in enumerate(MODELS):
        y = llm.loc[llm.model == m, "mdr_mean"].to_numpy()
        xs = i + rng.uniform(-0.22, 0.22, len(y))
        ax.scatter(xs, y, s=12, color=COLORS[m], edgecolor="white", linewidth=0.4, zorder=3)
    # Baselines: one column, labelled.
    bx = 3.3
    for _, r in base.iterrows():
        fp = r.fp_rate > 0
        ax.scatter([bx], [r.mdr_mean], s=14, marker="D", zorder=3,
                   facecolor="white" if fp else BASELINE, edgecolor=BASELINE, linewidth=0.8)
    # Labels, spread symmetrically around their points so the dense low range does not overlap:
    # adjacent labels closer than GAP push each other apart by the same amount, until none overlap.
    gap = 0.052
    ys = base.mdr_mean.to_numpy()
    label_y = ys.copy()
    for _ in range(500):
        moved = False
        for k in range(1, len(label_y)):
            short = gap - (label_y[k - 1] - label_y[k])
            if short > 1e-9:
                label_y[k - 1] += short / 2
                label_y[k] -= short / 2
                moved = True
        if not moved:
            break
    for (_, r), ly in zip(base.iterrows(), label_y):
        ax.annotate(r.mr, (bx, r.mdr_mean), xytext=(bx + 0.32, ly), fontsize=6, color=MUTED, va="center",
                    bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none"),
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.4, shrinkA=0, shrinkB=3))
    ax.axhline(median, color=MUTED, lw=0.8, ls="--", zorder=2)
    ax.text(2.3, median + 0.012, f"median {median:.4f}", fontsize=6, color=MUTED)
    ax.axhline(median - margin, color=MUTED, lw=0.6, ls=":", zorder=2)
    ax.text(2.3, median - margin + 0.012, f"median $-$ {margin:g}", fontsize=6, color=MUTED)
    ax.set_xticks([0, 1, 2, bx],
                  [f"{m}\n(n = {(llm.model == m).sum()})" for m in MODELS] + [f"Baselines\n(n = {len(base)})"])
    ax.set_xlim(-0.5, 4.2)
    ax.set_ylim(-0.02, 0.92)
    ax.set_ylabel("Held-out MDR (mean over 10 suites)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "mdr.pdf")
    fig.savefig(OUT / "mdr.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    c = funnel()
    print("funnel counts:", c)
    mdr()
    print("wrote", OUT / "funnel.pdf", OUT / "mdr.pdf")
