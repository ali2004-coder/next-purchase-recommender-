"""Figures for the README (run after src.evaluate).

    python -m src.figures
"""

from __future__ import annotations

import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import load_data

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "axes.titleweight": "bold", "axes.titlesize": 11,
})
FIG = "results/figures"


def fig_models():
    m = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results/metrics_*.csv"))])
    m = m.drop_duplicates("model").sort_values("hit_at_5")
    prod = m["model"].str.contains("production")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(m))
    ax.barh(y, m["hit_at_5"], height=0.55, color=np.where(prod, ORANGE, BLUE))
    ax.errorbar(m["hit_at_5"], y, xerr=[m["hit_at_5"] - m["ci_low"], m["ci_high"] - m["hit_at_5"]],
                fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for yi, v, hi in zip(y, m["hit_at_5"], m["ci_high"]):
        ax.text(hi + 0.006, yi, f"{v:.3f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, m["model"], fontsize=9)
    ax.set_xlim(0, 0.36)
    ax.set_xlabel("Hit@5 on the last 14 days (5,834 clients) · bars: 95% bootstrap CI")
    ax.set_title("Each ingredient adds a little; repeat purchases do most of the work")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/01_model_comparison.png")
    plt.close(fig)


def fig_history():
    tx, *_ = load_data("data")
    n = tx.groupby("ClientID")["ProductID"].nunique()
    bins = [1, 2, 3, 4, 5, 6, 11, 21, 51, np.inf]
    labels = ["1", "2", "3", "4", "5", "6-10", "11-20", "21-50", ">50"]
    share = pd.cut(n, bins=bins, right=False, labels=labels).value_counts(normalize=True).reindex(labels)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.bar(labels, share.values, color=BLUE, width=0.6)
    for i, v in enumerate(share.values):
        ax.text(i, v + 0.008, f"{v:.0%}", ha="center", color=INK, fontsize=9)
    ax.set_xlabel("Distinct products bought per client (2023-01 to 2025-02)")
    ax.set_ylabel("Share of clients")
    ax.set_title("Most clients have bought only one product: little signal to personalize on")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/02_client_history.png")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig_models()
    fig_history()
