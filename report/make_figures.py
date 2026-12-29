"""Membuat gambar laporan (fig_topn.pdf dan fig_sens.pdf) dari hasil di folder outputs/.

Warna mengikuti grafik di notebook 04_Hybrid:
abu-abu untuk pembanding, oranye untuk algoritma tunggal, biru untuk hybrid.
Jalankan dari root repo: python report/make_figures.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from recsys_utils import evaluate_topn, load_splits, popularity_scorer  # noqa: E402

OUT = os.path.join(ROOT, "outputs")
REPORT = os.path.join(ROOT, "report")

GRAY, ORANGE, BLUE = "#9e9e9e", "#dd8452", "#4c72b0"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "pdf.fonttype": 42,
})


def group_color(name):
    if name in ("Baseline bias", "Popularity"):
        return GRAY
    if name.startswith("Hybrid"):
        return BLUE
    return ORANGE


def fig_topn():
    res = pd.read_csv(os.path.join(OUT, "final_results.csv"), index_col=0)
    order = ["Baseline bias", "CBF", "NMF", "Item-based CF", "Hybrid H1",
             "Hybrid H2", "Popularity", "Hybrid H3", "Hybrid H4"]
    ndcg = res.loc[order, "NDCG@10"].to_numpy()
    recall = res.loc[order, "Recall@10"].to_numpy()
    colors = [group_color(n) for n in order]

    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    h = 0.38
    y = range(len(order))
    ax.barh([i - h / 2 for i in y], ndcg, height=h, color=colors, edgecolor="none")
    ax.barh([i + h / 2 for i in y], recall, height=h, color=colors, alpha=0.45,
            hatch="////", edgecolor="white", linewidth=0)
    for i, (g, r) in enumerate(zip(ndcg, recall)):
        ax.text(g + 0.003, i - h / 2, f"{g:.3f}", va="center", fontsize=6)
        ax.text(r + 0.003, i + h / 2, f"{r:.3f}", va="center", fontsize=6)
    ax.set_yticks(list(y))
    ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.34)
    ax.set_xlabel("Nilai metrik pada data uji")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    handles = [
        Patch(color=GRAY, label="Pembanding"),
        Patch(facecolor="#555555", label="NDCG@10"),
        Patch(color=ORANGE, label="Algoritma tunggal"),
        Patch(facecolor="#555555", alpha=0.45, hatch="////", edgecolor="white", label="Recall@10"),
        Patch(color=BLUE, label="Hybrid"),
    ]
    ax.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.4, 1.0),
              frameon=False, handlelength=1.2, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT, "fig_topn.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_sens():
    tuning = pd.read_csv(os.path.join(OUT, "hybrid_tuning_rank.csv"))
    sens = tuning[tuning.variant == "H3"].groupby("w_prior")["NDCG@10"].max()

    train, val, _, _ = load_splits(os.path.join(ROOT, "data"))
    pop_val = evaluate_topn({"pop": popularity_scorer(train)}, train, val, verbose=False).loc["pop", "NDCG@10"]
    icf_val = pd.read_csv(os.path.join(OUT, "itemcf_tuning.csv"))["NDCG@10"].max()

    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    ax.plot(sens.index, sens.values, marker="o", markersize=3.5, color="C0",
            label=r"Hybrid H3 (terbaik per $w_{pop}$)")
    ax.axhline(pop_val, ls="--", color="gray", lw=1, label="Popularity")
    ax.axhline(icf_val, ls=":", color="black", lw=1, label="Item-based CF")
    ax.set_xlabel(r"bobot prior popularitas $w_{pop}$")
    ax.set_ylabel("NDCG@10 validasi")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT, "fig_sens.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Popularity val NDCG@10 = {pop_val:.4f}, Item-CF val NDCG@10 = {icf_val:.4f}")


if __name__ == "__main__":
    fig_topn()
    fig_sens()
    print("Selesai: report/fig_topn.pdf dan report/fig_sens.pdf")
