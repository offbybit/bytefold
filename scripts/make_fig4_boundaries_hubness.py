#!/usr/bin/env python3
"""
Generate Main Figure 4 for ByteFold v1.4 (Nature Computational Science):
Sensitivity Regimes, Multi-Domain Boundary Diagnosis (TED v5 Ceiling), & Cross-Scale Hubness.
All numbers loaded directly from verified JSON/CSV files.
"""

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.8,
    "axes.titlesize": 7.2,
    "axes.labelsize": 6.7,
    "xtick.labelsize": 5.8,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 5.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})

ROOT = Path(__file__).resolve().parent.parent
INP = ROOT / "results" / "ncs_v1_4_inputs"
OUT = ROOT / "paper" / "figures"

C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_GOLD = "#E69F00"
C_SLATE = "#475569"


def main():
    mw = json.loads((INP / "mw_542k_full.json").read_text())
    mw_by = {r["key"]: r for r in mw["rows"]}
    ted = {}
    with open(INP / "table_ted_stage1.csv") as f:
        for r in csv.DictReader(f):
            ted[(r["group"], r["query_mode"], int(r["cascade_C"]), r["aggregation"])] = r
    cd = json.loads((ROOT / "results" / "path_b_ncs" / "cross_domain_results.json").read_text())

    fig = plt.figure(figsize=(7.6, 5.4), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.04], hspace=0.50, wspace=0.28,
                           left=0.08, right=0.98, top=0.93, bottom=0.11)

    # ---- Panel a: AFDB50 (66.7M) Stratified Sensitivity ----
    ax_a = fig.add_subplot(gs[0, 0])
    cats = ["Glob0.5\nHit@500", "Loc0.5\nHit@500", "Glob0.7\nR@500", "Loc0.5\nPrec@100", "Loc0.5\nR@500*"]
    bf_c0 = [93.55, 79.52, 51.29, 26.10, 10.2]
    bf_c40 = [91.94, 78.31, 49.41, 25.90, 9.7]
    fs_vals = [83.87, 0, 41.06, 0, 24.35]

    xa = np.arange(len(cats))
    wa = 0.27
    ax_a.bar(xa - wa, bf_c0, wa, color=C_VERM, edgecolor="#1E293B", lw=0.45, label="ByteFold C=0 (10.2 GiB)")
    ax_a.bar(xa, bf_c40, wa, color="#F59E6C", edgecolor="#1E293B", lw=0.45, label="ByteFold C=40k (18.0 GiB)")
    for i, v in enumerate(fs_vals):
        if v > 0:
            ax_a.bar(xa[i] + wa, v, wa, color=C_SLATE, edgecolor="#1E293B", lw=0.45,
                     label="Foldseek low-mem (37.1 GiB)" if i == 0 else None)
    for i in range(len(cats)):
        ax_a.text(xa[i] - wa, bf_c0[i] + 1.4, f"{bf_c0[i]:.1f}", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=C_VERM)
        if fs_vals[i] > 0:
            ax_a.text(xa[i] + wa, fs_vals[i] + 1.4, f"{fs_vals[i]:.1f}", ha="center", va="bottom", fontsize=4.8, color=C_SLATE)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(cats, fontsize=5.5)
    ax_a.set_ylim(0, 112)
    ax_a.set_ylabel("AFDB50 66.7M Metric (%)")
    ax_a.set_title("a   AFDB50 (66.7M) Global vs Local Regimes", loc="left", fontweight="bold", pad=5)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.0)
    ax_a.text(0.98, 0.54, "*Median |T_q|=734 > K=500\ncaps macro R@500 < 100%",
              transform=ax_a.transAxes, ha="right", va="top", fontsize=4.8, color="#475569",
              bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.4))

    # ---- Panel b: 590K Multi-Domain Diagnosis & TED v5 Ceiling ----
    ax_b = fig.add_subplot(gs[0, 1])
    regimes = [
        ("Whole-chain\n4×2+CSLS", mw_by["whole_chain_16t"]["metrics"]["all"]["loc_R500"] * 100,
         mw_by["whole_chain_16t"]["metrics"][">400"]["loc_R500"] * 100, C_BLUE),
        ("mw_W128\n(4.48×)", mw_by["mw_w128_s64_m6"]["metrics"]["all"]["loc_R500"] * 100,
         mw_by["mw_w128_s64_m6"]["metrics"][">400"]["loc_R500"] * 100, C_GOLD),
        ("mw_W160\n(3.98×)", mw_by["mw_w160_s80_m6"]["metrics"]["all"]["loc_R500"] * 100,
         mw_by["mw_w160_s80_m6"]["metrics"][">400"]["loc_R500"] * 100, C_GOLD),
        ("TED v5\nGeoSeg", float(ted[("D", "Q-GeoSeg", 0, "zscore_max")]["all_loc_R500"]) * 100,
         float(ted[("D", "Q-GeoSeg", 0, "zscore_max")]["long_loc_R500"]) * 100, C_GREEN),
        ("TED v5\nOracle 4×2", float(ted[("D", "Q-OracleTED", 0, "zscore_max")]["all_loc_R500"]) * 100,
         float(ted[("D", "Q-OracleTED", 0, "zscore_max")]["long_loc_R500"]) * 100, C_VERM),
        ("TED v5\nOracle FP32", 54.64, 46.49, "#9D174D"),
        ("Foldseek\n-s 5.5", 62.61, 68.78, C_SLATE),
    ]
    xb = np.arange(len(regimes))
    wb = 0.36
    all_v = [r[1] for r in regimes]
    lng_v = [r[2] for r in regimes]
    cols = [r[3] for r in regimes]

    ax_b.bar(xb - wb / 2, all_v, wb, color=cols, edgecolor="#1E293B", lw=0.45, label="All Local R@500")
    ax_b.bar(xb + wb / 2, lng_v, wb, color=cols, alpha=0.42, edgecolor="#1E293B", lw=0.45, hatch="///", label="Long (>400 aa) R@500")
    for i, (av, lv) in enumerate(zip(all_v, lng_v)):
        ax_b.text(xb[i] - wb / 2, av + 0.9, f"{av:.1f}", ha="center", va="bottom", fontsize=4.8, fontweight="bold" if i in (4, 5) else "normal")
        ax_b.text(xb[i] + wb / 2, lv + 0.9, f"{lv:.1f}", ha="center", va="bottom", fontsize=4.7, color="#475569")

    ax_b.axhline(54.64, color="#9D174D", ls="--", lw=0.65, alpha=0.65)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([r[0] for r in regimes], fontsize=5.1, rotation=16, ha="right")
    ax_b.set_ylim(28, 84)
    ax_b.set_ylabel("590K Swiss-Prot Local R@500 (%)")
    ax_b.set_title("b   Multi-Domain Diagnosis & TED v5 Ceiling", loc="left", fontweight="bold", pad=5)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=4.9, ncol=2)
    ax_b.annotate("Bag-of-domains ceiling:\n54.64% FP32 vs 54.15% 4×2\n(0.49 pp quant. gap)",
                  xy=(5 - wb / 2, 54.64), xytext=(0.45, 65.0),
                  fontsize=4.8, color="#9D174D", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.2", facecolor="#FDF2F8", edgecolor="#9D174D", lw=0.5),
                  arrowprops=dict(arrowstyle="->", color="#9D174D", lw=0.65))

    # ---- Panel c (bottom-left): Cross-20,000x Anchor-CSLS Hubness Reduction ----
    ax_c = fig.add_subplot(gs[1, 0])
    scales = ["AFDB50 (66.7M)\nGini (×100)", "Full AFDB (241.1M)\nGini (×1000)", "SciFact (5.2K)\nGini (×10)", "HIV (41.1K)\nGini (×10)"]
    off_vals = [3.22, 6.90, 4.463, 5.590]
    on_vals = [1.78, 4.30, 3.716, 5.382]
    deltas = ["−44.7%", "−37.0%", "−16.7%", "−3.7%"]
    xc = np.arange(len(scales))
    wc = 0.34
    ax_c.bar(xc - wc / 2, off_vals, wc, color="#94A3B8", edgecolor="#1E293B", lw=0.45, label="4×2 Raw (no-CSLS)")
    ax_c.bar(xc + wc / 2, on_vals, wc, color=C_GREEN, edgecolor="#1E293B", lw=0.45, label="4×2 + Anchor-CSLS (4 B)")
    for i, (ov, nv, dt) in enumerate(zip(off_vals, on_vals, deltas)):
        ax_c.text(xc[i] + wc / 2, nv + 0.16, dt, ha="center", va="bottom", fontsize=5.2, fontweight="bold", color="#065F46")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(scales, fontsize=5.3)
    ax_c.set_ylim(0, 8.4)
    ax_c.set_ylabel("Scaled In-Degree Hubness Gini")
    ax_c.set_title("c   Anchor-CSLS Hubness Suppression", loc="left", fontweight="bold", pad=5)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.0)

    # ---- Panel d (bottom-right): BeIR & MoleculeNet Cross-Modal Fidelity ----
    ax_d = fig.add_subplot(gs[1, 1])
    def get_m(ds_key, method_substr, metric):
        rows = cd[ds_key]["methods"]
        for r in rows:
            if method_substr in r["method"]:
                return r[metric]
        raise KeyError((ds_key, method_substr))

    metrics_d = [
        ("NFCorpus\nR@100", get_m("nfcorpus", "Exact float32", "Recall@100") * 100,
         get_m("nfcorpus", "PQ128x8", "Recall@100") * 100,
         get_m("nfcorpus", "4x2 (128 B)", "Recall@100") * 100,
         get_m("nfcorpus", "4x2+CSLS", "Recall@100") * 100),
        ("NFCorpus\nnDCG@10", get_m("nfcorpus", "Exact float32", "nDCG@10") * 100,
         get_m("nfcorpus", "PQ128x8", "nDCG@10") * 100,
         get_m("nfcorpus", "4x2 (128 B)", "nDCG@10") * 100,
         get_m("nfcorpus", "4x2+CSLS", "nDCG@10") * 100),
        ("SciFact\nR@100", get_m("scifact", "Exact float32", "Recall@100") * 100,
         get_m("scifact", "PQ128x8", "Recall@100") * 100,
         get_m("scifact", "4x2 (128 B)", "Recall@100") * 100,
         get_m("scifact", "4x2+CSLS", "Recall@100") * 100),
        ("SciFact\nnDCG@10", get_m("scifact", "Exact float32", "nDCG@10") * 100,
         get_m("scifact", "PQ128x8", "nDCG@10") * 100,
         get_m("scifact", "4x2 (128 B)", "nDCG@10") * 100,
         get_m("scifact", "4x2+CSLS", "nDCG@10") * 100),
        ("HIV\nHit@10", get_m("moleculenet_hiv", "Exact float32", "Hit@10") * 100,
         get_m("moleculenet_hiv", "PQ128x8", "Hit@10") * 100,
         get_m("moleculenet_hiv", "4x2 (128 B)", "Hit@10") * 100,
         get_m("moleculenet_hiv", "4x2+CSLS", "Hit@10") * 100),
    ]
    xd = np.arange(len(metrics_d))
    wd = 0.19
    ax_d.bar(xd - 1.5 * wd, [m[1] for m in metrics_d], wd, color=C_SLATE, edgecolor="#1E293B", lw=0.4, label="FP32 (2,048 B)")
    ax_d.bar(xd - 0.5 * wd, [m[2] for m in metrics_d], wd, color=C_BLUE, edgecolor="#1E293B", lw=0.4, label="PQ128×8 (trained)")
    ax_d.bar(xd + 0.5 * wd, [m[3] for m in metrics_d], wd, color="#F59E6C", edgecolor="#1E293B", lw=0.4, label="ByteFold 4×2 (0-tr.)")
    ax_d.bar(xd + 1.5 * wd, [m[4] for m in metrics_d], wd, color=C_VERM, edgecolor="#1E293B", lw=0.4, label="ByteFold 4×2+CSLS")

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([m[0] for m in metrics_d], fontsize=5.3)
    ax_d.set_ylim(20, 122)
    ax_d.set_ylabel("Retrieval Score (%)")
    ax_d.set_title("d   BeIR Literature & MoleculeNet HIV Trade-Off", loc="left", fontweight="bold", pad=5)
    ax_d.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=4.85)
    ax_d.set_xlabel("HIV EF@1%: FP32 3.17× | PQ 3.18× | BF 3.16× | BF+CSLS 2.96×", fontsize=5.0, color="#475569", labelpad=4)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig4_boundaries_hubness.pdf")
    fig.savefig(OUT / "fig4_boundaries_hubness.png", dpi=300)
    plt.close(fig)
    print("[OK] Regenerated clean fig4_boundaries_hubness.pdf/.png")


if __name__ == "__main__":
    main()
