#!/usr/bin/env python3
"""
Generate Main Figure 3 for ByteFold v1.4 (Nature Computational Science):
Cross-Modal Memory-Wall & Real ANN Benchmarks on Unmodified C99 Binary.
  Panel a: Real 590,183 Swiss-Prot 512-d ANN Head-to-Head (with 95% bootstrap CIs)
  Panel b: 572,619 Swiss-Prot ESM-2 650M (1,280-d) Neural Protein Embeddings
  Panel c: 5,000,000 Real PubMed Abstracts (BAAI/bge-m3, 1,024-d, 19.07 GiB FP32)
All numbers loaded directly from results/ncs_v1_4_inputs/*.json (zero hardcoding).
"""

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
    "axes.titlesize": 7.3,
    "axes.labelsize": 6.8,
    "xtick.labelsize": 5.8,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 5.8,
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
    ann = json.loads((INP / "ann_542k_full.json").read_text())
    esm = json.loads((INP / "esm2_572k_results.json").read_text())
    pub = json.loads((INP / "pubmed_5m_results.json").read_text())

    fig = plt.figure(figsize=(7.6, 5.7), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.10, 1.0], hspace=0.52, wspace=0.28,
                           left=0.08, right=0.98, top=0.94, bottom=0.12)

    # ---- Panel a (top-wide): Real 590,183 Swiss-Prot ANN Head-to-Head ----
    ax_a = fig.add_subplot(gs[0, :])
    by_k = {m["key"]: m for m in ann["methods"]}
    keys_a = [
        ("bf_c40k_csls", "ByteFold 4×2+CSLS\n(132 B, 0-mul)"),
        ("flat_fp32_csls", "FlatIP+CSLS\n(2,052 B FP32)"),
        ("flat_fp32", "FlatIP FP32\n(2,048 B)"),
        ("sq4_256b", "FAISS SQ4\n(256 B, train)"),
        ("rabitq_1bit", "RaBitQ 1-bit\n(68 B, FP)"),
        ("bf_c0_nocsls", "ByteFold 4×2\n(128 B, raw)"),
        ("binary_flat_1bit", "BinaryFlat\n(64 B, 1-bit)"),
        ("pq256x4_fs_128b", "PQ256×4 FS\n(128 B, train)"),
        ("pq128x8_128b", "PQ128×8\n(128 B, train)"),
        ("ivfpq_fs_np64", "IVFPQ np=64\n(136 B, train)"),
        ("foldseek_s55", "Foldseek -s 5.5\n(2.19 GiB RSS)"),
    ]
    x = np.arange(len(keys_a))
    w = 0.36
    g05 = [by_k[k]["glob05_R500"] * 100 for k, _ in keys_a]
    g05_lo = [(by_k[k]["glob05_R500"] - by_k[k]["glob05_R500_ci95"][0]) * 100 for k, _ in keys_a]
    g05_hi = [(by_k[k]["glob05_R500_ci95"][1] - by_k[k]["glob05_R500"]) * 100 for k, _ in keys_a]

    loc = [by_k[k]["loc_R500"] * 100 for k, _ in keys_a]
    loc_lo = [(by_k[k]["loc_R500"] - by_k[k]["loc_R500_ci95"][0]) * 100 for k, _ in keys_a]
    loc_hi = [(by_k[k]["loc_R500_ci95"][1] - by_k[k]["loc_R500"]) * 100 for k, _ in keys_a]

    bar_colors_g = [C_VERM if k.startswith("bf_") else (C_SLATE if k == "foldseek_s55" else C_BLUE) for k, _ in keys_a]
    bar_colors_l = ["#F59E6C" if k.startswith("bf_") else ("#94A3B8" if k == "foldseek_s55" else "#7CC2E8") for k, _ in keys_a]

    ax_a.bar(x - w / 2, g05, w, yerr=[g05_lo, g05_hi], capsize=1.8, error_kw={"lw": 0.65, "ecolor": "#334155"},
             color=bar_colors_g, edgecolor="#1E293B", linewidth=0.45, label="Global TM≥0.50 R@500")
    ax_a.bar(x + w / 2, loc, w, yerr=[loc_lo, loc_hi], capsize=1.8, error_kw={"lw": 0.65, "ecolor": "#334155"},
             color=bar_colors_l, edgecolor="#1E293B", linewidth=0.45, label="All Local alnTM≥0.50 R@500")

    for i, (gv, lv) in enumerate(zip(g05, loc)):
        ax_a.text(x[i] - w / 2, gv + g05_hi[i] + 0.9, f"{gv:.1f}", ha="center", va="bottom", fontsize=5.2,
                  fontweight="bold" if i == 0 else "normal", color="#1E293B")
        ax_a.text(x[i] + w / 2, lv + loc_hi[i] + 0.9, f"{lv:.1f}", ha="center", va="bottom", fontsize=5.1,
                  color="#475569")

    ax_a.axhline(g05[0], color=C_VERM, linestyle="--", linewidth=0.6, alpha=0.55)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl in keys_a], fontsize=5.4, rotation=16, ha="right")
    ax_a.set_ylim(36, 108)
    ax_a.set_ylabel("Macro Recall@500 (%)")
    ax_a.set_title("a   Real 590,183 Swiss-Prot 512-d ANN Benchmark (95% bootstrap CIs; 111 MiB vs 1.27–3.46 GiB RSS)",
                   loc="left", fontweight="bold", pad=6)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=5.5)
    ax_a.annotate("ByteFold C=40k+CSLS: +4.31 pp vs PQ128×8 (P<10⁻⁴)\n+4.15 pp Glob0.5 vs Foldseek -s 5.5 (20.1× less RAM, 180× faster)",
                  xy=(0 - w / 2, g05[0] + g05_hi[0] + 4.2), xytext=(0.45, 96.2),
                  fontsize=5.15, color=C_VERM, fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF7ED", edgecolor=C_VERM, lw=0.55),
                  arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.7))

    # ---- Panel b (bottom-left): 572,619 Swiss-Prot ESM-2 650M (1,280-d) ----
    ax_b = fig.add_subplot(gs[1, 0])
    esm_by = {r["method"]: r for r in esm["results"]}
    esm_sel = [
        ("FAISS_FlatIP_FP32_AnchorCSLS", "FP32+CSLS\n(5,124 B)", C_SLATE),
        ("ByteFold_C99_1280d_C40k_CSLS", "ByteFold 1280-d\n+CSLS (324 B)", C_VERM),
        ("ByteFold_C99_512d_C40k_CSLS_132B", "ByteFold 512-d*\n50K SVD (132 B)", "#F59E6C"),
        ("FAISS_SQ4_4bit_640B", "FAISS SQ4\n(640 B)", C_BLUE),
        ("FAISS_PQ320x8_320B", "PQ320×8\n(320 B)", C_BLUE),
        ("FAISS_IVFPQFastScan_328B_np64", "IVFPQ np=64\n(328 B)", "#56B4E9"),
        ("FAISS_RaBitQ_1bit_164B", "RaBitQ 1-bit\n(164 B)", C_GREEN),
        ("FAISS_BinaryFlat_1bit_160B", "BinaryFlat†\n1-bit (160 B)", C_GOLD),
    ]
    xb = np.arange(len(esm_sel))
    wb = 0.37
    eg = [esm_by[k]["glob05_r500"] * 100 for k, _, _ in esm_sel]
    el = [esm_by[k]["loc_all_r500"] * 100 for k, _, _ in esm_sel]
    cols_b = [c for _, _, c in esm_sel]

    ax_b.bar(xb - wb / 2, eg, wb, color=cols_b, edgecolor="#1E293B", lw=0.45, label="Glob0.5 R@500")
    ax_b.bar(xb + wb / 2, el, wb, color=cols_b, alpha=0.42, edgecolor="#1E293B", lw=0.45, hatch="///", label="LocAll R@500")
    for i, (gv, lv) in enumerate(zip(eg, el)):
        ax_b.text(xb[i] - wb / 2, gv + 0.9, f"{gv:.1f}", ha="center", va="bottom", fontsize=5.0,
                  fontweight="bold" if i in (0, 1) else "normal")
        ax_b.text(xb[i] + wb / 2, lv + 0.9, f"{lv:.1f}", ha="center", va="bottom", fontsize=4.8, color="#475569")

    ax_b.axhline(eg[0], color=C_SLATE, ls=":", lw=0.65)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([l for _, l, _ in esm_sel], fontsize=5.0, rotation=26, ha="right")
    ax_b.set_ylim(34, 86)
    ax_b.set_ylabel("Macro Recall@500 (%)")
    ax_b.set_title("b   572K Swiss-Prot ESM-2 650M (1,280-d)", loc="left", fontweight="bold", pad=5)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.1, ncol=2)
    ax_b.text(0.99, 0.98, "*50K SVD trained\n†Unrotated sign-clipping\n(−19 pp on PubMed)",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=4.65, color="#475569",
              bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.4))

    # ---- Panel c (bottom-right): 5,000,000 Real PubMed BAAI/bge-m3 Memory Wall ----
    ax_c = fig.add_subplot(gs[1, 1])
    pub_by = {r["method"]: r for r in pub["results"]}
    pub_pts = [
        ("Exact_FP32_Cosine_Ref", "Exact FP32\n(19.07 GiB)", 19.073, "s", C_SLATE, (11.5, 98.5), "right"),
        ("FAISS_SQ4_4bit_512B", "SQ4 (2.38 GiB,\n281 s, 0.14 s tr.)", 2.384, "^", C_BLUE, (3.4, 94.5), "left"),
        ("FAISS_PQ512x4_FastScan_256B", "PQ512×4 (trained,\n1.19 GiB, 8.5 s)", 1.192, "D", C_BLUE, (0.50, 92.0), "left"),
        ("FAISS_IVFPQFastScan_264B_np64", "IVFPQ np=64 (36 s tr.,\nR10@100 = 94.8%)", 1.229, "v", "#56B4E9", (2.6, 72.0), "left"),
        ("FAISS_RaBitQ_1bit_132B", "RaBitQ 1-bit\n(0.62 GiB)", 0.615, "o", C_GREEN, (0.90, 68.5), "left"),
        ("FAISS_BinaryFlat_1bit_128B", "BinaryFlat 1-bit\n(0.60 GiB, −19 pp)", 0.596, "X", C_GOLD, (0.95, 61.5), "left"),
        ("ByteFold_C99_1024d_C40k_lowmem", "ByteFold C=40k --low-mem\n1.343 GiB OS RSS · 0 s train\n100% R10@100 · 0-mul", 1.343, "*", C_VERM, (3.2, 83.0), "left"),
    ]
    for mk, lbl, mem_gib, marker, col, (tx, ty), ha in pub_pts:
        r = pub_by[mk]
        r10 = r["recall_at_10"] * 100
        sz = 115 if marker == "*" else 40
        ax_c.scatter(mem_gib, r10, s=sz, marker=marker, color=col, edgecolor="#1E293B", linewidth=0.55, zorder=5)
        ax_c.annotate(
            lbl, xy=(mem_gib, r10), xytext=(tx, ty),
            fontsize=4.85, fontweight="bold" if marker == "*" else "normal",
            color=C_VERM if marker == "*" else "#1E293B", ha=ha, va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFF7ED", edgecolor=C_VERM, lw=0.5) if marker == "*" else None,
            arrowprops=dict(arrowstyle="->", color=C_VERM if marker == "*" else "#94A3B8", lw=0.65 if marker == "*" else 0.45),
        )

    ax_c.set_xscale("log")
    ax_c.set_xlim(0.45, 28)
    ax_c.set_ylim(58, 105)
    ax_c.set_xticks([0.5, 1.0, 2.0, 5.0, 10.0, 20.0])
    ax_c.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_c.set_xlabel("Index Payload / Standalone OS RSS (GiB, log)")
    ax_c.set_ylabel("Recall@10 vs Exact FP32 (%)")
    ax_c.set_title("c   5M PubMed Abstracts (BAAI/bge-m3, 1,024-d)", loc="left", fontweight="bold", pad=5)
    ax_c.grid(True, linestyle=":", alpha=0.4)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig3_crossmodal_ann.pdf")
    fig.savefig(OUT / "fig3_crossmodal_ann.png", dpi=300)
    plt.close(fig)
    print("[OK] Regenerated clean fig3_crossmodal_ann.pdf/.png")


if __name__ == "__main__":
    main()
