#!/usr/bin/env python3
"""
Generate Figure 1 (ByteFold Architecture, Exact .cbin v2 Memory Layout,
Zero-Multiply C99 Search Pipeline, and Cross-20,000x Anchor-CSLS Hubness Suppression)
for Nature Computational Science.

All quantitative values verified from cloud_bundle_v1.3 & source code:
  - .cbin v2: 128 B header + 164.0 B/item (32 B ID + 4 B bias + 64 B MSB + 64 B LSB)
  - DB sizes: 66.7M (10.19 GiB) & 241.1M (36.82 GiB), 0% skip
  - Zero-multiply audit: 9/9 symbols, 0 MUL/FMUL/FMA instructions, 81 POPCNT/VPOPCNT
  - --low-mem cgroup hard cap: 7.94 GiB peak RSS on 241.1M (MemoryMax=8G, 0-OOM, SHA-256 exact)
  - Speed: 21.72 ms/q (66.7M, 3.07 G-prot/s) & 79.02 ms/q (241.1M, 3.05 G-prot/s), 60.3x E2E vs Foldseek -s 9.5
  - Anchor-CSLS: 1,024 frozen SCOPe40 anchors (20,000x transfer, zero retraining),
    Top-500 Gini -44.7% (66.7M) / -37.0% (241.1M), Recall +0.40 to +1.19 pp.

Outputs:
  - paper/figures/fig1_architecture.pdf (pure vector)
  - paper/figures/fig1_architecture.png (300 dpi)
"""

from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Okabe-Ito colorblind-safe palette + crisp neutral tones
OI_BLUE = "#0072B2"
OI_BLUE_LT = "#E6F2FA"
OI_SKY = "#56B4E9"
OI_VERM = "#D55E00"
OI_VERM_LT = "#FDF0E6"
OI_GREEN = "#009E73"
OI_GREEN_LT = "#E6F7F2"
OI_GOLD = "#E69F00"
OI_GOLD_LT = "#FEF6E4"
OI_PURPLE = "#CC79A7"
OI_PURPLE_LT = "#FAF0F5"
OI_DARK = "#1E293B"
OI_SLATE = "#475569"
OI_MUTED = "#94A3B8"
OI_BG = "#F8FAFC"
OI_BORDER = "#CBD5E1"

OUT_DIR = Path(__file__).resolve().parent.parent / "paper" / "figures"


def add_box(ax, x, y, w, h, fc, ec, lw=0.9, rad=0.018, ls="-", zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(patch)
    return patch


def add_arrow(ax, x0, y0, x1, y1, color=OI_DARK, lw=1.15, rad=0.0, style="-|>",
              ms=8.5, ls="-", zorder=4):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=style,
        mutation_scale=ms,
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder
    )
    ax.add_patch(arr)
    return arr


def draw_panel_a(ax):
    """Panel a: Bimodal AA+3Di Encoding & Exact 164.0 B/item .cbin v2 Memory Layout."""
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 3.15)
    ax.axis("off")

    # Outer module card
    add_box(ax, 0.02, 0.04, 9.96, 3.06, "white", "#D8DEE4", lw=0.75, rad=0.08, zorder=0)
    ax.text(0.16, 2.94, "a", fontsize=10.0, fontweight="bold", color="black", va="top")
    ax.text(0.42, 2.92, "Modality-Agnostic S^(D-1) Encoding & Exact 164.0 B/item .cbin v2 Planar Layout",
            fontsize=7.75, fontweight="bold", color=OI_DARK, va="top")

    # --- Block 1: Modality-Agnostic Scientific Vectors ---
    add_box(ax, 0.22, 0.55, 1.85, 1.98, OI_BG, OI_BLUE, lw=0.95, rad=0.07)
    ax.text(1.145, 2.34, "Unit-Sphere Vectors", ha="center", va="top",
            fontsize=6.6, fontweight="bold", color=OI_BLUE)

    # AA+3Di strip
    add_box(ax, 0.34, 1.66, 1.61, 0.44, OI_BLUE_LT, OI_BLUE, lw=0.65, rad=0.05)
    ax.text(1.145, 1.96, "Proteins (3Di+AA / ESM-2)", ha="center", va="center",
            fontsize=5.55, fontweight="bold", color=OI_DARK)
    ax.text(1.145, 1.77, "512-d / 1,280-d on S^(D-1)", ha="center", va="center",
            fontsize=5.2, family="monospace", color=OI_BLUE)

    # Text + Mol strip
    add_box(ax, 0.34, 1.08, 1.61, 0.44, OI_VERM_LT, OI_VERM, lw=0.65, rad=0.05)
    ax.text(1.145, 1.38, "Literature & Molecules", ha="center", va="center",
            fontsize=5.55, fontweight="bold", color=OI_DARK)
    ax.text(1.145, 1.19, "BGE-M3 1024-d · SMILES", ha="center", va="center",
            fontsize=5.2, family="monospace", color=OI_VERM)

    ax.text(1.145, 0.80, "Haar orthogonal rotation Q\nGaussianizes coords (Prop. 1)",
            ha="center", va="center", fontsize=5.3, color=OI_SLATE, linespacing=1.2)

    add_arrow(ax, 2.09, 1.54, 2.48, 1.54, color=OI_DARK, lw=1.25)

    # --- Block 2: Frozen Bit-Plane Encoder ---
    add_box(ax, 2.50, 0.55, 2.15, 1.98, OI_GREEN_LT, OI_GREEN, lw=0.95, rad=0.07)
    ax.text(3.575, 2.34, "Frozen Binary Encoder", ha="center", va="top",
            fontsize=6.7, fontweight="bold", color="#065F46")
    ax.text(3.575, 2.04, "bytefold_d512.benc", ha="center", va="center",
            fontsize=5.8, family="monospace", fontweight="bold", color=OI_DARK,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=OI_GREEN, lw=0.55))
    ax.text(3.575, 1.53,
            "• 4×2 split-plane (Prop. 1 RMSE 0.0171)\n"
            "• Zero target training (0.00 s train)\n"
            "• Frozen 1,024-anchor CSLS (Prop. 2)\n"
            "• Streaming pwrite() (0% skip)",
            ha="center", va="center", fontsize=5.35, color=OI_DARK, linespacing=1.35)

    # Bottom pill inside Block 2
    add_box(ax, 2.66, 0.67, 1.83, 0.30, "white", OI_GREEN, lw=0.6, rad=0.05)
    ax.text(3.575, 0.82, "20,000× zero-retrain transfer", ha="center", va="center",
            fontsize=5.5, fontweight="bold", color=OI_GREEN)

    add_arrow(ax, 4.67, 1.54, 5.06, 1.54, color=OI_DARK, lw=1.25)

    # --- Block 3: Exact .cbin v2 Planar Byte Layout (164.0 B/item) ---
    add_box(ax, 5.08, 0.22, 4.72, 2.48, OI_BG, OI_DARK, lw=0.95, rad=0.07)
    ax.text(5.24, 2.55, ".cbin v2 Exact Planar Layout (64-bit LE, 64 B aligned)",
            ha="left", va="top", fontsize=6.6, fontweight="bold", color=OI_DARK)
    ax.text(9.66, 2.55, "164.0 B / protein", ha="right", va="top",
            fontsize=6.4, fontweight="bold", color=OI_VERM,
            bbox=dict(boxstyle="round,pad=0.16", facecolor=OI_VERM_LT, edgecolor=OI_VERM, lw=0.55))

    # Proportional memory strip inside Block 3: [Hdr] | [32 B ID] | [4 B Bias] | [64 B MSB] | [64 B LSB]
    bx0, by0, bh = 5.22, 1.38, 0.78
    segs = [
        (0.42, "#E2E8F0", OI_SLATE, "Hdr\n128 B", "v2\nonce"),
        (0.80, "#E0E7FF", "#4338CA", "ID slot\n32 B", "19.5%"),
        (0.52, OI_GOLD_LT, "#B45309", "CSLS\n4 B", "2.4%"),
        (1.24, OI_BLUE_LT, OI_BLUE, "MSB Bit-Plane\n64 B (8×u64)", "39.0%"),
        (1.24, OI_PURPLE_LT, "#9D174D", "LSB Bit-Plane\n64 B (8×u64)", "39.0%"),
    ]
    cx = bx0
    msb_x0, msb_x1 = 0.0, 0.0
    lsb_x1 = 0.0
    for idx, (sw, fc, ec, lbl, pct) in enumerate(segs):
        add_box(ax, cx, by0, sw, bh, fc, ec, lw=0.85, rad=0.04, zorder=3)
        ax.text(cx + sw / 2.0, by0 + bh * 0.56, lbl, ha="center", va="center",
                fontsize=5.35 if idx >= 3 else 4.95, fontweight="bold", color=OI_DARK, linespacing=1.18, zorder=4)
        ax.text(cx + sw / 2.0, by0 + bh * 0.14, pct, ha="center", va="center",
                fontsize=4.85, color=ec, fontweight="bold", zorder=4)
        if idx == 3:
            msb_x0, msb_x1 = cx, cx + sw
        if idx == 4:
            lsb_x1 = cx + sw
        cx += sw + 0.042

    # Bracket under MSB + LSB = 128 B hot bit-planes
    y_br = 1.24
    ax.plot([msb_x0, msb_x0, lsb_x1, lsb_x1], [y_br + 0.07, y_br, y_br, y_br + 0.07],
            color=OI_BLUE, lw=0.85, zorder=3)
    ax.text((msb_x0 + lsb_x1) / 2.0, y_br - 0.05,
            "128 B bit-plane core (Stage-1a scans 64 B MSB only)",
            ha="center", va="top", fontsize=5.1, fontweight="bold", color=OI_BLUE)

    # Bottom empirical footprint bar inside Block 3
    add_box(ax, 5.22, 0.34, 4.44, 0.58, "white", OI_BORDER, lw=0.65, rad=0.05)
    ax.text(7.44, 0.74, "Verified Cloud Index Footprints (Oct 2025 AlphaFold DB)",
            ha="center", va="center", fontsize=5.6, fontweight="bold", color=OI_DARK)
    ax.text(7.44, 0.49,
            "AFDB50 (66.7M): 10.19 GiB (build 24.4 min)   |   Full AFDB (241.1M): 36.82 GiB (build 110.2 min)",
            ha="center", va="center", fontsize=5.25, color=OI_SLATE)


def draw_panel_b(ax):
    """Panel b: Pure C99 Zero-Multiply Cascaded Search & Bounded-RAM Pipeline."""
    ax.set_xlim(0, 6.2)
    ax.set_ylim(0, 4.45)
    ax.axis("off")

    add_box(ax, 0.02, 0.04, 6.16, 4.38, "white", "#D8DEE4", lw=0.75, rad=0.08, zorder=0)
    ax.text(0.16, 4.26, "b", fontsize=10.0, fontweight="bold", color="black", va="top")
    ax.text(0.42, 4.23, "Pure C99 Zero-Multiply Search Pipeline",
            fontsize=7.6, fontweight="bold", color=OI_DARK, va="top")

    # Zero-multiply audit badge (top-right of Panel b, zero overlap with title)
    add_box(ax, 3.68, 3.84, 2.34, 0.44, OI_GREEN_LT, OI_GREEN, lw=0.90, rad=0.06, zorder=3)
    ax.text(4.85, 4.13, "Zero-Multiply Online Scoring", ha="center", va="center",
            fontsize=5.65, fontweight="bold", color="#065F46", zorder=4)
    ax.text(4.85, 3.95, "9/9 syms · MUL=0, FP=0, DIV=0 · 81 AVX-512 / 27 AVX2", ha="center", va="center",
            fontsize=4.55, color=OI_DARK, zorder=4)

    # Vertical 4-stage flow with clean side badges
    # Stage 0: Zero-copy mmap
    add_box(ax, 0.22, 3.16, 3.25, 0.62, OI_BG, OI_SLATE, lw=0.85, rad=0.06)
    ax.text(0.35, 3.64, "1. Zero-Copy mmap Chunked Stream", ha="left", va="top",
            fontsize=6.25, fontweight="bold", color=OI_DARK)
    ax.text(0.35, 3.39, "Read-only mmap (.cbin v2 + .idmap) · OpenMP query-parallel",
            ha="left", va="top", fontsize=5.35, color=OI_SLATE)

    # Right metric pill for Stage 0
    add_box(ax, 3.68, 3.16, 2.34, 0.60, "white", OI_BORDER, lw=0.65, rad=0.06)
    ax.text(4.85, 3.55, "11.6× strong scaling (32C/64T)", ha="center", va="center",
            fontsize=5.45, fontweight="bold", color=OI_BLUE)
    ax.text(4.85, 3.33, "3.05 G-prot/s (q=1,000 warm · 99.3% ret.)", ha="center", va="center",
            fontsize=4.90, color=OI_SLATE)

    add_arrow(ax, 1.84, 3.15, 1.84, 2.86, color=OI_DARK, lw=1.15)

    # Stage 1a: Hardware XOR + VPOPCNT + --low-mem 2-pass
    add_box(ax, 0.22, 1.88, 3.25, 0.96, OI_BLUE_LT, OI_BLUE, lw=1.0, rad=0.06)
    ax.text(0.35, 2.71, "2. Stage-1a: MSB Bit-Serial Scan (64 B/item)", ha="left", va="top",
            fontsize=6.25, fontweight="bold", color=OI_BLUE)
    ax.text(0.35, 2.46,
            "• Hardware XOR + VPOPCNT/POPCNT Hamming (no float/mul)\n"
            "• 513-bin histogram → threshold τ (≥ C survivors, <0.5% mean)\n"
            "• --low-mem: 2-pass MSB scan (4 KB/thread scratch, 0 hd_buf)",
            ha="left", va="top", fontsize=5.15, color=OI_DARK, linespacing=1.30)

    # Right highlight box for --low-mem Memory Wall proof
    add_box(ax, 3.68, 1.88, 2.34, 0.96, OI_VERM_LT, OI_VERM, lw=0.95, rad=0.06)
    ax.text(4.85, 2.71, "True E2E 8 GiB Breakthrough", ha="center", va="top",
            fontsize=5.85, fontweight="bold", color=OI_VERM)
    ax.text(4.85, 2.45,
            "7.94 GiB peak RSS on 241.1M\n"
            "(S1 + createsubdb + S2 align,\n"
            "cgroup 8G, Swap=0 → rc=0)\n"
            "1,000q Stage-1 SHA-256 exact",
            ha="center", va="top", fontsize=5.05, color=OI_DARK, linespacing=1.26)
    add_arrow(ax, 3.48, 2.36, 3.66, 2.36, color=OI_VERM, lw=0.95, style="-|>", ms=7.0)

    add_arrow(ax, 1.84, 1.87, 1.84, 1.58, color=OI_DARK, lw=1.15)

    # Stage 1b: Split-Plane Rerank + Anchor-CSLS
    add_box(ax, 0.22, 0.92, 3.25, 0.64, OI_PURPLE_LT, "#9D174D", lw=0.90, rad=0.06)
    ax.text(0.35, 1.44, "3. Stage-1b: MSB + LSB Cascade Rerank", ha="left", va="top",
            fontsize=6.25, fontweight="bold", color="#831843")
    ax.text(0.35, 1.20,
            "Reads 64 B LSB only on ≥ C (~0.017% DB) + 4 B Anchor-CSLS\n"
            "16 B shift-indexed binary min-heap (zero imul) → Top-K = 500",
            ha="left", va="top", fontsize=5.15, color=OI_DARK, linespacing=1.25)

    add_box(ax, 3.68, 0.92, 2.34, 0.64, "white", OI_BORDER, lw=0.65, rad=0.06)
    ax.text(4.85, 1.38, "21.7 ms/q (66.7M) · 79.0 ms/q (241.1M)", ha="center", va="center",
            fontsize=5.30, fontweight="bold", color=OI_DARK)
    ax.text(4.85, 1.11, "15.4×–58.3× warm S1+S2 vs Foldseek", ha="center", va="center",
            fontsize=5.05, color=OI_GREEN, fontweight="bold")

    add_arrow(ax, 1.84, 0.91, 1.84, 0.66, color=OI_DARK, lw=1.15)

    # Stage 2: Foldseek Exact Refinement
    add_box(ax, 0.22, 0.16, 5.80, 0.48, OI_GOLD_LT, "#B45309", lw=0.90, rad=0.06)
    ax.text(0.36, 0.52, "4. Stage-2: Foldseek Local & TM-Score Verification (Top-K Shortlist Only)",
            ha="left", va="top", fontsize=6.15, fontweight="bold", color="#92400E")
    ax.text(0.36, 0.30,
            "58.3× warm S1+S2 (18.0 vs 1,051 s) · 12.9× less Stage-1 RAM (18.0 vs 231.5 GiB) · 91.9% Hit@500 (C=40k; 93.5% C=0)",
            ha="left", va="top", fontsize=4.95, color=OI_DARK)


def draw_panel_c(ax):
    """Panel c: Cross-20,000x Anchor-CSLS Hubness Suppression Schematic."""
    ax.set_xlim(0, 3.8)
    ax.set_ylim(0, 4.45)
    ax.axis("off")

    add_box(ax, 0.02, 0.04, 3.76, 4.38, "white", "#D8DEE4", lw=0.75, rad=0.08, zorder=0)
    ax.text(0.15, 4.26, "c", fontsize=10.0, fontweight="bold", color="black", va="top")
    ax.text(0.40, 4.24, "Cross-20,000× Anchor-CSLS Hubness Suppression",
            fontsize=7.4, fontweight="bold", color=OI_DARK, va="top")

    # Top mini-box: Raw Hamming (Hubness problem)
    add_box(ax, 0.18, 2.48, 3.44, 1.48, "#FFF8F6", "#F5B79E", lw=0.80, rad=0.06)
    ax.text(0.30, 3.85, "Raw Hamming (Without Anchor-CSLS)", ha="left", va="top",
            fontsize=6.0, fontweight="bold", color=OI_VERM)
    ax.text(3.50, 3.85, "High hub Gini", ha="right", va="top",
            fontsize=5.3, fontweight="bold", color=OI_VERM,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=OI_VERM, lw=0.5))

    # Draw hub circle in center-right of top box
    hx, hy = 1.98, 3.16
    ax.add_patch(Circle((hx, hy), 0.28, facecolor="#FEE2E2", edgecolor=OI_VERM,
                        lw=0.75, ls="--", alpha=0.85, zorder=2))
    ax.scatter([hx], [hy], s=72, c=OI_VERM, edgecolors=OI_DARK, linewidths=0.7, zorder=5)
    ax.text(hx, hy - 0.34, "False Hub", ha="center", va="top",
            fontsize=5.15, fontweight="bold", color=OI_VERM, zorder=6)

    # Queries converging onto the hub (false positives)
    q_pts = [(0.62, 3.45), (0.56, 3.06), (0.78, 2.74), (3.16, 3.44)]
    for idx, (qx, qy) in enumerate(q_pts):
        ax.scatter([qx], [qy], s=32, marker="^", c=OI_BLUE, edgecolors="white", linewidths=0.4, zorder=5)
        add_arrow(ax, qx + (0.09 if qx < hx else -0.09), qy,
                  hx - (0.14 if qx < hx else -0.14), hy + (qy - hy) * 0.25,
                  color=OI_VERM, lw=0.85, ms=6.0, ls="-", zorder=4)
    ax.text(0.62, 3.57, "Queries (q)", ha="center", va="bottom", fontsize=5.0, color=OI_BLUE, fontweight="bold")

    # Missed true homolog (cleanly inside orange box)
    tx, ty = 3.18, 2.94
    ax.scatter([tx], [ty], s=48, marker="*", c=OI_GREEN, edgecolors=OI_DARK, linewidths=0.45, zorder=5)
    ax.text(tx, ty - 0.13, "True homolog\n(ranked out)", ha="center", va="top",
            fontsize=4.75, color=OI_SLATE, linespacing=1.08)

    # Downward transition arrow with concise label
    add_arrow(ax, 1.90, 2.46, 1.90, 2.22, color=OI_GREEN, lw=1.25, ms=8.0)
    ax.text(2.02, 2.34, "Subtract offline 4 B bias b(x)\n(= round(r₁₀₂₄(x)/2), 1,024 anchors)",
            ha="left", va="center", fontsize=4.85, fontweight="bold", color="#065F46", linespacing=1.15)

    # Bottom mini-box: With Anchor-CSLS
    add_box(ax, 0.18, 0.72, 3.44, 1.48, "#F2FBF7", "#86EFAC", lw=0.85, rad=0.06)
    ax.text(0.30, 2.09, "+ Anchor-CSLS (Zero Retraining)", ha="left", va="top",
            fontsize=6.0, fontweight="bold", color="#065F46")
    ax.text(3.50, 2.09, "Hubs suppressed", ha="right", va="top",
            fontsize=5.3, fontweight="bold", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=OI_GREEN, lw=0.5))

    # Anchors around perimeter (gold diamonds, clear of headers and arrows)
    anchors = [(1.22, 1.76), (1.88, 1.80), (2.54, 1.74),
               (1.18, 1.04), (1.88, 0.98), (2.58, 1.04)]
    ax.scatter([p[0] for p in anchors], [p[1] for p in anchors],
               s=20, marker="D", c=OI_GOLD, edgecolors=OI_DARK, linewidths=0.4, zorder=4)
    ax.text(1.90, 0.78, "◆ 1,024 frozen SCOPe40 anchors (precompute b(x) offline)",
            ha="center", va="bottom", fontsize=4.75, color="#92400E", fontweight="bold")

    # Penalized hub in middle (faded)
    hx2, hy2 = 1.88, 1.44
    ax.scatter([hx2], [hy2], s=55, c="#FCA5A5", edgecolors=OI_VERM, linewidths=0.7, zorder=5)
    ax.text(hx2, hy2 - 0.15, "Hub penalized\n(high b(x))", ha="center", va="top",
            fontsize=4.7, color=OI_VERM, linespacing=1.05)

    # Query cleanly reaches true homolog!
    q2x, q2y = 0.60, 1.44
    t2x, t2y = 3.16, 1.44
    ax.scatter([q2x], [q2y], s=42, marker="^", c=OI_BLUE, edgecolors="white", linewidths=0.4, zorder=5)
    ax.text(q2x, q2y - 0.15, "Query q", ha="center", va="top", fontsize=5.0, color=OI_BLUE, fontweight="bold")
    ax.scatter([t2x], [t2y], s=68, marker="*", c=OI_GREEN, edgecolors=OI_DARK, linewidths=0.5, zorder=5)
    ax.text(t2x, t2y - 0.15, "True homolog\n(Top-K win)", ha="center", va="top",
            fontsize=4.8, fontweight="bold", color="#065F46", linespacing=1.05)
    # Curved green arrow bypassing the penalized hub
    add_arrow(ax, q2x + 0.10, q2y + 0.06, t2x - 0.12, t2y + 0.06,
              color=OI_GREEN, lw=1.25, rad=-0.24, ms=7.5, zorder=6)

    # Formula & verified impact footer box
    add_box(ax, 0.18, 0.16, 3.44, 0.48, OI_BG, OI_BORDER, lw=0.70, rad=0.05)
    ax.text(1.90, 0.50, r"$s_{\mathrm{CSLS}}(q, x) = s(q, x) - b(x)$  ($b(x)=\mathrm{round}(r_{1024}(x)/2)$)",
            ha="center", va="center", fontsize=5.15, fontweight="bold", color=OI_DARK)
    ax.text(1.90, 0.27, "Cond. Gini: −44.7% (66.7M) / −37.0% (241.1M) · 1M AFDB +3.6 pp vs FP32",
            ha="center", va="center", fontsize=4.85, color="#065F46", fontweight="bold")


def main():
    fig = plt.figure(figsize=(9.5, 6.2), dpi=300)
    outer = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.00, 1.44],
        hspace=0.045, left=0.015, right=0.985, top=0.982, bottom=0.018
    )

    ax_a = fig.add_subplot(outer[0])
    bot_gs = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[1],
        width_ratios=[6.2, 3.8], wspace=0.025
    )
    ax_b = fig.add_subplot(bot_gs[0])
    ax_c = fig.add_subplot(bot_gs[1])

    draw_panel_a(ax_a)
    draw_panel_b(ax_b)
    draw_panel_c(ax_c)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = OUT_DIR / "fig1_architecture.pdf"
    png_out = OUT_DIR / "fig1_architecture.png"
    fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_out, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved: {pdf_out} ({pdf_out.stat().st_size/1024:.1f} KB)")
    print(f"Saved: {png_out} ({png_out.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
