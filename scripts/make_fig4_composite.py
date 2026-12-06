#!/usr/bin/env python3
"""
Compose Figure 4 (Dark Proteome Twilight-Zone Mining & 3D Structural Discoveries)
for Nature Computational Science.

Reads real cloud data from:
  - results/cloud_bundle_v1.3/unpacked/dark_proteome_verified_alignments.tsv.gz (37,598 rows)
  - paper/figures/fig4_3d_assets/panel_{b,c,d,e}_*.png (600-dpi PyMOL ray-traces)

Outputs:
  - paper/figures/fig4_dark_proteome.pdf (vector + high-res embedded 3D renders)
  - paper/figures/fig4_dark_proteome.png (300 dpi)
"""

import csv
import gzip
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.lines import Line2D

# Nature Computational Science publication styling
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.0,
    "axes.titlesize": 7.6,
    "axes.labelsize": 7.3,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.72,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_VERM = "#D55E00"
OI_GREEN = "#009E73"
OI_GOLD = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_SKY = "#56B4E9"
OI_RED = "#CC1F1F"
OI_GREY = "#9AA5B1"
OI_DARK = "#1F2933"

ROOT = Path("/home/liujie/workspace/biobit/exp01_3di/release")
DATA_GZ = ROOT / "results/cloud_bundle_v1.3/unpacked/dark_proteome_verified_alignments.tsv.gz"
ASSETS = ROOT / "paper/figures/fig4_3d_assets"
OUT_DIR = ROOT / "paper/figures"


def load_and_trim_png(path: Path, pad_frac: float = 0.015) -> np.ndarray:
    """Load white-background PyMOL PNG and auto-trim excess white margin."""
    img = plt.imread(str(path))
    rgb = img[..., :3]
    mask = np.any(rgb < 0.985, axis=-1)
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return img
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    h, w = img.shape[:2]
    py = max(3, int((y1 - y0) * pad_frac))
    px = max(3, int((x1 - x0) * pad_frac))
    y0 = max(0, y0 - py)
    y1 = min(h, y1 + py)
    x0 = max(0, x0 - px)
    x1 = min(w, x1 + px)
    return img[y0:y1, x0:x1]


def parse_acc(raw: str) -> str:
    if raw.startswith("AF-"):
        parts = raw.split("-")
        if len(parts) >= 2:
            return parts[1]
    return raw


def load_alignments():
    fidents, alntms, qtms, ttms, q_ids, t_ids = [], [], [], [], [], []
    with gzip.open(DATA_GZ, "rt") as f:
        for row in csv.reader(f, delimiter="\t"):
            q = parse_acc(row[0])
            t = parse_acc(row[1])
            fidents.append(float(row[2]))
            alntms.append(float(row[6]))
            qtms.append(float(row[7]))
            ttms.append(float(row[8]))
            q_ids.append(q)
            t_ids.append(t)
    return (
        np.array(fidents, dtype=np.float32),
        np.array(alntms, dtype=np.float32),
        np.array(qtms, dtype=np.float32),
        np.array(ttms, dtype=np.float32),
        q_ids,
        t_ids,
    )


def draw_gene_arrow(ax, x0, x1, y_center, height, color, label, sublabel="",
                    direction=1, highlight=False, text_color="white"):
    """Draw a clean vector gene arrow for genomic synteny."""
    head = min(0.30, (x1 - x0) * 0.34)
    hh = height / 2.0
    if direction >= 0:
        pts = [
            (x0, y_center - hh),
            (x1 - head, y_center - hh),
            (x1, y_center),
            (x1 - head, y_center + hh),
            (x0, y_center + hh),
        ]
    else:
        pts = [
            (x1, y_center - hh),
            (x0 + head, y_center - hh),
            (x0, y_center),
            (x0 + head, y_center + hh),
            (x1, y_center + hh),
        ]
    ec = OI_DARK if highlight else "#64748B"
    lw = 0.90 if highlight else 0.55
    poly = Polygon(pts, closed=True, facecolor=color, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(poly)
    xm = (x0 + x1) / 2.0 - (0.05 if direction >= 0 else -0.05)
    ax.text(xm, y_center, label, ha="center", va="center",
            fontsize=5.2, fontweight="bold" if highlight else "normal",
            color=text_color, zorder=4)
    if sublabel:
        ax.text((x0 + x1) / 2.0, y_center - hh - 0.14, sublabel,
                ha="center", va="top", fontsize=4.85, linespacing=1.08,
                fontweight="bold" if highlight else "normal",
                color=OI_DARK if highlight else "#475569", zorder=4)


def draw_panel_box(ax, panel_letter, title, subtitle, img_path, metric_text,
                   stick_note="", has_synteny=False, subtitle_color="#4B5563",
                   subtitle_bold=False):
    """Draw one 3D structural panel (b, c, d, or e) with header, ray-traced PNG, and clean footer."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Subtle rounded card frame
    frame = FancyBboxPatch(
        (0.006, 0.006), 0.988, 0.988,
        boxstyle="round,pad=0.0,rounding_size=0.02",
        facecolor="white", edgecolor="#D8DEE4", linewidth=0.70, zorder=0
    )
    ax.add_patch(frame)

    # Panel letter + bold title + clean single-line subtitle
    ax.text(0.026, 0.974, panel_letter, ha="left", va="top",
            fontsize=9.8, fontweight="bold", color="black", zorder=5)
    ax.text(0.085, 0.970, title, ha="left", va="top",
            fontsize=6.9, fontweight="bold", color=OI_DARK, zorder=5)
    ax.text(0.085, 0.916, subtitle, ha="left", va="top",
            fontsize=5.55, fontweight="bold" if subtitle_bold else "normal",
            color=subtitle_color, zorder=5)

    # Embedded auto-trimmed 3D PyMOL image (tighter margins -> +20-25% larger protein display)
    img = load_and_trim_png(img_path, pad_frac=0.005)
    if has_synteny:
        img_box = [0.015, 0.305, 0.97, 0.585]
    elif stick_note:
        n_lines = stick_note.count("\n") + 1
        bottom_y = 0.190 if n_lines >= 2 else 0.150
        img_box = [0.015, bottom_y, 0.97, 0.892 - bottom_y]
    else:
        img_box = [0.015, 0.105, 0.97, 0.785]

    ia = ax.inset_axes(img_box)
    ia.imshow(img, interpolation="lanczos")
    ia.set_aspect("equal", adjustable="box")
    ia.axis("off")

    # Optional stick annotation pill (strictly inside frame width)
    if stick_note:
        n_lines = stick_note.count("\n") + 1
        y_note = 0.145 if n_lines >= 2 else 0.128
        ax.text(0.50, y_note, stick_note, ha="center", va="center",
                fontsize=5.25, linespacing=1.22, color="#334155",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC",
                          edgecolor="#E2E8F0", linewidth=0.55),
                zorder=5)

    # Optional genomic synteny bar (for Panel c)
    if has_synteny:
        ax.text(0.50, 0.278, metric_text, ha="center", va="center",
                fontsize=5.65, fontweight="bold", color=OI_DARK,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#F1F5F9",
                          edgecolor="#E2E8F0", linewidth=0.45), zorder=5)

        syn_ax = ax.inset_axes([0.025, 0.018, 0.95, 0.215])
        syn_ax.set_xlim(0, 11.4)
        syn_ax.set_ylim(-0.88, 1.02)
        syn_ax.axis("off")

        syn_ax.text(0.08, 0.86, "A. aeolicus chromosome locus (genomic synteny)",
                    ha="left", va="center", fontsize=5.35, fontweight="bold", color="#334155")

        # Chromosome backbone
        syn_ax.plot([0.12, 11.25], [0.26, 0.26], color="#64748B", lw=1.0, zorder=1)

        # Clean well-spaced gene arrows with 2-line non-overlapping sublabels
        draw_gene_arrow(syn_ax, 0.15, 2.35, 0.26, 0.48, OI_BLUE, "aq_2144",
                        "O67900\n(PilM cand.)", direction=1, highlight=True, text_color="white")
        draw_gene_arrow(syn_ax, 2.60, 4.30, 0.26, 0.44, "#CBD5E1", "aq_2145",
                        "unchar.\n(216 aa)", direction=1, highlight=False, text_color=OI_DARK)
        draw_gene_arrow(syn_ax, 4.55, 5.65, 0.26, 0.44, "#E2E8F0", "2146",
                        "trx", direction=1, highlight=False, text_color=OI_DARK)
        draw_gene_arrow(syn_ax, 5.90, 7.85, 0.26, 0.48, OI_GREEN, "aq_2147",
                        "pal\n(OM lipo.)", direction=1, highlight=True, text_color="white")
        # Clean locus breakpoint (no tiny crowded text beneath)
        syn_ax.text(8.50, 0.26, "···", ha="center", va="center", fontsize=8.5,
                    fontweight="bold", color="#64748B",
                    bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none"), zorder=2)
        draw_gene_arrow(syn_ax, 9.15, 11.25, 0.26, 0.48, OI_VERM, "aq_2151",
                        "pilU\n(T4P ATPase)", direction=1, highlight=True, text_color="white")
    else:
        ax.text(0.50, 0.052, metric_text, ha="center", va="center",
                fontsize=5.65, fontweight="bold", color=OI_DARK,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#F1F5F9",
                          edgecolor="#E2E8F0", linewidth=0.45), zorder=5)


def main():
    fidents, alntms, qtms, ttms, q_ids, t_ids = load_alignments()
    n_total = len(fidents)

    strict_mask = (fidents < 0.20) & (alntms >= 0.60) & (qtms >= 0.50) & (ttms >= 0.50)
    n_strict = int(strict_mask.sum())
    n_strict_q = len({q_ids[i] for i in np.where(strict_mask)[0]})
    print(f"Loaded {n_total} verified alignments; strict twilight global: {n_strict} pairs / {n_strict_q} unique Q")

    showcase = [
        ("O83763", "A0A1L3GJF6", "b: O83763 (LptC)", (0.25, 0.90), "left"),
        ("P29581", "Q5JGD9",     "e: P29581 (Hjc*)", (0.27, 0.82), "left"),
        ("O67900", "A0A0J1L6H8", "c: O67900 (PilM)", (0.25, 0.72), "left"),
        ("Q09245", "A0A9P1IXU7", "d: Q09245 (FkbM)", (0.27, 0.61), "left"),
    ]
    pair_coords = {}
    for i in range(n_total):
        key = (q_ids[i], t_ids[i])
        for q, t, *_ in showcase:
            if key == (q, t):
                pair_coords[key] = (float(fidents[i]), float(alntms[i]))
    assert len(pair_coords) == 4, f"Missing showcase pairs: {pair_coords}"

    # Spacious Nature double-column full-width canvas
    fig = plt.figure(figsize=(9.5, 6.55), dpi=300)
    outer = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.00, 2.22],
        wspace=0.055, left=0.052, right=0.988, top=0.962, bottom=0.040
    )

    left_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0],
        height_ratios=[3.85, 1.15], hspace=0.17
    )
    ax_a = fig.add_subplot(left_gs[0])
    ax_leg = fig.add_subplot(left_gs[1])

    right_gs = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=outer[1],
        wspace=0.048, hspace=0.055
    )
    ax_b = fig.add_subplot(right_gs[0, 0])
    ax_c = fig.add_subplot(right_gs[0, 1])
    ax_d = fig.add_subplot(right_gs[1, 0])
    ax_e = fig.add_subplot(right_gs[1, 1])

    # ------------------------------------------------------------------
    # Panel a: Twilight-zone landscape (all 37,598 verified alignments)
    # ------------------------------------------------------------------
    tz_rect = patches.Rectangle(
        (0.0, 0.60), 0.20, 0.43,
        facecolor="#E0F2FE", edgecolor=OI_BLUE, linewidth=0.8,
        linestyle="--", alpha=0.55, zorder=1
    )
    ax_a.add_patch(tz_rect)

    bg_mask = ~strict_mask
    ax_a.scatter(
        fidents[bg_mask], alntms[bg_mask],
        s=3.5, c=OI_GREY, alpha=0.22, edgecolors="none",
        rasterized=True, zorder=2
    )
    ax_a.scatter(
        fidents[strict_mask], alntms[strict_mask],
        s=7.8, c=OI_GREEN, alpha=0.55, edgecolors="none",
        rasterized=True, zorder=3
    )

    ax_a.axvline(0.20, color=OI_BLUE, ls="--", lw=0.75, alpha=0.85, zorder=4)
    ax_a.axhline(0.60, color=OI_BLUE, ls="--", lw=0.75, alpha=0.85, zorder=4)

    star_colors = [OI_VERM, OI_RED, OI_BLUE, OI_PURPLE]
    for idx, (q, t, lbl, xy_text, ha) in enumerate(showcase):
        x, y = pair_coords[(q, t)]
        ax_a.scatter(
            [x], [y], s=78, marker="*", c=star_colors[idx],
            edgecolors="white", linewidths=0.55, zorder=7
        )
        ax_a.annotate(
            lbl, xy=(x, y), xytext=xy_text,
            fontsize=5.9, fontweight="bold", color=OI_DARK,
            ha=ha, va="center",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white",
                      edgecolor=star_colors[idx], linewidth=0.78, alpha=0.96),
            arrowprops=dict(arrowstyle="-|>", color=star_colors[idx],
                            lw=0.78, shrinkA=1.5, shrinkB=3.5,
                            connectionstyle="arc3,rad=0.05"),
            zorder=8
        )

    ax_a.text(
        0.018, 0.992,
        f"Twilight zone (fident < 0.20, alnTM ≥ 0.60)\n{n_strict:,} strict global pairs ({n_strict_q} dark queries)\n97.0% overlap w/ FS AFDB50 (+5 queries)",
        ha="left", va="top", fontsize=5.20, fontweight="bold", color="#075985",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#93C5FD", linewidth=0.55, alpha=0.88),
        zorder=9
    )

    ax_a.set_xlim(0.0, 0.90)
    ax_a.set_ylim(0.04, 1.03)
    ax_a.set_xlabel("Sequence identity (fident)")
    ax_a.set_ylabel("Structural alignment TM-score (alnTM)")
    ax_a.set_title("Dark proteome mining (241.1M AFDB)", fontweight="bold", pad=6, loc="left", x=0.06)
    ax_a.text(-0.15, 1.045, "a", transform=ax_a.transAxes,
              fontsize=9.8, fontweight="bold", color="black", va="top", ha="left")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(True, linestyle=":", linewidth=0.4, color="#CBD5E1", alpha=0.7, zorder=0)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI_GREY,
               markersize=4.5, alpha=0.6, label=f"All verified ({n_total:,})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI_GREEN,
               markersize=5.0, alpha=0.85, label=f"Strict twilight ({n_strict:,})"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=OI_VERM,
               markeredgecolor="white", markersize=8.5, label="Showcased cases (b–e)"),
    ]
    ax_a.legend(handles=handles, loc="lower right", frameon=True,
                facecolor="white", edgecolor="#CBD5E1", framealpha=0.95,
                borderpad=0.42, handletextpad=0.4, labelspacing=0.32)

    # ------------------------------------------------------------------
    # Bottom-left shared 3D legend & micro-audit key (5 crisp rows)
    # ------------------------------------------------------------------
    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(0, 1)
    ax_leg.axis("off")
    leg_box = FancyBboxPatch(
        (0.0, 0.01), 1.0, 0.98,
        boxstyle="round,pad=0.0,rounding_size=0.035",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.72
    )
    ax_leg.add_patch(leg_box)
    ax_leg.text(0.045, 0.91, "3D Superposition & Micro-Audit Key (b–e)",
                fontsize=6.2, fontweight="bold", color=OI_DARK, va="top")

    swatches = [
        (0.045, 0.70, OI_BLUE,   "Query dark protein (0 Pfam/InterPro, AFDB)"),
        (0.045, 0.54, OI_VERM,   "Target known homolog (Kabsch ref, transparent)"),
        (0.045, 0.38, OI_GREEN,  "Conserved core / SAM pocket / DNA-binding"),
        (0.045, 0.22, OI_PURPLE, "FkbM C-terminal FLVNxExxECR motif (d)"),
        (0.045, 0.06, OI_RED,    "Hjc Mg²⁺ site lost: target red → query gold (e)"),
    ]
    for sx, sy, col, txt in swatches:
        if col == OI_RED:
            # Dual red/gold split swatch for target->query substitution
            ax_leg.add_patch(patches.Rectangle((sx, sy), 0.026, 0.095, facecolor=OI_RED,
                                               edgecolor=OI_DARK, linewidth=0.35))
            ax_leg.add_patch(patches.Rectangle((sx + 0.026, sy), 0.026, 0.095, facecolor=OI_GOLD,
                                               edgecolor=OI_DARK, linewidth=0.35))
        else:
            ax_leg.add_patch(patches.Rectangle((sx, sy), 0.052, 0.095, facecolor=col,
                                               edgecolor=OI_DARK, linewidth=0.35))
        ax_leg.text(sx + 0.072, sy + 0.048, txt, ha="left", va="center",
                    fontsize=5.35, color="#334155")

    # ------------------------------------------------------------------
    # Panels b, c, d, e: Ray-traced PyMOL 3D superpositions
    # ------------------------------------------------------------------
    draw_panel_box(
        ax_b, "b",
        "O83763 (TP_0784) ↔ A0A1L3GJF6 (LptC)",
        "Putative T. pallidum non-LPS LptC (10/10 vs 9/9 β-jellyroll)",
        ASSETS / "panel_b_O83763_A0A1L3GJF6.png",
        "RMSD 1.23 Å  |  alnTM 0.862  |  lDDT 0.819  |  fident 15.0%",
        stick_note="Sticks: conserved β-trough core (Q76/83/129/144–146; 0.21–0.51 Å)",
        has_synteny=False,
    )

    draw_panel_box(
        ax_c, "c",
        "O67900 (aq_2144) ↔ A0A0J1L6H8 (PilM)",
        "Candidate A. aeolicus PilM-like fold (8α/14β, elong. 1.13)",
        ASSETS / "panel_c_O67900_A0A0J1L6H8.png",
        "RMSD 2.49 Å  |  alnTM 0.747  |  fident 10.9%  |  249 aa core",
        stick_note="",
        has_synteny=True,
    )

    draw_panel_box(
        ax_d, "d",
        "Q09245 (C28H8.7) ↔ A0A9P1IXU7 (FkbM)",
        "Putative C. elegans Rossmann-fold FkbM MTase (pLDDT 83.2)",
        ASSETS / "panel_d_Q09245_A0A9P1IXU7.png",
        "RMSD 1.91 Å  |  alnTM 0.651  |  fident 17.6%  |  202 aa core",
        stick_note="Green/Gold: Rossmann SAM VT-G---D & pocket\nPurple: C-term FLVNxExxECR motif (0.30–1.01 Å)",
        has_synteny=False,
    )

    draw_panel_box(
        ax_e, "e",
        "P29581 (ORF6') ↔ Q5JGD9 (Hjc)",
        "Predicted catalytically inactive PD-(D/E)XK pseudo-nuclease",
        ASSETS / "panel_e_P29581_Q5JGD9.png",
        "RMSD 1.76 Å  |  alnTM 0.834  |  fident 18.4%  |  pLDDT 92.1",
        stick_note="Red→Gold: E10/D34/E47/K49 → I4/V28/M41/L43 (Mg²⁺ lost)\nGreen: conserved basic DNA-binding K9/K48/R69",
        has_synteny=False,
        subtitle_color="#991B1B",
        subtitle_bold=True,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = OUT_DIR / "fig4_dark_proteome.pdf"
    png_out = OUT_DIR / "fig4_dark_proteome.png"
    fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_out, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved: {pdf_out} ({pdf_out.stat().st_size/1024:.1f} KB)")
    print(f"Saved: {png_out} ({png_out.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
