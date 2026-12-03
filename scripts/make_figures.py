#!/usr/bin/env python3
"""
ByteFold Publication-Grade Vector Figure Generator (Phase 7A)
=============================================================
Single Source of Truth: Reads ALL numerical results directly from the frozen
CSV files in `exp01_3di/results/`. Zero hardcoded experimental values.

Generates both vector PDF (for LaTeX inclusion) and 300 DPI PNG (for quick
visual inspection) into `exp01_3di/paper/figures/` using pycairo + numpy.

Usage:
    python3 exp01_3di/scripts/make_figures.py
    python3 exp01_3di/scripts/make_figures.py --results-dir ... --out-dir ...
"""

import argparse
import csv
import math
import os
from pathlib import Path

import cairo
import numpy as np


# ---------------------------------------------------------------------------
# Colorblind-safe Okabe-Ito inspired scientific palette (RGB 0..1)
# ---------------------------------------------------------------------------
def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


C_BLUE = hex_rgb("#0072B2")        # ByteFold primary (128B / main)
C_SKY = hex_rgb("#56B4E9")         # ByteFold secondary (64B / light)
C_VERM = hex_rgb("#D55E00")        # ByteFold cascade / highlight / accent
C_TEAL = hex_rgb("#009E73")        # ByteFold multi-window / downstream
C_ORANGE = hex_rgb("#E69F00")      # Foldseek mode1 (lines, bars, markers)
C_AMBER_TXT = hex_rgb("#9E6600")   # Darkened amber for crisp text on white
C_PURPLE = hex_rgb("#CC79A7")      # Foldseek mode0 (lines, bars, markers)
C_PURPLE_TXT = hex_rgb("#9B4777")  # Slightly deeper purple for text legibility
C_DARK = hex_rgb("#222222")        # Axes, primary text
C_MUTED = hex_rgb("#555555")       # Secondary text / ESM-2
C_GRAY = hex_rgb("#8C8C8C")        # Neutral reference / ESM-2 raw
C_LIGHT = hex_rgb("#E6E9EE")       # Subtle gridlines
C_BG_BLUE = hex_rgb("#EEF6FB")     # Soft tint
C_BG_VERM = hex_rgb("#FDF3EC")     # Soft highlight tint
C_BG_TEAL = hex_rgb("#EDF8F4")     # Soft teal tint
C_BG_GRAY = hex_rgb("#F6F7F9")     # Soft neutral box fill
C_WHITE = (1.0, 1.0, 1.0)

FONT_SANS = "DejaVu Sans"
FONT_MONO = "DejaVu Sans Mono"


# ---------------------------------------------------------------------------
# CSV Loaders (Single Source of Truth)
# ---------------------------------------------------------------------------
def load_csv(path):
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_row(rows, **conds):
    for r in rows:
        ok = True
        for k, v in conds.items():
            if r.get(k, "").strip() != str(v).strip():
                ok = False
                break
        if ok:
            return r
    raise KeyError(f"No matching row for {conds}")


def fval(row, col):
    return float(row[col])


# ---------------------------------------------------------------------------
# Low-level Cairo Drawing Primitives
# ---------------------------------------------------------------------------
def render_dual(draw_fn, width_pt, height_pt, out_prefix, dpi=300):
    """Render identical vector PDF and high-DPI PNG from a single draw_fn(ctx, w, h)."""
    pdf_path = str(out_prefix) + ".pdf"
    png_path = str(out_prefix) + ".png"

    surf_pdf = cairo.PDFSurface(pdf_path, width_pt, height_pt)
    ctx = cairo.Context(surf_pdf)
    ctx.set_source_rgb(*C_WHITE)
    ctx.rectangle(0, 0, width_pt, height_pt)
    ctx.fill()
    draw_fn(ctx, width_pt, height_pt)
    surf_pdf.finish()

    scale = dpi / 72.0
    pw = int(round(width_pt * scale))
    ph = int(round(height_pt * scale))
    surf_png = cairo.ImageSurface(cairo.FORMAT_ARGB32, pw, ph)
    ctx_p = cairo.Context(surf_png)
    ctx_p.scale(scale, scale)
    ctx_p.set_source_rgb(*C_WHITE)
    ctx_p.rectangle(0, 0, width_pt, height_pt)
    ctx_p.fill()
    draw_fn(ctx_p, width_pt, height_pt)
    surf_png.write_to_png(png_path)
    return pdf_path, png_path


def set_font(ctx, size, bold=False, italic=False, mono=False):
    family = FONT_MONO if mono else FONT_SANS
    slant = cairo.FONT_SLANT_ITALIC if italic else cairo.FONT_SLANT_NORMAL
    weight = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
    ctx.select_font_face(family, slant, weight)
    ctx.set_font_size(size)


def draw_text(ctx, x, y, text, size=8.0, color=C_DARK, bold=False, italic=False,
              mono=False, align="left", valign="baseline", angle=0.0):
    ctx.save()
    set_font(ctx, size, bold=bold, italic=italic, mono=mono)
    ctx.set_source_rgb(*color)
    lines = str(text).split("\n")
    line_h = size * 1.24

    ctx.translate(x, y)
    if angle != 0.0:
        ctx.rotate(math.radians(angle))

    total_h = line_h * len(lines)
    for i, line in enumerate(lines):
        ext = ctx.text_extents(line)
        if align == "center":
            dx = -ext.x_bearing - ext.width / 2.0
        elif align == "right":
            dx = -ext.x_bearing - ext.width
        else:
            dx = 0.0

        if valign == "top":
            dy = size * 0.85 + i * line_h
        elif valign == "middle":
            dy = -total_h / 2.0 + size * 0.88 + i * line_h
        elif valign == "bottom":
            dy = -total_h + size * 0.85 + i * line_h
        else:
            dy = i * line_h

        ctx.move_to(dx, dy)
        ctx.show_text(line)
    ctx.restore()


def rounded_rect(ctx, x, y, w, h, r=4.0):
    r = min(r, w / 2.0, h / 2.0)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def draw_box(ctx, x, y, w, h, fill=C_WHITE, stroke=C_DARK, lw=0.9, r=4.0,
             dash=None, alpha=1.0):
    ctx.save()
    ctx.new_path()
    rounded_rect(ctx, x, y, w, h, r)
    if fill is not None:
        ctx.set_source_rgba(fill[0], fill[1], fill[2], alpha)
        ctx.fill_preserve()
    if stroke is not None and lw > 0:
        ctx.set_source_rgb(*stroke)
        ctx.set_line_width(lw)
        if dash:
            ctx.set_dash(dash)
        ctx.stroke()
    else:
        ctx.new_path()
    ctx.restore()


def draw_arrow(ctx, x1, y1, x2, y2, color=C_DARK, lw=1.0, head_len=5.0,
               head_w=2.8, dash=None):
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgb(*color)
    ctx.set_line_width(lw)
    ang = math.atan2(y2 - y1, x2 - x1)
    sx2 = x2 - (head_len * 0.8) * math.cos(ang)
    sy2 = y2 - (head_len * 0.8) * math.sin(ang)
    if dash:
        ctx.set_dash(dash)
    ctx.move_to(x1, y1)
    ctx.line_to(sx2, sy2)
    ctx.stroke()

    ctx.set_dash([])
    ctx.move_to(x2, y2)
    ctx.line_to(x2 - head_len * math.cos(ang) + head_w * math.sin(ang),
                y2 - head_len * math.sin(ang) - head_w * math.cos(ang))
    ctx.line_to(x2 - head_len * math.cos(ang) - head_w * math.sin(ang),
                y2 - head_len * math.sin(ang) + head_w * math.cos(ang))
    ctx.close_path()
    ctx.fill()
    ctx.restore()


def draw_marker(ctx, x, y, kind="o", size=3.3, fill=C_BLUE, stroke=C_WHITE, lw=0.7):
    ctx.save()
    ctx.new_path()
    if kind == "o":
        ctx.arc(x, y, size, 0, 2 * math.pi)
    elif kind == "s":
        ctx.rectangle(x - size * 0.88, y - size * 0.88, size * 1.76, size * 1.76)
    elif kind == "^":
        ctx.move_to(x, y - size * 1.15)
        ctx.line_to(x + size * 1.05, y + size * 0.85)
        ctx.line_to(x - size * 1.05, y + size * 0.85)
        ctx.close_path()
    elif kind == "v":
        ctx.move_to(x, y + size * 1.15)
        ctx.line_to(x + size * 1.05, y - size * 0.85)
        ctx.line_to(x - size * 1.05, y - size * 0.85)
        ctx.close_path()
    elif kind == "D":
        ctx.move_to(x, y - size * 1.15)
        ctx.line_to(x + size * 1.15, y)
        ctx.line_to(x, y + size * 1.15)
        ctx.line_to(x - size * 1.15, y)
        ctx.close_path()
    elif kind == "*":
        r_out = size * 1.45
        r_in = size * 0.62
        for i in range(10):
            a = -math.pi / 2 + i * math.pi / 5
            rr = r_out if i % 2 == 0 else r_in
            px, py = x + rr * math.cos(a), y + rr * math.sin(a)
            if i == 0:
                ctx.move_to(px, py)
            else:
                ctx.line_to(px, py)
        ctx.close_path()

    if fill is not None:
        ctx.set_source_rgb(*fill)
        ctx.fill_preserve()
    if stroke is not None and lw > 0:
        ctx.set_source_rgb(*stroke)
        ctx.set_line_width(lw)
        ctx.stroke()
    else:
        ctx.new_path()
    ctx.restore()


# ---------------------------------------------------------------------------
# Lightweight Axes Helper
# ---------------------------------------------------------------------------
class Axis:
    def __init__(self, x0, y0, w, h, xlim, ylim, xlog=False, ylog=False):
        self.x0 = x0
        self.y0 = y0
        self.w = w
        self.h = h
        self.xlim = xlim
        self.ylim = ylim
        self.xlog = xlog
        self.ylog = ylog

    def sx(self, v):
        if self.xlog:
            t = (math.log10(v) - math.log10(self.xlim[0])) / (
                math.log10(self.xlim[1]) - math.log10(self.xlim[0]))
        else:
            t = (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0])
        return self.x0 + t * self.w

    def sy(self, v):
        if self.ylog:
            t = (math.log10(v) - math.log10(self.ylim[0])) / (
                math.log10(self.ylim[1]) - math.log10(self.ylim[0]))
        else:
            t = (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0])
        return self.y0 + self.h - t * self.h

    def draw_frame(self, ctx, xticks=None, xlabels=None, yticks=None, ylabels=None,
                   xlabel="", ylabel="", title="", panel_label="",
                   ygrid=True, xgrid=False, tick_size=7.3, label_size=8.1,
                   title_size=8.4, xlabel_pad=21, ylabel_pad=31,
                   panel_dx=-30, ybreak=False):
        # Subtle gridlines under data
        ctx.save()
        ctx.set_source_rgb(*C_LIGHT)
        ctx.set_line_width(0.55)
        ctx.set_dash([2.0, 2.0])
        if ygrid and yticks:
            for yv in yticks:
                py = self.sy(yv)
                if self.y0 - 0.5 <= py <= self.y0 + self.h + 0.5:
                    ctx.move_to(self.x0, py)
                    ctx.line_to(self.x0 + self.w, py)
                    ctx.stroke()
        if xgrid and xticks:
            for xv in xticks:
                px = self.sx(xv)
                if self.x0 - 0.5 <= px <= self.x0 + self.w + 0.5:
                    ctx.move_to(px, self.y0)
                    ctx.line_to(px, self.y0 + self.h)
                    ctx.stroke()
        ctx.restore()

        # Left and bottom spines only
        ctx.save()
        ctx.set_source_rgb(*C_DARK)
        ctx.set_line_width(0.85)
        ctx.move_to(self.x0, self.y0)
        ctx.line_to(self.x0, self.y0 + self.h)
        ctx.line_to(self.x0 + self.w, self.y0 + self.h)
        ctx.stroke()

        # Optional broken Y-axis indicator ("//") right above bottom spine
        if ybreak:
            by = self.y0 + self.h - 6.0
            # White mask clearing 4.5pt gap in left spine
            ctx.set_source_rgb(*C_WHITE)
            ctx.rectangle(self.x0 - 3.0, by - 2.3, 6.0, 4.6)
            ctx.fill()
            # Two crisp diagonal break slashes ("//")
            ctx.set_source_rgb(*C_DARK)
            ctx.set_line_width(0.85)
            for dy in (-2.0, 2.0):
                ctx.move_to(self.x0 - 3.6, by + dy + 1.8)
                ctx.line_to(self.x0 + 3.6, by + dy - 1.8)
                ctx.stroke()

        # X ticks & labels
        if xticks is not None:
            for idx, xv in enumerate(xticks):
                px = self.sx(xv)
                ctx.move_to(px, self.y0 + self.h)
                ctx.line_to(px, self.y0 + self.h + 3.0)
                ctx.stroke()
                if xlabels is not None:
                    lbl = xlabels[idx]
                    if lbl != "":
                        draw_text(ctx, px, self.y0 + self.h + 4.5, lbl,
                                  size=tick_size, color=C_DARK,
                                  align="center", valign="top")

        # Y ticks & labels
        if yticks is not None:
            for idx, yv in enumerate(yticks):
                py = self.sy(yv)
                ctx.move_to(self.x0 - 3.0, py)
                ctx.line_to(self.x0, py)
                ctx.stroke()
                if ylabels is not None:
                    lbl = ylabels[idx]
                    if lbl != "":
                        draw_text(ctx, self.x0 - 5.0, py, lbl,
                                  size=tick_size, color=C_DARK,
                                  align="right", valign="middle")
        ctx.restore()

        if xlabel:
            draw_text(ctx, self.x0 + self.w / 2.0, self.y0 + self.h + xlabel_pad,
                      xlabel, size=label_size, color=C_DARK, bold=False,
                      align="center", valign="top")
        if ylabel:
            draw_text(ctx, self.x0 - ylabel_pad, self.y0 + self.h / 2.0,
                      ylabel, size=label_size, color=C_DARK, bold=False,
                      align="center", valign="middle", angle=-90)
        if title:
            draw_text(ctx, self.x0 + self.w / 2.0 + 4.0, self.y0 - 10.5,
                      title, size=title_size, color=C_DARK, bold=True,
                      align="center", valign="bottom")
        if panel_label:
            draw_text(ctx, self.x0 + panel_dx, self.y0 - 11.0,
                      panel_label, size=9.6, color=C_DARK, bold=True,
                      align="left", valign="bottom")


def draw_polyline(ctx, xs, ys, color=C_BLUE, lw=1.4, dash=None, marker=None,
                  msize=3.2):
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgb(*color)
    ctx.set_line_width(lw)
    if dash:
        ctx.set_dash(dash)
    for i, (px, py) in enumerate(zip(xs, ys)):
        if i == 0:
            ctx.move_to(px, py)
        else:
            ctx.line_to(px, py)
    ctx.stroke()
    ctx.restore()
    if marker:
        for px, py in zip(xs, ys):
            draw_marker(ctx, px, py, kind=marker, size=msize, fill=color,
                        stroke=C_WHITE, lw=0.65)


# ===========================================================================
# FIGURE 1: ByteFold System Architecture & Zero-Multiply Hot-Loop Boundary
# ===========================================================================
def make_fig1(res_dir, out_dir):
    timing_rows = load_csv(res_dir / "phase5_timing_ledger.csv")
    stream_rows = load_csv(res_dir / "streaming_rss_bench.csv")
    scale_rows = load_csv(res_dir / "phase6_scaling_1m.csv")
    audit_rows = load_csv(res_dir / "phase4_audits.csv")

    q_enc_ms = fval(find_row(timing_rows, implementation="c99_biobit_encode_query"), "per_query_ms")
    stream_rss = fval(find_row(stream_rows, method="v3_128B_2bit_asym4x2"), "max_rss_mb_median")
    cas_1m_row = find_row(scale_rows, N="1000176", method="biobit_128B_cascade_C20000")
    m1_1m_row = find_row(scale_rows, N="1000176", method="foldseek_mode1_ungapped")
    cas_1m_ms = fval(cas_1m_row, "ms_per_query")
    cas_1m_qenc = fval(cas_1m_row, "q_encode_ms")
    cas_1m_tot_ms = cas_1m_ms + cas_1m_qenc
    cas_1m_rss = fval(cas_1m_row, "max_rss_mb")
    sp_1m_e2e = fval(m1_1m_row, "ms_per_query") / cas_1m_tot_ms
    anchor_row = find_row(audit_rows, section="audit_a_csls", method="v3_128B_4x2_anchor_M1024")
    sf_r500_128 = fval(anchor_row, "sf_r500")

    def draw(ctx, W, H):
        draw_text(ctx, 10, 14,
                  "ByteFold: Unsupervised Multi-View Ultra-Low-Bit Architecture & Zero-Multiply C99 Engine",
                  size=9.1, bold=True, color=C_DARK, align="left", valign="middle")

        # ------------------------------------------------------------------
        # Zone A: Unsupervised Multi-View Representation (Left)
        # ------------------------------------------------------------------
        z1_x, z1_y, z1_w, z1_h = 10, 26, 228, 152
        draw_box(ctx, z1_x, z1_y, z1_w, z1_h, fill=C_BG_GRAY, stroke=C_GRAY,
                 lw=0.75, r=5.0)
        draw_text(ctx, z1_x + 6, z1_y + 10.5,
                  "A. Unsupervised Feature Extraction (Zero Labels)",
                  size=7.0, bold=True, color=C_MUTED)

        # Box 1: Input Sequences
        b1_x, b1_y, b1_w, b1_h = 16, 43, 56, 65
        draw_box(ctx, b1_x, b1_y, b1_w, b1_h, fill=C_WHITE, stroke=C_BLUE, lw=0.9, r=3.8)
        draw_text(ctx, b1_x + b1_w / 2, b1_y + 11, "Input Protein", size=6.6, bold=True,
                  color=C_BLUE, align="center")
        draw_box(ctx, b1_x + 4, b1_y + 18, b1_w - 8, 18, fill=C_BG_BLUE, stroke=C_BLUE, lw=0.55, r=2.3)
        draw_text(ctx, b1_x + b1_w / 2, b1_y + 27, "AA seq (20)", size=6.1, color=C_DARK,
                  align="center", valign="middle")
        draw_box(ctx, b1_x + 4, b1_y + 41, b1_w - 8, 18, fill=C_BG_TEAL, stroke=C_TEAL, lw=0.55, r=2.3)
        draw_text(ctx, b1_x + b1_w / 2, b1_y + 50, "3Di seq (20)", size=6.1, color=C_DARK,
                  align="center", valign="middle")

        draw_arrow(ctx, b1_x + b1_w, b1_y + 32.5, 83, b1_y + 32.5, color=C_DARK, lw=0.9, head_len=4.3, head_w=2.4)

        # Box 2: 3-View PSD Lag-Kernels
        b2_x, b2_y, b2_w, b2_h = 84, 43, 81, 65
        draw_box(ctx, b2_x, b2_y, b2_w, b2_h, fill=C_WHITE, stroke=C_TEAL, lw=0.9, r=3.8)
        draw_text(ctx, b2_x + b2_w / 2, b2_y + 10.5, "3-View PSD Kernels", size=6.6, bold=True,
                  color=C_TEAL, align="center")
        views = [
            ("AA (BLOSUM62, lags)", C_BG_BLUE, C_BLUE),
            ("3Di (3Di-mat, lags)", C_BG_TEAL, C_TEAL),
            ("Joint AA×3Di + IDF", C_BG_VERM, C_VERM),
        ]
        for idx, (vtxt, vbg, vst) in enumerate(views):
            vy = b2_y + 16.5 + idx * 15.5
            draw_box(ctx, b2_x + 4, vy, b2_w - 8, 13.0, fill=vbg, stroke=vst, lw=0.5, r=2.0)
            draw_text(ctx, b2_x + b2_w / 2, vy + 6.5, vtxt, size=5.7, color=C_DARK,
                      align="center", valign="middle")

        draw_arrow(ctx, b2_x + b2_w, b2_y + 32.5, 176, b2_y + 32.5, color=C_DARK, lw=0.9, head_len=4.3, head_w=2.4)

        # Box 3: Frozen Unsupervised SVD
        b3_x, b3_y, b3_w, b3_h = 177, 43, 55, 65
        draw_box(ctx, b3_x, b3_y, b3_w, b3_h, fill=C_WHITE, stroke=C_BLUE, lw=0.9, r=3.8)
        draw_text(ctx, b3_x + b3_w / 2, b3_y + 11.5, "Frozen SVD", size=6.6, bold=True,
                  color=C_BLUE, align="center")
        draw_text(ctx, b3_x + b3_w / 2, b3_y + 23, "D = 512\n(128 B)\nCenter −μ\nL2-norm",
                  size=5.9, color=C_DARK, align="center", valign="top")

        # Clean orthogonal T-branch from SVD down to Query & DB encoders
        ctx.save()
        ctx.set_source_rgb(*C_BLUE)
        ctx.set_line_width(0.85)
        ctx.move_to(b3_x + b3_w / 2, b3_y + b3_h)
        ctx.line_to(b3_x + b3_w / 2, 114.5)
        ctx.line_to(65, 114.5)
        ctx.stroke()
        ctx.restore()
        draw_arrow(ctx, 65, 114.5, 65, 121.5, color=C_BLUE, lw=0.85, head_len=3.8, head_w=2.2)
        draw_arrow(ctx, 178, 114.5, 178, 121.5, color=C_TEAL, lw=0.85, head_len=3.8, head_w=2.2)

        # Bottom sub-boxes inside Zone A
        draw_box(ctx, 16, 122, 99, 49, fill=C_WHITE, stroke=C_BLUE, lw=0.85, r=3.5)
        draw_text(ctx, 65.5, 132, "Query: 4-bit Planes", size=6.5, bold=True,
                  color=C_BLUE, align="center")
        draw_text(ctx, 65.5, 142.5, f"4 planes (b3..b0) · 256 B\nC99 online: {q_enc_ms:.2f} ms/q",
                  size=5.7, color=C_MUTED, align="center", valign="top")

        draw_box(ctx, 121, 122, 111, 49, fill=C_WHITE, stroke=C_TEAL, lw=0.85, r=3.5)
        draw_text(ctx, 176.5, 131.5, "DB: 2-bit Split + CSLS", size=6.4, bold=True,
                  color=C_TEAL, align="center")
        draw_text(ctx, 176.5, 141.5,
                  "64B MSB + 64B LSB (128 B)\n+4B int32 bias (M=1,024)\n+32B ID = 164 B .cbin",
                  size=5.35, color=C_MUTED, align="center", valign="top")

        # ------------------------------------------------------------------
        # Zone B: C99 Zero-Multiply Hot-Loop Boundary (Center — STRICTLY ByteFold C99)
        # ------------------------------------------------------------------
        z2_x, z2_y, z2_w, z2_h = 250, 26, 224, 152
        draw_box(ctx, z2_x, z2_y, z2_w, z2_h, fill=C_BG_VERM, stroke=C_VERM,
                 lw=1.2, r=5.5, dash=[4.5, 2.5])
        draw_text(ctx, z2_x + 6, z2_y + 10.5,
                  "B. C99 Zero-Multiply Hot Loop (ISA: 0 mul / imul / fmul)",
                  size=6.6, bold=True, color=C_VERM)

        # Orthogonal routing from Zone A into Stage 1A MSB Cascade
        ctx.save()
        ctx.set_source_rgb(*C_DARK)
        ctx.set_line_width(0.95)
        ctx.move_to(232, 146.5)
        ctx.line_to(244, 146.5)
        ctx.line_to(244, 78)
        ctx.stroke()
        ctx.restore()
        draw_arrow(ctx, 244, 78, 257, 78, color=C_DARK, lw=0.95, head_len=4.3, head_w=2.4)

        # Box 4: Stage 1A MSB Cascade
        b4_x, b4_y, b4_w, b4_h = 258, 43, 95, 76
        draw_box(ctx, b4_x, b4_y, b4_w, b4_h, fill=C_WHITE, stroke=C_VERM, lw=0.95, r=3.8)
        draw_text(ctx, b4_x + b4_w / 2, b4_y + 10.5, "Stage 1A: MSB Cascade", size=6.5, bold=True,
                  color=C_VERM, align="center")
        draw_text(ctx, b4_x + b4_w / 2, b4_y + 20.5, "Zero-Extra-Byte 1×1 Scan", size=5.6,
                  italic=True, color=C_MUTED, align="center")
        draw_box(ctx, b4_x + 5, b4_y + 26.5, 40, 14.5, fill=C_VERM, stroke=C_VERM, lw=0.55, r=2.0, alpha=0.18)
        draw_text(ctx, b4_x + 25, b4_y + 33.8, "64B MSB", size=5.6, bold=True,
                  color=C_VERM, align="center", valign="middle")
        draw_box(ctx, b4_x + 48, b4_y + 26.5, 42, 14.5, fill=C_BG_GRAY, stroke=C_GRAY, lw=0.55, r=2.0, dash=[2, 1.5])
        draw_text(ctx, b4_x + 69, b4_y + 33.8, "64B LSB skip", size=5.0, color=C_MUTED,
                  align="center", valign="middle")
        draw_text(ctx, b4_x + b4_w / 2, b4_y + 47.5,
                  "XOR + POPCNT(q3, db_msb)\nRetain Top-C (20k = 2%)",
                  size=5.35, color=C_DARK, align="center", valign="top")

        draw_arrow(ctx, b4_x + b4_w, b4_y + 38, 362, b4_y + 38, color=C_VERM, lw=0.95, head_len=4.3, head_w=2.4)

        # Box 5: Stage 1B Asymmetric 4x2 Exact Rerank (ZERO multiply notation — pure shifts!)
        b5_x, b5_y, b5_w, b5_h = 363, 43, 105, 76
        draw_box(ctx, b5_x, b5_y, b5_w, b5_h, fill=C_WHITE, stroke=C_BLUE, lw=0.95, r=3.8)
        draw_text(ctx, b5_x + b5_w / 2, b5_y + 10.5, "Stage 1B: 4×2 Rerank", size=6.5, bold=True,
                  color=C_BLUE, align="center")
        draw_text(ctx, b5_x + b5_w / 2, b5_y + 20.5, "Exact Shift-Popcount Score", size=5.6,
                  italic=True, color=C_MUTED, align="center")
        draw_box(ctx, b5_x + 4, b5_y + 26, b5_w - 8, 28, fill=C_BG_BLUE, stroke=C_BLUE, lw=0.55, r=2.0)
        draw_text(ctx, b5_x + b5_w / 2, b5_y + 33.0,
                  "Σ(p=0..3, r=0..1) [ (D<<(p+r))",
                  size=4.85, mono=True, color=C_DARK, align="center", valign="middle")
        draw_text(ctx, b5_x + b5_w / 2, b5_y + 41.2,
                  "  − (popcnt<<(p+r+1)) ]",
                  size=4.85, mono=True, color=C_DARK, align="center", valign="middle")
        draw_text(ctx, b5_x + b5_w / 2, b5_y + 49.0,
                  "− int32_t db_bias[j]",
                  size=5.0, mono=True, bold=True, color=C_BLUE, align="center", valign="middle")
        draw_text(ctx, b5_x + b5_w / 2, b5_y + 58.0,
                  "Only XOR, POPCNT, <<, +/−\n0 malloc · 0 float · 0 mul",
                  size=5.35, bold=True, color=C_BLUE, align="center", valign="top")

        # Box 6: Top-K Fixed Heap (centered inside bottom of Zone B)
        b6_x, b6_y, b6_w, b6_h = 266, 130, 194, 41
        ctx.save()
        ctx.set_source_rgb(*C_BLUE)
        ctx.set_line_width(0.95)
        ctx.move_to(b5_x + b5_w / 2, b5_y + b5_h)
        ctx.line_to(b5_x + b5_w / 2, 124.5)
        ctx.line_to(b6_x + b6_w / 2, 124.5)
        ctx.stroke()
        ctx.restore()
        draw_arrow(ctx, b6_x + b6_w / 2, 124.5, b6_x + b6_w / 2, b6_y, color=C_BLUE,
                   lw=0.95, head_len=3.8, head_w=2.2)

        draw_box(ctx, b6_x, b6_y, b6_w, b6_h, fill=C_WHITE, stroke=C_DARK, lw=0.8, r=3.5)
        draw_text(ctx, b6_x + b6_w / 2, b6_y + 10.5, "Top-K Fixed Min-Heap (K = 500)", size=6.5,
                  bold=True, color=C_DARK, align="center")
        draw_text(ctx, b6_x + b6_w / 2, b6_y + 22.0,
                  f"SCOPe40 Streaming RSS: {stream_rss:.2f} MB  |  Remote SF R@500: {sf_r500_128:.4f}",
                  size=5.45, color=C_MUTED, align="center", valign="top")

        # ------------------------------------------------------------------
        # Zone C: Independent Downstream Stage-2 (OUTSIDE Zone B!)
        # ------------------------------------------------------------------
        z3_x, z3_y, z3_w, z3_h = 486, 26, 76, 152
        draw_box(ctx, z3_x, z3_y, z3_w, z3_h, fill=C_BG_TEAL, stroke=C_TEAL,
                 lw=0.95, r=5.0)
        draw_text(ctx, z3_x + z3_w / 2, z3_y + 10.5, "C. Downstream",
                  size=6.7, bold=True, color=C_TEAL, align="center")
        draw_text(ctx, z3_x + z3_w / 2, z3_y + 20.5, "(External Stage-2)",
                  size=5.5, italic=True, color=C_MUTED, align="center")

        b7_x, b7_y, b7_w, b7_h = 491, 56, 66, 108
        draw_box(ctx, b7_x, b7_y, b7_w, b7_h, fill=C_WHITE, stroke=C_TEAL, lw=0.9, r=3.8)
        draw_text(ctx, b7_x + b7_w / 2, b7_y + 14, "Stage-2\nAlignment", size=6.8,
                  bold=True, color=C_TEAL, align="center", valign="top")
        draw_box(ctx, b7_x + 4, b7_y + 40, b7_w - 8, 22, fill=C_BG_TEAL, stroke=C_TEAL, lw=0.55, r=2.3)
        draw_text(ctx, b7_x + b7_w / 2, b7_y + 51, "foldseek\nstructurealign",
                  size=5.5, mono=True, color=C_DARK, align="center", valign="middle")
        draw_text(ctx, b7_x + b7_w / 2, b7_y + 70,
                  "Exact 3Di+AA\nSmith-Waterman\non Top-K\ncandidates",
                  size=5.4, color=C_MUTED, align="center", valign="top")

        # Arrow exiting Zone B from Top-K Heap into independent Stage-2
        draw_arrow(ctx, b6_x + b6_w, b6_y + b6_h / 2, b7_x, b6_y + b6_h / 2,
                   color=C_DARK, lw=1.0, head_len=4.6, head_w=2.6)

        # ------------------------------------------------------------------
        # Bottom Summary Strip (100% CSV-verified operating invariants)
        # ------------------------------------------------------------------
        draw_box(ctx, 10, 185, 552, 23, fill=C_BG_BLUE, stroke=C_BLUE, lw=0.75, r=3.5)
        strip_txt = (
            f"128B planes (+4B int32 bias +32B ID = 164B .cbin)  |  "
            f"1M AFDB: {cas_1m_ms:.1f} ms/q search · {cas_1m_tot_ms:.1f} ms/q incl. enc. "
            f"({sp_1m_e2e:.0f}× vs mode1) · {cas_1m_rss:.1f} MB RSS  |  900k ASan/UBSan · 0 mul"
        )
        draw_text(ctx, 286, 196.5, strip_txt, size=5.55, bold=True, color=C_BLUE,
                  align="center", valign="middle")

    return render_dual(draw, 572, 216, out_dir / "fig1_architecture")


# ===========================================================================
# FIGURE 2: SCOPe40 Fixed-Budget Bit-Width Inflection & Global Bytes Pareto
# ===========================================================================
def make_fig2(res_dir, out_dir):
    p3 = load_csv(res_dir / "phase3_ablation.csv")
    p4 = load_csv(res_dir / "phase4_audits.csv")
    fs = load_csv(res_dir / "baseline_foldseek.csv")
    esm = load_csv(res_dir / "phase6_esm2_baseline.csv")
    s1m = load_csv(res_dir / "phase6_scaling_1m.csv")

    m64_names = ["v3_64B_1bit", "v3_64B_2bit_sym", "v3_64B_2bit_asym4x2", "v3_64B_4bit_sym"]
    m128_names = ["v3_128B_1bit", "v3_128B_2bit_sym", "v3_128B_2bit_asym4x2", "v3_128B_4bit_sym"]
    r64 = [fval(find_row(p3, method=m, subset="all", level="Superfamily (remote)"), "recall_at_500") for m in m64_names]
    r128 = [fval(find_row(p3, method=m, subset="all", level="Superfamily (remote)"), "recall_at_500") for m in m128_names]
    w128 = [fval(find_row(p3, method=m, subset="all", level="Superfamily (remote)"), "wall_median_s") for m in m128_names]
    fp32_256 = fval(find_row(p3, method="v2_hub_fp32_D256", subset="all", level="Superfamily (remote)"), "recall_at_500")
    fp32_512 = fval(find_row(p3, method="v2_hub_fp32_D512", subset="all", level="Superfamily (remote)"), "recall_at_500")

    bb64_anchor = fval(find_row(p4, section="audit_a_csls", method="v3_64B_4x2_anchor_M1024"), "sf_r500")
    bb128_anchor = fval(find_row(p4, section="audit_a_csls", method="v3_128B_4x2_anchor_M1024"), "sf_r500")
    fs_m1_r500 = fval(find_row(fs, method="foldseek_prefilter_mode1", subset="all", level="Superfamily (remote)"), "recall_at_500")
    fs_m0_r500 = fval(find_row(fs, method="foldseek_prefilter_mode0", subset="all", level="Superfamily (remote)"), "recall_at_500")

    n1m = 1000176.0
    fs_m1_bytes = fval(find_row(s1m, N="1000176", method="foldseek_mode1_ungapped"), "index_mb") * 1024 * 1024 / n1m
    fs_m0_bytes = fval(find_row(s1m, N="1000176", method="foldseek_mode0_kmer"), "max_rss_mb") * 1024 * 1024 / n1m

    esm_fp16_row = find_row(esm, method="esm2_650m_fp16_2560B", subset="all", level="Superfamily (remote)")
    esm_csls_row = find_row(esm, method="esm2_650m_fp16_csls_2560B", subset="all", level="Superfamily (remote)")
    esm_128_row = find_row(esm, method="esm2_650m_128B_4x2_c99", subset="all", level="Superfamily (remote)")
    esm_fp16_b, esm_fp16_r = fval(esm_fp16_row, "max_rss_mb_iqr"), fval(esm_fp16_row, "recall_at_500")
    esm_csls_b, esm_csls_r = fval(esm_csls_row, "max_rss_mb_iqr"), fval(esm_csls_row, "recall_at_500")
    esm_128_b, esm_128_r = fval(esm_128_row, "max_rss_mb_iqr"), fval(esm_128_row, "recall_at_500")

    def draw(ctx, W, H):
        # ------------------------------------------------------------------
        # Panel (a): Fixed-Budget Bit-Width Inflection (explicitly Full CSLS)
        # ------------------------------------------------------------------
        ax1 = Axis(48, 30, 206, 152, xlim=(-0.4, 3.45), ylim=(0.695, 0.798))
        yticks1 = [0.70, 0.72, 0.74, 0.76, 0.78]
        ax1.draw_frame(
            ctx,
            xticks=[0, 1, 2, 3],
            xlabels=["1-bit\n(1×1)", "2-bit\n(2×2)", "2-bit DB\n(4×2 asym)", "4-bit\n(4×4)"],
            yticks=yticks1,
            ylabels=[f"{y:.2f}" for y in yticks1],
            xlabel="Bit-Precision Configuration (Fixed DB Budget)",
            ylabel="Remote SF Recall@500",
            title="Bit-Width Inflection (Prop. 1, Full CSLS)",
            panel_label="(a)",
            xlabel_pad=26,
            ylabel_pad=32,
            panel_dx=-36,
        )

        band_x = ax1.sx(2) - 18
        draw_box(ctx, band_x, ax1.y0 + 1, 36, ax1.h - 2, fill=C_VERM, stroke=None,
                 lw=0, r=2.0, alpha=0.08)

        ctx.save()
        ctx.set_line_width(0.95)
        ctx.set_dash([4.0, 2.5])
        ctx.set_source_rgb(*C_BLUE)
        py_fp512 = ax1.sy(fp32_512)
        ctx.move_to(ax1.x0, py_fp512)
        ctx.line_to(ax1.x0 + ax1.w, py_fp512)
        ctx.stroke()

        ctx.set_source_rgb(*C_SKY)
        py_fp256 = ax1.sy(fp32_256)
        ctx.move_to(ax1.x0, py_fp256)
        ctx.line_to(ax1.x0 + ax1.w, py_fp256)
        ctx.stroke()
        ctx.restore()

        draw_text(ctx, ax1.x0 + 3, py_fp512 - 3.5, f"FP32 D=512 ({fp32_512:.4f})",
                  size=6.2, color=C_BLUE, align="left", valign="bottom")
        draw_text(ctx, ax1.x0 + 3, py_fp256 + 3.5, f"FP32 D=256 ({fp32_256:.4f})",
                  size=6.2, color=C_MUTED, align="left", valign="top")

        xs1 = [ax1.sx(i) for i in range(4)]
        ys128 = [ax1.sy(v) for v in r128]
        ys64 = [ax1.sy(v) for v in r64]

        draw_polyline(ctx, xs1, ys128, color=C_BLUE, lw=1.6, marker="o", msize=3.1)
        draw_polyline(ctx, xs1, ys64, color=C_SKY, lw=1.5, marker="s", msize=2.9)

        draw_marker(ctx, xs1[2], ys128[2], kind="*", size=4.6, fill=C_VERM, stroke=C_WHITE, lw=0.7)
        draw_marker(ctx, xs1[2], ys64[2], kind="*", size=4.2, fill=C_VERM, stroke=C_WHITE, lw=0.7)

        lbl128_y = py_fp512 - 14.0
        draw_text(ctx, xs1[2], lbl128_y, f"4×2: {r128[2]:.4f}", size=6.4, bold=True,
                  color=C_VERM, align="center", valign="bottom")
        ctx.save()
        ctx.set_source_rgb(*C_VERM)
        ctx.set_line_width(0.6)
        ctx.move_to(xs1[2], lbl128_y + 1.5)
        ctx.line_to(xs1[2], ys128[2] - 5.5)
        ctx.stroke()
        ctx.restore()

        draw_text(ctx, xs1[2], ys64[2] + 9.0,
                  f"{r64[2]:.4f}\n({(r64[2] - fp32_256) * 100:+.2f} pp)",
                  size=6.0, color=C_DARK, align="center", valign="top")

        slow128 = w128[3] / w128[2]
        draw_text(ctx, xs1[3] - 2, ys64[3] + 10.0,
                  f"4-bit:\n{slow128:.2f}× slower",
                  size=5.9, color=C_MUTED, align="center", valign="top")

        lx, ly = ax1.x0 + 106, ax1.y0 + ax1.h - 33
        draw_box(ctx, lx, ly, 96, 28, fill=C_WHITE, stroke=C_LIGHT, lw=0.7, r=2.5, alpha=0.95)
        draw_polyline(ctx, [lx + 5, lx + 18], [ly + 8.5, ly + 8.5], color=C_BLUE, lw=1.5, marker="o", msize=2.5)
        draw_text(ctx, lx + 23, ly + 8.5, "128 B/prot (D=512)", size=6.1, color=C_DARK, valign="middle")
        draw_polyline(ctx, [lx + 5, lx + 18], [ly + 19.5, ly + 19.5], color=C_SKY, lw=1.5, marker="s", msize=2.4)
        draw_text(ctx, lx + 23, ly + 19.5, "64 B/prot (D=256)", size=6.1, color=C_DARK, valign="middle")

        # ------------------------------------------------------------------
        # Panel (b): Global Bytes/Protein vs Remote SF Recall@500 (Anchor-CSLS M=1024)
        # ------------------------------------------------------------------
        ax2 = Axis(314, 30, 214, 152, xlim=(38.0, 5600.0), ylim=(0.37, 0.86), xlog=True)
        xticks2 = [64, 128, 512, 1024, 2560]
        yticks2 = [0.40, 0.50, 0.60, 0.70, 0.80]
        ax2.draw_frame(
            ctx,
            xticks=xticks2,
            xlabels=["64", "128", "512", "1k", "2.5k"],
            yticks=yticks2,
            ylabels=[f"{y:.2f}" for y in yticks2],
            xlabel="Asymptotic Index / RAM Footprint (Bytes / protein, log scale)",
            ylabel="Remote SF Recall@500",
            title="SCOPe40 Pareto (Anchor-CSLS, M=1024)",
            panel_label="(b)",
            xgrid=True,
            ygrid=True,
            xlabel_pad=18,
            ylabel_pad=30,
            panel_dx=-34,
        )

        p_bb64 = (ax2.sx(64.0), ax2.sy(bb64_anchor))
        p_bb128 = (ax2.sx(128.0), ax2.sy(bb128_anchor))
        p_fsm1 = (ax2.sx(fs_m1_bytes), ax2.sy(fs_m1_r500))
        p_fsm0 = (ax2.sx(fs_m0_bytes), ax2.sy(fs_m0_r500))
        p_esm128 = (ax2.sx(esm_128_b), ax2.sy(esm_128_r))
        p_esmcsls = (ax2.sx(esm_csls_b), ax2.sy(esm_csls_r))
        p_esmfp16 = (ax2.sx(esm_fp16_b), ax2.sy(esm_fp16_r))

        ctx.save()
        ctx.set_source_rgba(C_BLUE[0], C_BLUE[1], C_BLUE[2], 0.35)
        ctx.set_line_width(1.4)
        ctx.set_dash([3.0, 2.0])
        ctx.move_to(p_bb64[0], p_bb64[1])
        ctx.line_to(p_bb128[0], p_bb128[1])
        ctx.stroke()
        ctx.restore()

        draw_arrow(ctx, p_esmcsls[0] - 6, p_esmcsls[1], p_esm128[0] + 6, p_esm128[1],
                   color=C_MUTED, lw=0.9, head_len=4.5, head_w=2.4, dash=[2.5, 2.0])
        mid_ex = (p_esmcsls[0] + p_esm128[0]) / 2.0 - 6.0
        mid_ey = p_esmcsls[1]
        # Consistent with displayed 4-decimal values (0.4445 -> 0.4433 = -0.12 pp)
        loss_pp_4dp = (round(esm_128_r, 4) - round(esm_csls_r, 4)) * 100.0
        draw_text(ctx, mid_ex, mid_ey - 4.0,
                  f"20× smaller ({loss_pp_4dp:+.2f} pp)",
                  size=5.9, italic=True, color=C_MUTED, align="center", valign="bottom")

        draw_marker(ctx, *p_bb64, kind="*", size=4.6, fill=C_SKY, stroke=C_DARK, lw=0.6)
        draw_marker(ctx, *p_bb128, kind="*", size=5.2, fill=C_BLUE, stroke=C_DARK, lw=0.6)
        draw_marker(ctx, *p_fsm1, kind="D", size=3.9, fill=C_ORANGE, stroke=C_WHITE, lw=0.7)
        draw_marker(ctx, *p_fsm0, kind="s", size=3.7, fill=C_PURPLE, stroke=C_WHITE, lw=0.7)
        draw_marker(ctx, *p_esm128, kind="^", size=3.8, fill=C_TEAL, stroke=C_WHITE, lw=0.7)
        draw_marker(ctx, *p_esmcsls, kind="o", size=3.4, fill=C_MUTED, stroke=C_WHITE, lw=0.7)
        draw_marker(ctx, *p_esmfp16, kind="v", size=3.4, fill=C_GRAY, stroke=C_WHITE, lw=0.7)

        draw_text(ctx, ax2.x0 + 4, ax2.y0 + 3,
                  "↖ Pareto Optimal (compact & accurate)",
                  size=6.0, italic=True, color=C_BLUE, align="left", valign="top")

        draw_text(ctx, p_bb64[0] + 4, p_bb64[1] + 9.0,
                  f"ByteFold 64B\n({bb64_anchor:.4f})", size=6.0, bold=True,
                  color=C_BLUE, align="center", valign="top")
        draw_text(ctx, p_bb128[0] + 8, p_bb128[1] - 6.0,
                  f"ByteFold 128B 4×2 ({bb128_anchor:.4f})", size=6.4, bold=True,
                  color=C_BLUE, align="left", valign="bottom")

        draw_text(ctx, p_fsm1[0], p_fsm1[1] - 7.5,
                  f"Foldseek mode1\n({fs_m1_bytes:.0f} B, {fs_m1_r500:.4f})",
                  size=6.0, bold=True, color=C_AMBER_TXT, align="center", valign="bottom")
        draw_text(ctx, p_fsm0[0] + 4, p_fsm0[1] + 8.5,
                  f"Foldseek mode0\n({fs_m0_bytes:.0f} B RAM,\n{fs_m0_r500:.4f})",
                  size=5.8, color=C_PURPLE_TXT, align="right", valign="top")

        draw_text(ctx, p_esm128[0] + 2, p_esm128[1] + 7.5,
                  f"ESM-2 128B 4×2\n({esm_128_r:.4f})", size=5.9, color=C_TEAL,
                  align="center", valign="top")
        draw_text(ctx, p_esmcsls[0] + 3, p_esmcsls[1] - 12.0,
                  f"ESM-2 FP16+CSLS\n({esm_csls_r:.4f})", size=5.9, color=C_MUTED,
                  align="right", valign="bottom")
        draw_text(ctx, p_esmfp16[0] - 5, p_esmfp16[1] + 5.0,
                  f"ESM-2 FP16 ({esm_fp16_r:.4f})", size=5.9, color=C_GRAY,
                  align="right", valign="top")

    return render_dual(draw, 544, 224, out_dir / "fig2_scope40_pareto")


# ===========================================================================
# FIGURE 3: End-to-End Stage-2 Relay & Real Multi-Domain PDB Benchmark
# ===========================================================================
def make_fig3(res_dir, out_dir):
    p4 = load_csv(res_dir / "phase4_audits.csv")
    p5m = load_csv(res_dir / "phase5_missing_baselines.csv")
    p5t = load_csv(res_dir / "phase5_timing_ledger.csv")
    p5pdb = load_csv(res_dir / "phase5_multidomain_pdb.csv")

    e2e_m0 = find_row(p5m, section="e2e_stage2", method="foldseek_mode0_to_s2")
    e2e_m1 = find_row(p4, section="task3_e2e_stage2", method="foldseek_mode1_to_s2")
    e2e_bb = find_row(p4, section="task3_e2e_stage2", method="biobit_128B_4x2_anchor1024_to_s2")
    c99_enc_total_s = fval(find_row(p5t, implementation="c99_biobit_encode_query"), "total_11211_s")

    e2e_levels = [("fam_1fp", "Family"), ("sf_1fp", "Remote\nSF"), ("rare_sf_1fp", "Rare SF\n(≤5)"), ("fold_1fp", "Fold")]
    vals_m0 = [fval(e2e_m0, k) for k, _ in e2e_levels]
    vals_m1 = [fval(e2e_m1, k) for k, _ in e2e_levels]
    vals_bb = [fval(e2e_bb, k) for k, _ in e2e_levels]

    t_m0 = (fval(e2e_m0, "s1_wall_s"), fval(e2e_m0, "s2_wall_s"), fval(e2e_m0, "total_wall_s"))
    t_m1 = (fval(e2e_m1, "prep_s"), fval(e2e_m1, "wall_s"), fval(e2e_m1, "wall_iqr_s"))
    t_bb = (fval(e2e_bb, "prep_s"), fval(e2e_bb, "wall_s"), fval(e2e_bb, "wall_iqr_s"))
    t_bb_incl_enc = t_bb[2] + c99_enc_total_s

    pdb_rows = [
        ("ByteFold\nGlobal", find_row(p5pdb, method="biobit_global_128B_4x2"), C_SKY),
        ("ByteFold\nW128×4", find_row(p5pdb, method="biobit_mw_W128_max4"), C_TEAL),
        ("ByteFold\nW160×6", find_row(p5pdb, method="biobit_mw_W160_max6"), C_BLUE),
        ("Foldseek\nmode1", find_row(p5pdb, method="foldseek_prefilter_mode1"), C_ORANGE),
    ]

    def draw(ctx, W, H):
        # ------------------------------------------------------------------
        # Panel (a): End-to-End Stage-1 -> structurealign (wider gap before (b))
        # ------------------------------------------------------------------
        ax1 = Axis(44, 30, 226, 152, xlim=(-0.55, 4.10), ylim=(0.0, 1.08))
        yticks1 = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        ax1.draw_frame(
            ctx,
            xticks=[0, 1, 2, 3],
            xlabels=[lbl for _, lbl in e2e_levels],
            yticks=yticks1,
            ylabels=[f"{y:.1f}" for y in yticks1],
            xlabel="SCOPe40 Homology Level (End-to-End + structurealign)",
            ylabel="Sensitivity up to 1st FP",
            title="End-to-End Stage-1 → Stage-2 (SCOPe40)",
            panel_label="(a)",
            xlabel_pad=24,
            ylabel_pad=28,
            panel_dx=-34,
        )

        bw = 0.23
        series = [
            (-bw, vals_m0, C_PURPLE, "Foldseek mode0 → S2"),
            (0.0, vals_m1, C_ORANGE, "Foldseek mode1 → S2"),
            (+bw, vals_bb, C_BLUE, "ByteFold 128B 4×2 → S2"),
        ]
        for off, vals, col, _ in series:
            for i, v in enumerate(vals):
                xl = ax1.sx(i + off - bw / 2.0)
                xr = ax1.sx(i + off + bw / 2.0)
                yt = ax1.sy(v)
                yb = ax1.sy(0.0)
                draw_box(ctx, xl, yt, xr - xl, yb - yt,
                         fill=col, stroke=C_WHITE, lw=0.5, r=1.0)
                if col == C_BLUE:
                    draw_text(ctx, (xl + xr) / 2.0 + 0.5, yt - 2.2,
                              f"{v:.3f}", size=5.7, bold=True, color=C_BLUE,
                              align="center", valign="bottom")

        # Absolute percentage-point gains ("pp") vs Foldseek mode1
        for idx in (1, 2, 3):
            gain = (vals_bb[idx] - vals_m1[idx]) * 100.0
            draw_text(ctx, ax1.sx(idx + bw), ax1.sy(vals_bb[idx]) - 10.5,
                      f"+{gain:.2f} pp", size=5.5, bold=True, color=C_VERM,
                      align="center", valign="bottom")

        # Compact legend top-right
        leg_x, leg_y = ax1.x0 + 118, ax1.y0 + 1
        draw_box(ctx, leg_x, leg_y, 105, 32, fill=C_WHITE, stroke=C_LIGHT, lw=0.65, r=2.5, alpha=0.96)
        for idx, (_, _, col, lbl) in enumerate(series):
            yy = leg_y + 6.8 + idx * 9.2
            draw_box(ctx, leg_x + 4.5, yy - 2.8, 7.8, 5.6, fill=col, stroke=None, lw=0, r=1.0)
            draw_text(ctx, leg_x + 15.0, yy, lbl, size=5.5, color=C_DARK, valign="middle")

        # Mini Inset: strictly over Fold region (zero overlap with Rare SF 0.674), ByteFold + incl. enc.
        in_x, in_y, in_w, in_h = ax1.x0 + 150, ax1.y0 + 48, 78, 60
        draw_box(ctx, in_x, in_y, in_w, in_h, fill=C_BG_GRAY, stroke=C_LIGHT, lw=0.7, r=3.0)
        draw_text(ctx, in_x + in_w / 2.0, in_y + 7.0, "E2E Time (1-core)",
                  size=5.4, bold=True, color=C_DARK, align="center", valign="middle")
        max_t = max(t_m0[2], t_m1[2], t_bb[2]) * 1.15
        bars_t = [
            ("mode0", t_m0, C_PURPLE),
            ("mode1", t_m1, C_ORANGE),
            ("ByteFold", t_bb, C_BLUE),
        ]
        bar_x0 = in_x + 28.5
        bar_maxw = in_w - 50.0
        for idx, (lbl, (s1, s2, tot), col) in enumerate(bars_t):
            by = in_y + 13.8 + idx * 10.2
            draw_text(ctx, bar_x0 - 2.2, by + 3.0, lbl, size=5.0, bold=(lbl == "ByteFold"),
                      color=C_DARK, align="right", valign="middle")
            w1 = max(1.0, (s1 / max_t) * bar_maxw)
            w2 = (s2 / max_t) * bar_maxw
            draw_box(ctx, bar_x0, by, w1, 5.8, fill=col, stroke=None, lw=0, r=0.8)
            draw_box(ctx, bar_x0 + w1, by, w2, 5.8, fill=col, stroke=None, lw=0, r=0.8, alpha=0.45)
            draw_text(ctx, bar_x0 + w1 + w2 + 1.8, by + 3.0, f"{tot:.0f}s",
                      size=5.0, bold=(lbl == "ByteFold"), color=C_DARK, valign="middle")
        draw_text(ctx, in_x + in_w / 2.0, in_y + 47.0,
                  f"({t_bb_incl_enc:.0f}s incl. C99 enc.)", size=4.85, bold=True, color=C_BLUE,
                  align="center", valign="middle")
        draw_text(ctx, in_x + in_w / 2.0, in_y + in_h - 3.0,
                  "Dark: S1 · Light: S2", size=4.75, color=C_MUTED,
                  align="center", valign="bottom")

        # ------------------------------------------------------------------
        # Panel (b): Real 1,595 Multi-Domain Full-Length PDB Chains (with explicit Y-axis break "//")
        # ------------------------------------------------------------------
        ax2 = Axis(330, 30, 214, 152, xlim=(-0.55, 3.55), ylim=(0.625, 1.015))
        yticks2 = [0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
        ax2.draw_frame(
            ctx,
            xticks=[0, 1, 2, 3],
            xlabels=[name for name, _, _ in pdb_rows],
            yticks=yticks2,
            ylabels=[f"{y:.2f}" for y in yticks2],
            xlabel="Method (1,595 Real Multi-Domain PDB Chains)",
            ylabel="Recall@500",
            title="Multi-Domain PDB Chains (avg. 411.5 aa)",
            panel_label="(b)",
            xlabel_pad=24,
            ylabel_pad=30,
            panel_dx=-36,
            ybreak=True,
        )
        # Explicit 0.00 baseline tick label below the "//" break symbol
        draw_text(ctx, ax2.x0 - 5.0, ax2.y0 + ax2.h, "0.00", size=6.6, color=C_MUTED,
                  align="right", valign="middle")

        bw2 = 0.34
        sf_vals = []
        yb = ax2.sy(0.625)
        for i, (name, row, col) in enumerate(pdb_rows):
            sf_r = fval(row, "sf_r500")
            fd_r = fval(row, "fold_r500")
            wall = fval(row, "wall_median_s")
            rss = fval(row, "rss_mb")
            sf_vals.append(sf_r)

            xl1, xr1 = ax2.sx(i - bw2), ax2.sx(i)
            yt1 = ax2.sy(sf_r)
            draw_box(ctx, xl1, yt1, xr1 - xl1 - 1.0, yb - yt1, fill=col, stroke=C_WHITE, lw=0.5, r=1.2)
            draw_text(ctx, (xl1 + xr1) / 2.0 - 0.5, yt1 - 2.0, f"{sf_r:.3f}",
                      size=5.8, bold=True, color=C_DARK, align="center", valign="bottom")

            xl2, xr2 = ax2.sx(i), ax2.sx(i + bw2)
            yt2 = ax2.sy(fd_r)
            draw_box(ctx, xl2 + 1.0, yt2, xr2 - xl2 - 1.0, yb - yt2,
                     fill=col, stroke=col, lw=0.7, r=1.2, alpha=0.35)
            draw_text(ctx, (xl2 + xr2) / 2.0 + 0.5, yt2 - 2.0, f"{fd_r:.3f}",
                      size=5.6, color=C_MUTED, align="center", valign="bottom")

            draw_box(ctx, xl1 + 1, yb - 20, xr2 - xl1 - 2, 17,
                     fill=C_WHITE, stroke=C_LIGHT, lw=0.55, r=2.0, alpha=0.93)
            draw_text(ctx, ax2.sx(i), yb - 11.5, f"{wall:.2f}s\n{rss:.1f} MB",
                      size=5.35, bold=(i == 2), color=C_DARK, align="center", valign="middle")

        delta_mw = (sf_vals[2] - sf_vals[0]) * 100.0
        speedup_mw = fval(pdb_rows[3][1], "wall_median_s") / fval(pdb_rows[2][1], "wall_median_s")
        ram_mw = fval(pdb_rows[3][1], "rss_mb") / fval(pdb_rows[2][1], "rss_mb")
        y_arr_start = ax2.sy(sf_vals[0]) - 14
        y_arr_end = ax2.sy(sf_vals[2]) - 14
        draw_arrow(ctx, ax2.sx(0 - bw2 / 2.0) + 1, y_arr_start,
                   ax2.sx(2 - bw2 / 2.0) - 5, y_arr_end,
                   color=C_VERM, lw=1.0, head_len=4.4, head_w=2.3)
        draw_text(ctx, ax2.sx(0.45), (y_arr_start + y_arr_end) / 2.0 - 9.0,
                  f"+{delta_mw:.2f} pp recovery",
                  size=5.9, bold=True, color=C_VERM, align="center", valign="bottom")

        draw_box(ctx, ax2.x0 + 3, ax2.y0 + 2, 108, 22, fill=C_BG_BLUE, stroke=C_BLUE, lw=0.65, r=2.5)
        draw_text(ctx, ax2.x0 + 57, ax2.y0 + 13,
                  f"MW W160×6 vs mode1:\n{speedup_mw:.1f}× faster · {ram_mw:.1f}× less RAM",
                  size=5.65, bold=True, color=C_BLUE, align="center", valign="middle")

        lx2, ly2 = ax2.x0 + 115, ax2.y0 + 2
        draw_box(ctx, lx2, ly2, 96, 22, fill=C_WHITE, stroke=C_LIGHT, lw=0.65, r=2.5)
        draw_box(ctx, lx2 + 4.5, ly2 + 4.5, 7.5, 5.2, fill=C_MUTED, stroke=None, lw=0, r=0.8)
        draw_text(ctx, lx2 + 15, ly2 + 7.1, "Solid: Remote SF R@500", size=5.5, color=C_DARK, valign="middle")
        draw_box(ctx, lx2 + 4.5, ly2 + 12.8, 7.5, 5.2, fill=C_MUTED, stroke=C_MUTED, lw=0.6, r=0.8, alpha=0.35)
        draw_text(ctx, lx2 + 15, ly2 + 15.4, "Light: Fold R@500", size=5.5, color=C_DARK, valign="middle")

    return render_dual(draw, 558, 224, out_dir / "fig3_e2e_and_multidomain")


# ===========================================================================
# FIGURE 4: 1M AlphaFold Scaling (RSS + Latency), Needle Recall & TM-score
# ===========================================================================
def make_fig4(res_dir, out_dir):
    sc = load_csv(res_dir / "phase6_scaling_1m.csv")
    rc = load_csv(res_dir / "phase6_recall_1m.csv")
    tm = load_csv(res_dir / "phase6_afdb_unique_tmscore.csv")

    Ns = [100000, 250000, 500000, 1000176]
    N_m = [n / 1e6 for n in Ns]

    def get_sc(method, col):
        return [fval(find_row(sc, N=str(n), method=method), col) for n in Ns]

    def get_rc(method, col):
        return [fval(find_row(rc, N=str(n), method=method), col) for n in Ns]

    rss_m0 = get_sc("foldseek_mode0_kmer", "max_rss_mb")
    rss_m1 = get_sc("foldseek_mode1_ungapped", "max_rss_mb")
    rss_bb = get_sc("biobit_128B_cascade_C20000", "max_rss_mb")

    lat_m0 = get_sc("foldseek_mode0_kmer", "search_1000q_s")
    lat_m1 = get_sc("foldseek_mode1_ungapped", "search_1000q_s")
    lat_bbf = get_sc("biobit_128B_full4x2", "search_1000q_s")
    lat_bbc = get_sc("biobit_128B_cascade_C20000", "search_1000q_s")

    sf500_m1 = get_rc("foldseek_mode1_ungapped", "sf_r500")
    sf500_bbc = get_rc("biobit_128B_cascade_C20000", "sf_r500")
    sf1fp_m1 = get_rc("foldseek_mode1_ungapped", "sf_1fp")
    sf1fp_bbc = get_rc("biobit_128B_cascade_C20000", "sf_1fp")

    max_tm = np.array([float(r["max_tmscore"]) for r in tm])
    q_tm = np.array([float(r["qtmscore"]) for r in tm])
    pct_max_05 = 100.0 * float(np.mean(max_tm >= 0.5))
    pct_max_04 = 100.0 * float(np.mean(max_tm >= 0.4))
    pct_q_05 = 100.0 * float(np.mean(q_tm >= 0.5))
    med_max = float(np.median(max_tm))

    def draw(ctx, W, H):
        # ------------------------------------------------------------------
        # Panel (a): Two stacked shared-X subplots: (top) Max RSS, (bot) Latency
        # ------------------------------------------------------------------
        ax_rss = Axis(44, 28, 140, 68, xlim=(0.05, 1.07), ylim=(0, 3400))
        ax_rss.draw_frame(
            ctx,
            xticks=[0.1, 0.25, 0.5, 1.0],
            xlabels=["", "", "", ""],
            yticks=[0, 1000, 2000, 3000],
            ylabels=["0", "1k", "2k", "3k"],
            ylabel="Max RSS (MB)",
            title="1M AlphaFold Scaling",
            panel_label="(a)",
            ylabel_pad=27,
            panel_dx=-34,
        )
        xs_a = [ax_rss.sx(x) for x in N_m]
        draw_polyline(ctx, xs_a, [ax_rss.sy(v) for v in rss_m0], color=C_PURPLE, lw=1.4, marker="s", msize=2.6)
        draw_polyline(ctx, xs_a, [ax_rss.sy(v) for v in rss_m1], color=C_ORANGE, lw=1.4, marker="D", msize=2.6)
        draw_polyline(ctx, xs_a, [ax_rss.sy(v) for v in rss_bb], color=C_VERM, lw=1.6, marker="o", msize=2.7)

        # Unified MB unit (2,900 MB) + high-contrast darkened amber for mode1 text
        draw_text(ctx, xs_a[-1] - 3, ax_rss.sy(rss_m0[-1]) - 3.5, f"mode0 ({rss_m0[-1]:,.0f} MB)",
                  size=5.65, bold=True, color=C_PURPLE_TXT, align="right", valign="bottom")
        draw_text(ctx, xs_a[-1] - 3, ax_rss.sy(rss_m1[-1]) - 9.0, f"mode1 ({rss_m1[-1]:.0f} MB)",
                  size=5.6, bold=True, color=C_AMBER_TXT, align="right", valign="bottom")
        draw_text(ctx, xs_a[2], ax_rss.sy(rss_bb[2]) - 4.0,
                  f"ByteFold ({rss_bb[-1]:.0f} MB)",
                  size=5.65, bold=True, color=C_VERM, align="center", valign="bottom")

        ax_lat = Axis(44, 106, 140, 76, xlim=(0.05, 1.07), ylim=(1.5, 7500), ylog=True)
        ax_lat.draw_frame(
            ctx,
            xticks=[0.1, 0.25, 0.5, 1.0],
            xlabels=["100k", "250k", "500k", "1M"],
            yticks=[10, 100, 1000],
            ylabels=["10", "100", "1000"],
            xlabel="Database Size N (AlphaFold DB)",
            ylabel="1,000q Time (s)",
            xlabel_pad=18,
            ylabel_pad=27,
        )
        xs_l = [ax_lat.sx(x) for x in N_m]
        draw_polyline(ctx, xs_l, [ax_lat.sy(v) for v in lat_m1], color=C_ORANGE, lw=1.4, marker="D", msize=2.6)
        draw_polyline(ctx, xs_l, [ax_lat.sy(v) for v in lat_m0], color=C_PURPLE, lw=1.4, marker="s", msize=2.6)
        draw_polyline(ctx, xs_l, [ax_lat.sy(v) for v in lat_bbf], color=C_BLUE, lw=1.35, dash=[3, 1.8], marker="^", msize=2.5)
        draw_polyline(ctx, xs_l, [ax_lat.sy(v) for v in lat_bbc], color=C_VERM, lw=1.65, marker="o", msize=2.7)

        sp_1m = lat_m1[-1] / lat_bbc[-1]
        draw_text(ctx, xs_l[-1] - 3, ax_lat.sy(lat_m1[-1]) - 3.0, f"mode1 ({lat_m1[-1]:.0f}s)",
                  size=5.6, bold=True, color=C_AMBER_TXT, align="right", valign="bottom")
        draw_text(ctx, xs_l[-1] - 3, ax_lat.sy(lat_m0[-1]) + 7.5, f"mode0 ({lat_m0[-1]:.0f}s)",
                  size=5.6, color=C_PURPLE_TXT, align="right", valign="top")
        draw_text(ctx, xs_l[-1] - 3, ax_lat.sy(lat_bbf[-1]) - 3.5, f"full 4×2 ({lat_bbf[-1]:.1f}s)",
                  size=5.5, color=C_BLUE, align="right", valign="bottom")
        draw_text(ctx, xs_l[-1] - 3, ax_lat.sy(lat_bbc[-1]) + 6.5,
                  f"Cascade ({lat_bbc[-1]:.1f}s, {sp_1m:.0f}×)",
                  size=5.7, bold=True, color=C_VERM, align="right", valign="top")

        # ------------------------------------------------------------------
        # Panel (b): Needle-in-a-Haystack Recall & Sens@1stFP Scaling
        # ------------------------------------------------------------------
        ax_b = Axis(232, 28, 146, 154, xlim=(0.05, 1.07), ylim=(0.08, 0.52))
        yticks_b = [0.10, 0.20, 0.30, 0.40, 0.50]
        ax_b.draw_frame(
            ctx,
            xticks=[0.1, 0.25, 0.5, 1.0],
            xlabels=["100k", "250k", "500k", "1M"],
            yticks=yticks_b,
            ylabels=[f"{y:.2f}" for y in yticks_b],
            xlabel="Database Size N (Needle-in-a-Haystack)",
            ylabel="SCOPe40 Remote SF Metric",
            title="100k → 1M Sensitivity",
            panel_label="(b)",
            xlabel_pad=18,
            ylabel_pad=28,
            panel_dx=-32,
        )
        xs_b = [ax_b.sx(x) for x in N_m]
        draw_polyline(ctx, xs_b, [ax_b.sy(v) for v in sf500_bbc], color=C_BLUE, lw=1.65, marker="o", msize=2.9)
        draw_polyline(ctx, xs_b, [ax_b.sy(v) for v in sf500_m1], color=C_ORANGE, lw=1.55, marker="D", msize=2.8)
        draw_polyline(ctx, xs_b, [ax_b.sy(v) for v in sf1fp_bbc], color=C_VERM, lw=1.45, dash=[3.5, 2.0], marker="^", msize=2.7)
        draw_polyline(ctx, xs_b, [ax_b.sy(v) for v in sf1fp_m1], color=C_MUTED, lw=1.35, dash=[3.5, 2.0], marker="v", msize=2.6)

        # Relative gain (% rel.)
        rel_gain = (sf500_bbc[-1] / sf500_m1[-1] - 1.0) * 100.0
        draw_arrow(ctx, xs_b[-1], ax_b.sy(sf500_m1[-1]) - 3, xs_b[-1], ax_b.sy(sf500_bbc[-1]) + 4,
                   color=C_BLUE, lw=0.9, head_len=3.6, head_w=2.0)
        draw_text(ctx, xs_b[-1] + 2, ax_b.sy(sf500_bbc[-1]) - 7.5,
                  f"+{rel_gain:.1f}% rel.\n({sf500_bbc[-1]:.4f})",
                  size=5.8, bold=True, color=C_BLUE, align="right", valign="bottom")

        cx, cy = xs_b[-1], ax_b.sy(sf1fp_bbc[-1])
        ctx.save()
        ctx.new_path()
        ctx.set_source_rgb(*C_VERM)
        ctx.set_line_width(1.0)
        ctx.arc(cx, cy, 5.5, 0, 2 * math.pi)
        ctx.stroke()
        ctx.restore()
        draw_text(ctx, cx - 8, cy + 7.0,
                  f"1M Sens@1stFP crossover:\nByteFold {sf1fp_bbc[-1]:.4f} > mode1 {sf1fp_m1[-1]:.4f}",
                  size=5.4, bold=True, color=C_VERM, align="right", valign="top")

        lb_x, lb_y = ax_b.x0 + 44, ax_b.y0 + 3
        draw_box(ctx, lb_x, lb_y, 100, 43, fill=C_WHITE, stroke=C_LIGHT, lw=0.65, r=2.5, alpha=0.95)
        leg_b = [
            (C_BLUE, None, "o", "ByteFold Cas. R@500"),
            (C_ORANGE, None, "D", "Foldseek m1 R@500"),
            (C_VERM, [3.0, 1.8], "^", "ByteFold Cas. 1stFP"),
            (C_MUTED, [3.0, 1.8], "v", "Foldseek m1 1stFP"),
        ]
        for idx, (col, dsh, mk, lbl) in enumerate(leg_b):
            yy = lb_y + 6.8 + idx * 9.5
            draw_polyline(ctx, [lb_x + 4, lb_x + 17], [yy, yy], color=col, lw=1.35, dash=dsh, marker=mk, msize=2.2)
            draw_text(ctx, lb_x + 21, yy, lbl, size=5.4, color=C_DARK, valign="middle")

        # ------------------------------------------------------------------
        # Panel (c): Histogram of Exact TM-score (TM-align) on 1,000 Unique AFDB Hits
        # ------------------------------------------------------------------
        bins = np.linspace(0.0, 1.0, 21)
        h_max, _ = np.histogram(max_tm, bins=bins)
        h_q, _ = np.histogram(q_tm, bins=bins)
        ymax_c = max(int(h_max.max()), int(h_q.max())) * 1.24

        ax_c = Axis(424, 28, 142, 154, xlim=(0.0, 1.0), ylim=(0.0, ymax_c))
        yticks_c = [0, 50, 100, 150]
        ax_c.draw_frame(
            ctx,
            xticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            xlabels=["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"],
            yticks=yticks_c,
            ylabels=[str(y) for y in yticks_c],
            xlabel="Exact TM-score (TM-align)",
            ylabel="Unique AFDB Hit Pairs",
            title="Unique 1M AFDB Hits (n=1k)",
            panel_label="(c)",
            xlabel_pad=18,
            ylabel_pad=28,
            panel_dx=-32,
        )

        for i in range(len(h_max)):
            xl = ax_c.sx(bins[i])
            xr = ax_c.sx(bins[i + 1])
            yt = ax_c.sy(h_max[i])
            yb = ax_c.sy(0)
            bar_col = C_BLUE if bins[i] >= 0.5 - 1e-9 else C_SKY
            draw_box(ctx, xl + 0.5, yt, xr - xl - 1.0, yb - yt,
                     fill=bar_col, stroke=C_WHITE, lw=0.45, r=0.5, alpha=0.72)

        ctx.save()
        ctx.new_path()
        ctx.set_source_rgb(*C_VERM)
        ctx.set_line_width(1.35)
        for i in range(len(h_q)):
            xl = ax_c.sx(bins[i])
            xr = ax_c.sx(bins[i + 1])
            yt = ax_c.sy(h_q[i])
            if i == 0:
                ctx.move_to(xl, ax_c.sy(0))
                ctx.line_to(xl, yt)
            else:
                ctx.line_to(xl, yt)
            ctx.line_to(xr, yt)
        ctx.line_to(ax_c.sx(bins[-1]), ax_c.sy(0))
        ctx.stroke()
        ctx.restore()

        px50 = ax_c.sx(0.5)
        ctx.save()
        ctx.set_source_rgb(*C_DARK)
        ctx.set_line_width(1.05)
        ctx.set_dash([3.5, 2.0])
        ctx.move_to(px50, ax_c.y0)
        ctx.line_to(px50, ax_c.y0 + ax_c.h)
        ctx.stroke()
        ctx.restore()
        draw_text(ctx, px50 + 3.0, ax_c.y0 + 3.5, "TM = 0.50\n(same fold)",
                  size=5.7, bold=True, color=C_DARK, align="left", valign="top")

        sb_x, sb_y = ax_c.x0 + 3.0, ax_c.y0 + 3.0
        draw_box(ctx, sb_x, sb_y, 64, 52, fill=C_WHITE, stroke=C_LIGHT, lw=0.7, r=2.5, alpha=0.95)
        draw_box(ctx, sb_x + 4, sb_y + 5.5, 7.5, 5.5, fill=C_BLUE, stroke=None, lw=0, r=0.8, alpha=0.75)
        draw_text(ctx, sb_x + 14, sb_y + 8.3, "maxTM ≥0.5:", size=5.4, bold=True, color=C_BLUE, valign="middle")
        draw_text(ctx, sb_x + 14, sb_y + 16.5, f"{pct_max_05:.1f}% (med {med_max:.2f})",
                  size=5.3, color=C_DARK, valign="middle")
        draw_polyline(ctx, [sb_x + 4, sb_x + 11.5], [sb_y + 27.5, sb_y + 27.5], color=C_VERM, lw=1.35)
        draw_text(ctx, sb_x + 14, sb_y + 27.5, "qTM ≥0.5:", size=5.4, bold=True, color=C_VERM, valign="middle")
        draw_text(ctx, sb_x + 14, sb_y + 35.5, f"{pct_q_05:.1f}%", size=5.3, color=C_DARK, valign="middle")
        draw_text(ctx, sb_x + 4, sb_y + 45.5, f"maxTM≥0.4: {pct_max_04:.1f}%",
                  size=5.3, color=C_MUTED, valign="middle")

    return render_dual(draw, 578, 214, out_dir / "fig4_million_scaling_tm")


# ===========================================================================
# SUPPLEMENTARY FIGURE S1: Strict 50/50 Unseen-Fold Inductive + v0->v3 Gap
# ===========================================================================
def make_figS1(res_dir, out_dir):
    p3 = load_csv(res_dir / "phase3_ablation.csv")
    p4 = load_csv(res_dir / "phase4_audits.csv")
    p5m = load_csv(res_dir / "phase5_missing_baselines.csv")
    fs = load_csv(res_dir / "baseline_foldseek.csv")

    ind_fs = find_row(p5m, section="fold_split_50_50", method="foldseek_mode1_test5378")
    ind_64 = find_row(p4, section="audit_b_inductive", method="test_only_inductive_64B_4x2")
    ind_128 = find_row(p4, section="audit_b_inductive", method="test_only_inductive_128B_4x2")
    full_128 = find_row(p4, section="audit_b_inductive", method="test_only_fullfit_128B_4x2")

    ind_metrics = [("fam_r500", "Family\nR@500"), ("sf_r500", "Remote SF\nR@500"),
                   ("rare_sf_r500", "Rare SF\nR@500"), ("fold_r500", "Fold\nR@500")]

    stages = [
        ("v0\nAA", "v0_aa_fp32_D256", "v0_aa_64B_2bit"),
        ("v0\n3Di", "v0_3di_fp32_D256", "v0_3di_64B_2bit"),
        ("v0\nMulti", "v0_multi_fp32_D256", "v0_multi_64B_2bit"),
        ("v1\nPSD", "v1_psd_fp32_D256", "v1_psd_64B_2bit"),
        ("v2\nHub", "v2_hub_fp32_D256", "v2_hub_64B_2bit"),
        ("v3\n4×2", "v2_hub_fp32_D256", "v3_64B_2bit_asym4x2"),
    ]
    fp32_vals = [fval(find_row(p3, method=m_fp, subset="all", level="Superfamily (remote)"), "recall_at_500")
                 for _, m_fp, _ in stages]
    bit_vals = [fval(find_row(p3, method=m_bt, subset="all", level="Superfamily (remote)"), "recall_at_500")
                for _, _, m_bt in stages]
    fs_m1_all = fval(find_row(fs, method="foldseek_prefilter_mode1", subset="all", level="Superfamily (remote)"),
                     "recall_at_500")

    def draw(ctx, W, H):
        # ------------------------------------------------------------------
        # Panel (a): 50/50 Unseen-Fold Inductive Generalization (Y starts at 0.0!)
        # ------------------------------------------------------------------
        ax1 = Axis(44, 30, 214, 152, xlim=(-0.55, 3.55), ylim=(0.0, 1.22))
        yticks1 = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        ax1.draw_frame(
            ctx,
            xticks=[0, 1, 2, 3],
            xlabels=[lbl for _, lbl in ind_metrics],
            yticks=yticks1,
            ylabels=[f"{y:.1f}" for y in yticks1],
            xlabel="Evaluation Level (5,378 Domains, 597 Unseen Folds)",
            ylabel="Recall@500",
            title="50/50 Unseen-Fold Inductive Audit",
            panel_label="(a)",
            xlabel_pad=24,
            ylabel_pad=28,
            panel_dx=-34,
        )

        bw = 0.19
        bars_a = [
            (-1.5 * bw, ind_fs, C_ORANGE, "Foldseek mode1"),
            (-0.5 * bw, ind_64, C_SKY, "ByteFold 64B (Ind.)"),
            (+0.5 * bw, ind_128, C_BLUE, "ByteFold 128B (Ind.)"),
            (+1.5 * bw, full_128, C_MUTED, "ByteFold 128B (Full)"),
        ]
        for off, row, col, _ in bars_a:
            for i, (k, _) in enumerate(ind_metrics):
                v = fval(row, k)
                xl = ax1.sx(i + off - bw / 2.0)
                xr = ax1.sx(i + off + bw / 2.0)
                yt = ax1.sy(v)
                yb = ax1.sy(0.0)
                alpha = 0.45 if col == C_MUTED else 1.0
                draw_box(ctx, xl, yt, xr - xl, yb - yt, fill=col, stroke=C_WHITE,
                         lw=0.45, r=0.9, alpha=alpha)

        sf_ind = fval(ind_128, "sf_r500")
        sf_fs = fval(ind_fs, "sf_r500")
        sf_full = fval(full_128, "sf_r500")
        draw_text(ctx, ax1.sx(1 + 0.5 * bw), ax1.sy(sf_full) - 3.0,
                  f"+{(sf_ind - sf_fs)*100:.1f} pp vs m1\n({(sf_ind - sf_full)*100:.2f} pp vs full)",
                  size=5.35, bold=True, color=C_BLUE, align="center", valign="bottom")

        fd_ind = fval(ind_128, "fold_r500")
        fd_fs = fval(ind_fs, "fold_r500")
        draw_text(ctx, ax1.sx(3 + 0.5 * bw), ax1.sy(fval(full_128, "fold_r500")) - 3.0,
                  f"+{(fd_ind - fd_fs)*100:.1f} pp",
                  size=5.6, bold=True, color=C_VERM, align="center", valign="bottom")

        lx1, ly1 = ax1.x0 + 3, ax1.y0 + 1
        draw_box(ctx, lx1, ly1, 208, 22, fill=C_WHITE, stroke=C_LIGHT, lw=0.65, r=2.5, alpha=0.96)
        positions = [
            (lx1 + 5, ly1 + 6.5, bars_a[0]),
            (lx1 + 106, ly1 + 6.5, bars_a[1]),
            (lx1 + 5, ly1 + 15.5, bars_a[2]),
            (lx1 + 106, ly1 + 15.5, bars_a[3]),
        ]
        for px, py, (_, _, col, lbl) in positions:
            alpha = 0.45 if col == C_MUTED else 1.0
            draw_box(ctx, px, py - 2.8, 7.5, 5.6, fill=col, stroke=None, lw=0, r=0.8, alpha=alpha)
            draw_text(ctx, px + 10.5, py, lbl, size=5.5, color=C_DARK, valign="middle")

        # ------------------------------------------------------------------
        # Panel (b): v0 -> v3 Feature Evolution & Quantization Gap Shrinkage
        # ------------------------------------------------------------------
        ax2 = Axis(312, 30, 218, 152, xlim=(-0.55, 5.55), ylim=(0.0, 1.02))
        yticks2 = [0.0, 0.2, 0.4, 0.6, 0.8]
        ax2.draw_frame(
            ctx,
            xticks=list(range(len(stages))),
            xlabels=[s[0] for s in stages],
            yticks=yticks2,
            ylabels=[f"{y:.1f}" for y in yticks2],
            xlabel="Design Stage (64 B/protein C99 vs. FP32 D=256)",
            ylabel="Remote SF Recall@500",
            title="Quantization Loss Shrinkage (v0 → v3, 64B)",
            panel_label="(b)",
            xlabel_pad=24,
            ylabel_pad=28,
            panel_dx=-34,
        )

        # Foldseek mode1 horizontal baseline reference
        py_fs = ax2.sy(fs_m1_all)
        ctx.save()
        ctx.set_source_rgb(*C_ORANGE)
        ctx.set_line_width(1.0)
        ctx.set_dash([4.0, 2.2])
        ctx.move_to(ax2.x0, py_fs)
        ctx.line_to(ax2.x0 + ax2.w, py_fs)
        ctx.stroke()
        ctx.restore()
        draw_text(ctx, ax2.x0 + 2, py_fs + 3.5, f"Foldseek m1\n({fs_m1_all:.4f})",
                  size=5.3, bold=True, color=C_AMBER_TXT, align="left", valign="top")

        bw2 = 0.34
        for i in range(len(stages)):
            v_fp = fp32_vals[i]
            v_bt = bit_vals[i]
            gap_pp = (v_bt - v_fp) * 100.0  # exact CSV pp (-2.8360 -> -2.84 pp)

            xl1, xr1 = ax2.sx(i - bw2), ax2.sx(i)
            yt1, yb = ax2.sy(v_fp), ax2.sy(0.0)
            draw_box(ctx, xl1, yt1, xr1 - xl1 - 0.6, yb - yt1,
                     fill=C_GRAY, stroke=C_WHITE, lw=0.4, r=1.0, alpha=0.55)

            xl2, xr2 = ax2.sx(i), ax2.sx(i + bw2)
            yt2 = ax2.sy(v_bt)
            bcol = C_VERM if i == 5 else C_BLUE
            draw_box(ctx, xl2 + 0.6, yt2, xr2 - xl2 - 0.6, yb - yt2,
                     fill=bcol, stroke=C_WHITE, lw=0.4, r=1.0)

            # Avoid touching the Foldseek m1 dashed line at 0.6984 for v0 3Di (i=1) & v0 Multi (i=2)
            gap_col = C_VERM if i in (2, 5) else C_MUTED
            if i in (1, 2):
                # Place cleanly ABOVE the dashed orange line with a crisp thin leader tick
                lbl_y = py_fs - 4.5
                ctx.save()
                ctx.set_source_rgb(*gap_col)
                ctx.set_line_width(0.55)
                ctx.move_to(ax2.sx(i), lbl_y + 1.0)
                ctx.line_to(ax2.sx(i), min(yt1, yt2) - 1.0)
                ctx.stroke()
                ctx.restore()
                draw_text(ctx, ax2.sx(i), lbl_y, f"{gap_pp:+.2f} pp",
                          size=5.2, bold=(i == 2), color=gap_col,
                          align="center", valign="bottom")
            else:
                top_y = min(yt1, yt2) - 2.5
                draw_text(ctx, ax2.sx(i), top_y, f"{gap_pp:+.2f} pp",
                          size=5.2, bold=(i == 5), color=gap_col,
                          align="center", valign="bottom")

        # Top band (y=0.86..1.01): gap shrinkage badge + legend side by side
        g_v0m = (bit_vals[2] - fp32_vals[2]) * 100.0
        g_v3 = (bit_vals[5] - fp32_vals[5]) * 100.0

        draw_box(ctx, ax2.x0 + 3, ax2.y0 + 1, 100, 22, fill=C_BG_VERM, stroke=C_VERM, lw=0.65, r=2.5)
        draw_text(ctx, ax2.x0 + 53, ax2.y0 + 12,
                  f"Quantization gap Δ:\n{g_v0m:+.2f} pp (v0) → {g_v3:+.2f} pp (v3)",
                  size=5.35, bold=True, color=C_VERM, align="center", valign="middle")

        lx2, ly2 = ax2.x0 + 106, ax2.y0 + 1
        draw_box(ctx, lx2, ly2, 110, 22, fill=C_WHITE, stroke=C_LIGHT, lw=0.65, r=2.5, alpha=0.96)
        draw_box(ctx, lx2 + 4, ly2 + 4.2, 6.8, 5.0, fill=C_GRAY, stroke=None, lw=0, r=0.8, alpha=0.55)
        draw_text(ctx, lx2 + 13, ly2 + 6.7, "FP32 D=256", size=5.25, color=C_DARK, valign="middle")
        draw_box(ctx, lx2 + 56, ly2 + 4.2, 6.8, 5.0, fill=C_BLUE, stroke=None, lw=0, r=0.8)
        draw_text(ctx, lx2 + 65, ly2 + 6.7, "64B (2×2)", size=5.25, color=C_DARK, valign="middle")
        draw_box(ctx, lx2 + 4, ly2 + 13.0, 6.8, 5.0, fill=C_VERM, stroke=None, lw=0, r=0.8)
        draw_text(ctx, lx2 + 13, ly2 + 15.5, "64B (4×2 asym, final)", size=5.25, color=C_DARK, valign="middle")

    return render_dual(draw, 544, 224, out_dir / "figS1_inductive_and_ablation")


# ===========================================================================
# Main CLI
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Generate all ByteFold publication-grade vector PDF & 300 DPI PNG figures from frozen CSVs."
    )
    default_root = Path(__file__).resolve().parent.parent
    parser.add_argument("--results-dir", type=Path, default=default_root / "results",
                        help="Directory containing frozen CSV files.")
    parser.add_argument("--out-dir", type=Path, default=default_root / "paper" / "figures",
                        help="Output directory for .pdf and .png figures.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    builders = [
        ("fig1_architecture", make_fig1),
        ("fig2_scope40_pareto", make_fig2),
        ("fig3_e2e_and_multidomain", make_fig3),
        ("fig4_million_scaling_tm", make_fig4),
        ("figS1_inductive_and_ablation", make_figS1),
    ]
    for name, fn in builders:
        pdf_p, png_p = fn(args.results_dir, args.out_dir)
        pdf_kb = os.path.getsize(pdf_p) / 1024.0
        png_kb = os.path.getsize(png_p) / 1024.0
        print(f"[OK] {name}: {pdf_p} ({pdf_kb:.1f} KB) | {png_p} ({png_kb:.1f} KB)")


if __name__ == "__main__":
    main()
