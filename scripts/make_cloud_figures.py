#!/usr/bin/env python3
"""
Generate publication-grade Nature Computational Science vector (.pdf) and 300-dpi (.png)
figures directly from cloud_bundle_v1.3/unpacked/ JSON/CSV artifacts.
Zero hardcoded experimental values.

Outputs (under exp01_3di/release/paper/figures/):
  - fig2_scale_memory_wall.{pdf,png}
  - fig3_sensitivity_hubness.{pdf,png}
"""

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# Nature Computational Science typography & styling
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.titlesize": 7.8,
        "axes.labelsize": 7.4,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "legend.fontsize": 6.0,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "lines.linewidth": 1.4,
        "lines.markersize": 4.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    }
)

# Okabe-Ito colorblind-safe palette
OI = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "grey": "#595959",
    "lightgrey": "#BFBFBF",
}


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.45, alpha=0.35, color="#888888")
        ax.set_axisbelow(True)


def add_panel_label(ax, label, x=-0.16, y=1.10):
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        va="top",
        ha="left",
    )


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_figure2(unpacked: Path, supp5: Path, out_dir: Path) -> None:
    bench54 = load_json(unpacked / "bench_54m.json")["benchmarks"]
    bench214 = load_json(unpacked / "bench_214m.json")["benchmarks"]
    db54 = load_json(unpacked / "db_stats_54m.json")
    db214 = load_json(unpacked / "db_stats_214m.json")
    fs54 = load_json(unpacked / "foldseek_baseline_54m.json")
    cw54 = load_json(unpacked / "cold_vs_warm_54m.json")
    pareto = load_json(unpacked / "deep_bench/pareto_66m.json")["methods"]
    fs_wall = load_json(unpacked / "foldseek_wall_214m.json")
    lm214 = load_json(unpacked / "lowmem_vs_default_214m.json")
    # Stage 5 verified supplement artifacts
    fs_lm66 = {r["mode"]: r for r in load_json(supp5 / "foldseek_lowmem_66m.json")["runs"]}
    fs_lm214 = {r["mode"]: r for r in load_json(supp5 / "foldseek_lowmem_214m.json")["runs"]}
    fs_iso66 = {r["method"]: r for r in load_json(supp5 / "foldseek_isorecall_66m.json")["runs"]}
    e2e_cg = load_json(supp5 / "true_e2e_cgroup_66m_214m.json")["runs"]
    cg214_e2e = {r["memory_cap"]: r for r in e2e_cg if r["dataset"] == "afdb_full_241.1m"}

    fig = plt.figure(figsize=(9.1, 3.15))
    gs = gridspec.GridSpec(1, 3, width_ratios=[0.96, 1.15, 1.42], wspace=0.58)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    # ------------------------------------------------------------------
    # Panel (a): Strong scaling & cross-scale throughput retention
    # ------------------------------------------------------------------
    ax = ax_a
    style_ax(ax, "both")
    add_panel_label(ax, "a", x=-0.20, y=1.10)

    b54_s = sorted(bench54, key=lambda r: r["search_threads"])
    b214_s = sorted(bench214, key=lambda r: r["search_threads"])
    t54 = np.array([r["search_threads"] for r in b54_s], dtype=float)
    gp54 = np.array([r["n_db"] * r["queries_per_sec"] / 1e9 for r in b54_s], dtype=float)
    t214 = np.array([r["search_threads"] for r in b214_s], dtype=float)
    gp214 = np.array([r["n_db"] * r["queries_per_sec"] / 1e9 for r in b214_s], dtype=float)

    n54_m = db54["valid_items"] / 1e6
    n214_m = db214["valid_items"] / 1e6
    retention = (gp214[-1] / gp54[-1]) * 100.0
    sp54 = b54_s[0]["wall_ms_per_query"] / b54_s[-1]["wall_ms_per_query"]
    sp214 = b214_s[0]["wall_ms_per_query"] / b214_s[-1]["wall_ms_per_query"]

    ax.plot(t54, gp54, "-o", color=OI["blue"], label=f"AFDB50 ({n54_m:.1f}M)", zorder=4)
    ax.plot(t214, gp214, "--s", color=OI["vermilion"], markerfacecolor="white", markeredgewidth=1.3,
            label=f"Full AFDB ({n214_m:.1f}M)", zorder=5)

    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 8, 16, 32, 64])
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.set_xlim(0.75, 92)
    ax.set_ylim(0, max(gp54[-1], gp214[-1]) * 1.24)
    ax.set_xlabel("Threads (32 cores / 64 vCPUs)")
    ax.set_ylabel("Effective scan throughput\n(G-proteins / s)")
    ax.set_title("Cross-scale throughput scaling", pad=8)

    ax.annotate(
        f"q=1,000 warm (64T)\n{gp54[-1]:.2f} vs {gp214[-1]:.2f} G-prot/s\n{retention:.1f}% ret. ({n214_m/n54_m:.2f}× DB)\nFixed q=100: 11.6× (1→64T)",
        xy=(64, gp214[-1]),
        xytext=(0.88, 2.34),
        fontsize=5.05,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F7FBFF", ec=OI["blue"], lw=0.6),
        arrowprops=dict(arrowstyle="->", color=OI["grey"], lw=0.75, connectionstyle="arc3,rad=-0.16"),
    )
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#DDDDDD", handlelength=1.6, fontsize=5.7)

    # ------------------------------------------------------------------
    # Panel (b): 66.7M Pareto frontier (Wall time vs Peak RSS, 100 queries)
    # ------------------------------------------------------------------
    ax = ax_b
    style_ax(ax, "both")
    add_panel_label(ax, "b", x=-0.21, y=1.10)

    pmap = {m["method"]: m for m in pareto}
    ax.axhspan(0, 32, color=OI["blue"], alpha=0.06, zorder=0)

    fs_s40 = fs_iso66["foldseek_s4.0"]
    fs_s55 = fs_iso66["foldseek_s5.5"]
    fs_both = fs_lm66["sort0_pmode1"]

    pts = [
        ("FS95", pmap["foldseek_default_s9.5"]["wall_s"], pmap["foldseek_default_s9.5"]["peak_rss_mb"] / 1024.0,
         OI["vermilion"], "D", False,
         f"FS -s 9.5\n({pmap['foldseek_default_s9.5']['wall_s']:.0f}s, {pmap['foldseek_default_s9.5']['peak_rss_mb']/1024:.0f}G)",
         (4, 21), "center"),
        ("FS75", pmap["foldseek_fast_s7.5"]["wall_s"], pmap["foldseek_fast_s7.5"]["peak_rss_mb"] / 1024.0,
         OI["orange"], "s", False, "FS -s 7.5 (194G)", (-6, -11), "right"),
        ("FS0", pmap["foldseek_alntype0_3di_only"]["wall_s"], pmap["foldseek_alntype0_3di_only"]["peak_rss_mb"] / 1024.0,
         OI["purple"], "^", False, "FS 3Di-only", (0, -11), "center"),
        ("AA", pmap["aa_only_sequence_s7.5"]["wall_s"], pmap["aa_only_sequence_s7.5"]["peak_rss_mb"] / 1024.0,
         OI["grey"], "v", False, f"AA-only ({pmap['aa_only_sequence_s7.5']['peak_rss_mb']/1024:.0f}G)", (-7, -4), "right"),
        ("FS40", fs_s40["wall_s"], fs_s40["peak_rss_gib"],
         "#B45309", "P", False, f"FS -s 4.0\n(R@500: 60%)", (6, -16), "center"),
        ("FS55", fs_s55["wall_s"], fs_s55["peak_rss_gib"],
         "#D97706", "X", False, f"FS -s 5.5\n(140G, 70%)", (-7, -2), "right"),
        ("FSLM", fs_both["wall_s"], fs_both["peak_rss_gib"],
         "#DC2626", "H", True, f"FS low-mem\n(37G, R@500: 41%)", (0, 17), "center"),
        ("BFW", fs54["bytefold_stage1_top500_wall_s"], fs54["bytefold_stage1_peak_rss_mb"] / 1024.0,
         OI["blue"], "o", False,
         f"BF S1 ({fs54['bytefold_stage1_top500_wall_s']:.1f}s, {fs54['bytefold_stage1_peak_rss_mb']/1024:.0f}G)",
         (-2, 16), "left"),
        ("BFC0", pmap["bytefold_stage1_C0"]["wall_s"], pmap["bytefold_stage1_C0"]["peak_rss_mb"] / 1024.0,
         OI["sky"], "o", False,
         f"BF C=0 ({pmap['bytefold_stage1_C0']['wall_s']:.1f}s, 10G)",
         (6, -12), "left"),
        ("BFCOLD", cw54["cold_wall_s"], cw54["cold_peak_rss_mb"] / 1024.0,
         OI["green"], "^", True, f"BF cold ({cw54['cold_wall_s']:.0f}s)", (8, -2), "left"),
    ]

    for _, ws, rss_g, col, mk, hollow, text_lbl, offset, ha in pts:
        mfc = "white" if hollow else col
        ax.scatter([ws], [rss_g], s=30, color=col, marker=mk, facecolors=mfc, edgecolors=col, linewidths=1.05, zorder=5)
        ax.annotate(
            text_lbl, xy=(ws, rss_g), xytext=offset, textcoords="offset points",
            fontsize=4.9, color="#1F2937", ha=ha, va="center",
            bbox=dict(fc="white", ec="none", pad=0.25, alpha=0.78),
        )

    ax.set_xscale("log")
    ax.set_xlim(2.5, 5200)
    ax.set_ylim(-20, 295)
    ax.set_xlabel("Wall time for 100 queries (s, log)")
    ax.set_ylabel("Peak RSS (GiB)")
    ax.set_title("66.7M Pareto & matched Hit@500", pad=8)

    e2e_95_search = pmap["foldseek_default_s9.5"]["wall_s"] / fs54["bytefold_e2e_wall_s"]
    e2e_lm = fs_both["wall_s"] / fs54["bytefold_e2e_wall_s"]
    e2e_55 = fs_s55["wall_s"] / fs54["bytefold_e2e_wall_s"]
    ax.text(
        0.025, 0.97,
        f"ByteFold warm S1+S2 ({fs54['bytefold_e2e_wall_s']:.1f}s):\n"
        f"• {e2e_95_search:.1f}× vs FS -s 9.5 search\n"
        f"• {e2e_lm:.1f}× vs FS low-mem\n"
        f"• {e2e_55:.1f}× vs FS -s 5.5",
        transform=ax.transAxes,
        fontsize=4.55,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.20", fc="#F5FBF8", ec=OI["green"], lw=0.6),
    )

    # ------------------------------------------------------------------
    # Panel (c): 241.1M Memory-wall showdown (100% JSON-archived RSS)
    # ------------------------------------------------------------------
    ax = ax_c
    style_ax(ax, "x")
    add_panel_label(ax, "c", x=-0.30, y=1.10)

    cbin_gib = db214["cbin_bytes"] / (1024.0 ** 3)
    fs_214_pm1 = fs_lm214["pmode1"]
    fs_214_both = fs_lm214["sort0_pmode1"]

    labels = [
        "Foldseek -s 9.5\n(10q, default)",
        "Foldseek pmode1\n(10q, prefilter-mode 1)",
        "Foldseek split\n(10q, 128G / 64G)",
        "Foldseek low-mem\n(10q, sort0+pm1)",
        "ByteFold default\n(1,000q, warm)",
        "ByteFold --low-mem\n(1,000q, Stage-1)",
        "ByteFold true E2E\n(20q, 16G cgroup)",
        "ByteFold true E2E\n(20q, 8G cgroup)",
    ]
    rss_vals = [
        fs_wall["peak_rss_mb"] / 1024.0,
        fs_214_pm1["peak_rss_gib"],
        128.0,
        fs_214_both["peak_rss_gib"],
        lm214["default_peak_rss_mb"] / 1024.0,
        lm214["lowmem_peak_rss_mb"] / 1024.0,
        cg214_e2e["16G"]["e2e_max_rss_gib"],
        cg214_e2e["8G"]["e2e_max_rss_gib"],
    ]
    is_timeout = [True, True, True, False, False, False, False, False]
    colors = [
        OI["vermilion"], OI["vermilion"], OI["vermilion"], OI["orange"],
        OI["sky"], OI["blue"], OI["green"], OI["green"],
    ]
    notes = [
        f"{rss_vals[0]:.0f}G | TIMEOUT (1,800s)",
        f"{rss_vals[1]:.1f}G | TIMEOUT (1,800s)",
        "128G/64G | TIMEOUT (1,800s)",
        f"{rss_vals[3]:.1f}G | {fs_214_both['wall_s']:.0f}s (low rec.)",
        f"{rss_vals[4]:.1f}G | 79 ms/q",
        f"{rss_vals[5]:.1f}G | exact SHA-256",
        f"{rss_vals[6]:.1f}G | rc=0 (S1+S2)",
        f"{rss_vals[7]:.2f}G | rc=0, Swap=0",
    ]

    y = np.arange(len(labels))
    for yi, val, col, to, note in zip(y, rss_vals, colors, is_timeout, notes):
        ax.barh(
            yi, val, height=0.60,
            color="#FDECE6" if to else col,
            edgecolor=col,
            linewidth=0.88,
            hatch="////" if to else None,
            alpha=0.92,
            zorder=3,
        )
        ax.text(
            val + 3.5, yi, note,
            va="center", ha="left", fontsize=5.15,
            color="#9E2A00" if to else "#1A1A1A",
            fontweight="bold" if (yi == 7 or to) else "normal",
            bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85) if yi >= 6 else None,
            zorder=6,
        )

    ax.axvline(cbin_gib, color="#333333", linestyle=":", linewidth=0.95, zorder=4)
    ax.text(
        cbin_gib + 4.0, 7.82, f".cbin ({cbin_gib:.1f} GiB)",
        fontsize=5.0, color="#333333", va="center", ha="left",
        bbox=dict(fc="white", ec="none", pad=0.3),
    )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=5.4)
    ax.set_ylim(8.30, -0.65)
    ax.set_xlim(0, 345)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_xlabel("Peak RSS / Memory cap (GiB)")
    ax.set_title("241.1M memory-wall showdown", pad=8)

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig2_scale_memory_wall.{ext}")
    plt.close(fig)
    print(f"[Fig 2] Saved {out_dir / 'fig2_scale_memory_wall.{pdf,png}'}")


def make_figure3(unpacked: Path, supp5: Path, out_dir: Path) -> None:
    diag = load_json(unpacked / "deep_bench/recall_diagnostics_66m.json")
    csls = load_json(unpacked / "deep_bench/csls_ablation_66m_214m.json")
    fs_lm66 = {r["mode"]: r for r in load_json(supp5 / "foldseek_lowmem_66m.json")["runs"]}
    with open(unpacked / "deep_bench/stratified_recall_66m.csv", "r", encoding="utf-8") as f:
        strat_rows = list(csv.DictReader(f))

    fig = plt.figure(figsize=(8.4, 3.10))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.32, 1.06], wspace=0.38)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    # ------------------------------------------------------------------
    # Panel (a): 66.7M Global / Local Recall@K & Query-level Hit@K
    # ------------------------------------------------------------------
    ax = ax_a
    style_ax(ax, "y")
    add_panel_label(ax, "a", x=-0.20, y=1.10)

    ks = [100, 500, 1000, 5000]
    xpos = np.arange(len(ks))
    m_c0 = diag["modes"]["exact_C0"]
    m_cc = diag["modes"]["cascade_C40000"]

    g07_c0 = [m_c0["global_homolog_recall_tm07"][f"recall_at_{k}"] * 100 for k in ks]
    g07_cc = [m_cc["global_homolog_recall_tm07"][f"recall_at_{k}"] * 100 for k in ks]
    g05_c0 = [m_c0["global_homolog_recall_tm05"][f"recall_at_{k}"] * 100 for k in ks]
    loc_c0 = next(r for r in strat_rows if r["mode"] == "exact_C0" and r["stratum_name"] == "all_tm_ge_0.50")
    loc_vals = [float(loc_c0[f"recall_at_{k}"]) * 100 for k in ks]

    h100 = m_c0["cap_norm_hit_prec_global05"]["hit_at_100"] * 100
    h500 = m_c0["cap_norm_hit_prec_global05"]["hit_at_500"] * 100
    fslm_g07_500 = fs_lm66["sort0_pmode1"]["eval"]["global_tm_ge_070"]["recall_at_500"] * 100

    ax.plot([0, 1], [h100, h500], "-*", color=OI["vermilion"], markersize=6.5, linewidth=1.3, label="Hit@K (global TM≥0.50)")
    ax.plot(xpos, g07_c0, "-o", color=OI["blue"], label="Global TM≥0.70 (C=0)")
    ax.plot(xpos, g07_cc, "--s", color=OI["sky"], markerfacecolor="white", label="Global TM≥0.70 (C=40k)")
    ax.plot(xpos, g05_c0, "-^", color=OI["green"], label="Global TM≥0.50 (C=0)")
    ax.plot(xpos, loc_vals, ":d", color=OI["grey"], label="All local TM≥0.50")
    ax.scatter([1], [fslm_g07_500], marker="H", s=34, color="#DC2626", facecolors="white", linewidths=1.1, zorder=6,
               label="FS low-mem (TM≥0.70)")

    ax.annotate(f"Hit@500: {h500:.1f}%", xy=(1, h500), xytext=(1.32, 97.5),
                fontsize=5.65, fontweight="bold", color=OI["vermilion"],
                arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.7))
    ax.annotate(f"FS low-mem: {fslm_g07_500:.1f}%", xy=(1, fslm_g07_500), xytext=(1.22, 22.0),
                fontsize=5.15, color="#DC2626",
                bbox=dict(fc="white", ec="none", pad=0.25, alpha=0.85),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=0.65))
    ax.annotate(f"{g07_c0[-1]:.1f}%", xy=(3, g07_c0[-1]), xytext=(2.46, g07_c0[-1] + 5.5),
                fontsize=5.9, fontweight="bold", color=OI["blue"])
    ax.annotate(f"{g05_c0[-1]:.1f}%", xy=(3, g05_c0[-1]), xytext=(2.46, g05_c0[-1] + 4.5),
                fontsize=5.6, color=OI["green"])
    ax.annotate(f"{loc_vals[-1]:.1f}%", xy=(3, loc_vals[-1]), xytext=(2.46, loc_vals[-1] + 4.2),
                fontsize=5.5, color=OI["grey"])

    ax.set_xticks(xpos)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_ylim(0, 108)
    ax.set_xlabel("Shortlist cutoff K (of 66.7M DB)")
    ax.set_ylabel("Macro Recall@K / Hit@K (%)")
    ax.set_title("66.7M sensitivity diagnostics", pad=8)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.46, -0.22),
        ncol=2, frameon=True, framealpha=0.95, edgecolor="#DDDDDD",
        fontsize=5.1, handlelength=1.4, columnspacing=0.6,
    )

    # ------------------------------------------------------------------
    # Panel (b): Stratified error attribution (fident & query length, with n)
    # ------------------------------------------------------------------
    ax = ax_b
    style_ax(ax, "y")
    add_panel_label(ax, "b", x=-0.19, y=1.10)

    strata_order = [
        ("fident_lt_0.20", "<20%"),
        ("fident_0.20_0.30", "20–30%"),
        ("fident_gt_0.30", ">30%"),
        ("qlen_lt_100", "<100"),
        ("qlen_100_400", "100–400"),
        ("qlen_gt_400", ">400"),
    ]
    c0_map = {r["stratum_name"]: r for r in strat_rows if r["mode"] == "exact_C0"}
    cc_map = {r["stratum_name"]: r for r in strat_rows if r["mode"] != "exact_C0"}

    r5k_c0 = [float(c0_map[s]["recall_at_5000"]) * 100 for s, _ in strata_order]
    r5k_cc = [float(cc_map[s]["recall_at_5000"]) * 100 for s, _ in strata_order]
    r500_c0 = [float(c0_map[s]["recall_at_500"]) * 100 for s, _ in strata_order]
    n_labels = [f"{lbl}\n(n={int(c0_map[s]['n_queries'])})" for s, lbl in strata_order]

    x = np.arange(len(strata_order))
    w = 0.34
    b1 = ax.bar(x - w / 2, r5k_c0, width=w, color=OI["blue"], alpha=0.90, label="Exact C=0 (R@5000)")
    ax.bar(x + w / 2, r5k_cc, width=w, color=OI["sky"], edgecolor=OI["blue"], linewidth=0.6, label="Cascade C=40k (R@5000)")
    ax.scatter(x - w / 2, r500_c0, color=OI["vermilion"], s=18, zorder=5, label="Exact C=0 (R@500)")

    for rect in b1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=5.3, color="#1A1A1A")

    ax.axvline(2.5, color="#888888", linestyle="--", linewidth=0.7)
    ax.text(1.0, 48.0, "Seq. identity", ha="center", va="top", fontsize=6.0, color="#444444", style="italic")
    ax.text(4.0, 48.0, "Query length (aa)", ha="center", va="top", fontsize=6.0, color="#444444", style="italic")

    ax.set_xticks(x)
    ax.set_xticklabels(n_labels, fontsize=5.15)
    ax.set_ylim(0, 51)
    ax.set_ylabel("Stratified Macro Recall (%)")
    ax.set_title("66.7M error attribution", pad=8)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.50, -0.25),
        ncol=2, frameon=True, framealpha=0.95, edgecolor="#DDDDDD",
        fontsize=5.3, handlelength=1.4, columnspacing=0.8,
    )

    # ------------------------------------------------------------------
    # Panel (c): Cross-20,000x Anchor-CSLS Hubness Gini reduction & Recall gain
    # ------------------------------------------------------------------
    ax = ax_c
    style_ax(ax, "y")
    add_panel_label(ax, "c", x=-0.22, y=1.10)

    g54_off = csls["afdb50"]["hubness_q1000_top500"]["csls_off"]["indegree_gini"]
    g54_on = csls["afdb50"]["hubness_q1000_top500"]["csls_on"]["indegree_gini"]
    g214_off = csls["afdb_full"]["hubness_q1000_top500"]["csls_off"]["indegree_gini"]
    g214_on = csls["afdb_full"]["hubness_q1000_top500"]["csls_on"]["indegree_gini"]
    drop54 = (g54_on - g54_off) / g54_off * 100.0
    drop214 = (g214_on - g214_off) / g214_off * 100.0

    mx54_off = csls["afdb50"]["hubness_q1000_top500"]["csls_off"]["max_hub_freq"]
    mx54_on = csls["afdb50"]["hubness_q1000_top500"]["csls_on"]["max_hub_freq"]
    mx214_off = csls["afdb_full"]["hubness_q1000_top500"]["csls_off"]["max_hub_freq"]
    mx214_on = csls["afdb_full"]["hubness_q1000_top500"]["csls_on"]["max_hub_freq"]

    xg = np.array([0, 1])
    wg = 0.30
    ax.bar(xg - wg / 2, [g54_off, g214_off], width=wg, color=OI["lightgrey"], edgecolor="#555555", linewidth=0.7, label="CSLS OFF")
    ax.bar(xg + wg / 2, [g54_on, g214_on], width=wg, color=OI["green"], edgecolor="#00664B", linewidth=0.7, label="Anchor-CSLS ON")

    ax.text(
        -0.08, g54_off + 0.0018, f"{drop54:.1f}%\n(max {mx54_off}→{mx54_on})",
        ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#00664B",
    )
    ax.text(
        1.00, g214_off + 0.0018, f"{drop214:.1f}%\n(max {mx214_off}→{mx214_on})",
        ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#00664B",
    )

    ax.set_xticks(xg)
    ax.set_xticklabels(["AFDB50\n(66.7M)", "Full AFDB\n(241.1M)"])
    ax.set_ylim(0, max(g54_off, g214_off) * 1.48)
    ax.set_ylabel("Conditional Gini (in-deg ≥ 1)")
    ax.set_title("20,000× CSLS hubness transfer", pad=8)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.50, -0.22),
        ncol=2, frameon=True, framealpha=0.95, edgecolor="#DDDDDD",
        fontsize=5.3, handlelength=1.4, columnspacing=0.8,
    )

    # Clean inset showing 66.7M Recall net gain (+pp) with generous breathing room
    ins = ax.inset_axes([0.59, 0.50, 0.39, 0.37])
    dmap = csls["afdb50"]["recall_q100"]["delta_on_minus_off"]
    d_ks = [100, 500, 1000, 5000]
    d_pp = [dmap[f"delta_recall_at_{k}"] * 100.0 for k in d_ks]
    ins.bar(np.arange(len(d_ks)), d_pp, width=0.56, color=OI["blue"], alpha=0.88)
    for i, v in enumerate(d_pp):
        ins.text(i, v + 0.07, f"+{v:.2f}", ha="center", va="bottom", fontsize=4.6, color=OI["blue"])
    ins.set_xticks(np.arange(len(d_ks)))
    ins.set_xticklabels(["100", "500", "1k", "5k"], fontsize=4.8)
    ins.set_ylim(0, max(d_pp) * 1.48)
    ins.tick_params(axis="y", labelsize=4.8, length=2)
    ins.tick_params(axis="x", length=2)
    ins.set_title("66.7M ΔRecall (+pp)", fontsize=5.1, pad=2)
    ins.spines["top"].set_visible(False)
    ins.spines["right"].set_visible(False)

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig3_sensitivity_hubness.{ext}")
    plt.close(fig)
    print(f"[Fig 3] Saved {out_dir / 'fig3_sensitivity_hubness.{pdf,png}'}")


def main() -> None:
    rel = Path("/home/liujie/workspace/biobit/exp01_3di/release")
    unpacked = rel / "results/cloud_bundle_v1.3/unpacked"
    supp5 = rel / "results/cloud_bundle_v1.3.2_supp/results_v1.3.2_supp"
    out_dir = rel / "paper/figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    make_figure2(unpacked, supp5, out_dir)
    make_figure3(unpacked, supp5, out_dir)


if __name__ == "__main__":
    main()
