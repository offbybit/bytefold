#!/usr/bin/env python3
"""
Auto-generate Supplementary Tables 2, 3, and 4 in publication-ready LaTeX booktabs
format directly from verified cloud_bundle_v1.3/unpacked/ JSON and CSV files.

Outputs:
  - paper/tables/supplementary_table_2_scaling.tex
  - paper/tables/supplementary_table_3_pareto_memwall.tex
  - paper/tables/supplementary_table_4_recall_csls.tex
"""

import csv
import json
from pathlib import Path

ROOT = Path("/home/liujie/workspace/biobit/exp01_3di/release")
UNPACK = ROOT / "results/cloud_bundle_v1.3/unpacked"
OUT_DIR = ROOT / "paper/tables"


def load_json(rel: str):
    return json.loads((UNPACK / rel).read_text(encoding="utf-8"))


def load_csv(rel: str):
    with open(UNPACK / rel, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mib_to_gib(mb: float) -> float:
    return mb / 1024.0


def build_table_2():
    """Supplementary Table 2: Index build, multicore scaling, cold/warm, --low-mem, and SCOPe40 cross-scale repeats."""
    db54 = load_json("db_stats_54m.json")
    db214 = load_json("db_stats_214m.json")
    b54 = load_csv("bench_54m.csv")
    b214 = load_csv("bench_214m.csv")
    cw54 = load_json("cold_vs_warm_54m.json")
    cw214 = load_json("cold_vs_warm_214m.json")
    lm214 = load_json("lowmem_vs_default_214m.json")
    sc = load_json("deep_bench/scope40_cross_scale.json")

    lines = [
        "% Supplementary Table 2: Build, Strong Scaling, Cold/Warm Cache, --low-mem, and SCOPe40 Cross-Scale Repeats",
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{\textbf{Full index construction, multicore strong scaling, cold- versus warm-cache latency, \texttt{--low-mem} parity, and unified SCOPe40 cross-scale repeats across AFDB50 (66.7M) and full AFDB (241.1M).} All measurements were collected on a single 64-core Intel Xeon 6982P-C host (495 GiB RAM; NVMe sequential read probe $189.75\text{ MiB s}^{-1}$ / $199.0\text{ MB s}^{-1}$). Index build times report total \texttt{/usr/bin/time -v} process wall time (matching \texttt{db\_stats\_*.json}, including final flush and teardown). Throughput is computed as $N_{\mathrm{db}} \times N_q / t_{\mathrm{wall}}$ in G-proteins$\cdot$s$^{-1}$.}",
        r"\label{tab:supp_scaling}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{@{}llrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Dataset ($N$)} & \textbf{Benchmark Mode} & \textbf{Threads} & \textbf{$N_q$} & \textbf{Wall (s)} & \textbf{ms/query} & \textbf{G-prot/s} & \textbf{Peak RSS (GiB)} & \textbf{Notes / Parity} \\",
        r"\midrule",
        # Index builds
        (f"AFDB50 (66.7M) & Index build (\\texttt{{.cbin}} v2) & 64 & --- & "
         f"{db54['build_wall_s']:.2f} & --- & --- & {mib_to_gib(db54['build_peak_rss_mb']):.2f} & "
         f"10.19 GiB, 164.0 B/item, 0\\% skip \\\\"),
        (f"AFDB (241.1M) & Index build (\\texttt{{.cbin}} v2) & 64 & --- & "
         f"{db214['build_wall_s']:.2f} & --- & --- & {mib_to_gib(db214['build_peak_rss_mb']):.2f} & "
         f"36.82 GiB, 164.0 B/item, 0\\% skip \\\\"),
        r"\midrule",
    ]

    # Strong scaling 66.7M
    t1_54 = float(b54[0]["wall_ms_per_query"])
    for row in b54:
        t = int(row["search_threads"])
        nq = int(row["n_queries"])
        w = float(row["search_wall_s"])
        msq = float(row["wall_ms_per_query"])
        gp = (66725340.0 * nq / w) / 1e9
        rss = mib_to_gib(float(row["search_peak_rss_mb"]))
        sp = t1_54 / msq
        lines.append(
            f"AFDB50 (66.7M) & Warm search ($C=40\\text{{k}}, K=500$) & {t} & {nq} & "
            f"{w:.2f} & {msq:.2f} & {gp:.2f} & {rss:.2f} & {sp:.1f}$\\times$ vs $t=1$ \\\\"
        )
    lines.append(r"\midrule")

    # Strong scaling 241.1M
    t1_214 = float(b214[0]["wall_ms_per_query"])
    for row in b214:
        t = int(row["search_threads"])
        nq = int(row["n_queries"])
        w = float(row["search_wall_s"])
        msq = float(row["wall_ms_per_query"])
        gp = (241070489.0 * nq / w) / 1e9
        rss = mib_to_gib(float(row["search_peak_rss_mb"]))
        sp = t1_214 / msq
        lines.append(
            f"AFDB (241.1M) & Warm search ($C=40\\text{{k}}, K=500$) & {t} & {nq} & "
            f"{w:.2f} & {msq:.2f} & {gp:.2f} & {rss:.2f} & {sp:.1f}$\\times$ vs $t=1$ \\\\"
        )
    lines.append(r"\midrule")

    # Cold vs warm & --low-mem
    lines.extend([
        (f"AFDB50 (66.7M) & Cold-cache search (dropped) & 64 & 100 & "
         f"{cw54['cold_wall_s']:.2f} & {cw54['cold_wall_s']*10:.1f} & {66725340*100/cw54['cold_wall_s']/1e9:.2f} & "
         f"{mib_to_gib(cw54['cold_peak_rss_mb']):.2f} & {cw54['cold_major_faults']:,} major faults \\\\"),
        (f"AFDB50 (66.7M) & Warm-cache search (same q100) & 64 & 100 & "
         f"{cw54['warm_wall_s']:.2f} & {cw54['warm_wall_s']*10:.1f} & {66725340*100/cw54['warm_wall_s']/1e9:.2f} & "
         f"{mib_to_gib(cw54['warm_peak_rss_mb']):.2f} & 0 major faults \\\\"),
        (f"AFDB (241.1M) & Cold-cache search (dropped) & 64 & 100 & "
         f"{cw214['cold_wall_s']:.2f} & {cw214['cold_wall_s']*10:.1f} & {241070489*100/cw214['cold_wall_s']/1e9:.2f} & "
         f"{mib_to_gib(cw214['cold_peak_rss_mb']):.2f} & {cw214['cold_major_faults']:,} major faults \\\\"),
        (f"AFDB (241.1M) & Warm-cache search (same q100) & 64 & 100 & "
         f"{cw214['warm_wall_s']:.2f} & {cw214['warm_wall_s']*10:.1f} & {241070489*100/cw214['warm_wall_s']/1e9:.2f} & "
         f"{mib_to_gib(cw214['warm_peak_rss_mb']):.2f} & 1 major fault \\\\"),
        (f"AFDB (241.1M) & \\texttt{{--low-mem}} 2-pass ($q=1000$) & 64 & 1000 & "
         f"{lm214['lowmem_wall_s']:.2f} & {lm214['lowmem_wall_s']:.2f} & {241070489*1000/lm214['lowmem_wall_s']/1e9:.2f} & "
         f"{mib_to_gib(lm214['lowmem_peak_rss_mb']):.2f} & SHA-256 bit-exact vs default \\\\"),
        r"\midrule",
        # Unified SCOPe40 cross-scale 3 repeats
        (f"AFDB50 (66.7M) & SCOPe40 unified q100 ($n=3$ rep.) & 64 & 100 & "
         f"{sc['databases']['afdb50']['wall_s_mean']:.2f}$\\pm${sc['databases']['afdb50']['wall_s_sd']:.2f} & "
         f"{sc['databases']['afdb50']['ms_per_query_mean']:.1f}$\\pm${sc['databases']['afdb50']['ms_per_query_sd']:.1f} & "
         f"{sc['databases']['afdb50']['gproteins_per_s_mean']:.2f}$\\pm${sc['databases']['afdb50']['gproteins_per_s_sd']:.2f} & "
         f"{mib_to_gib(sc['databases']['afdb50']['peak_rss_mb_mean']):.2f} & Baseline scale ($1.00\\times$) \\\\"),
        (f"AFDB (241.1M) & SCOPe40 unified q100 ($n=3$ rep.) & 64 & 100 & "
         f"{sc['databases']['afdb_full']['wall_s_mean']:.2f}$\\pm${sc['databases']['afdb_full']['wall_s_sd']:.2f} & "
         f"{sc['databases']['afdb_full']['ms_per_query_mean']:.1f}$\\pm${sc['databases']['afdb_full']['ms_per_query_sd']:.1f} & "
         f"{sc['databases']['afdb_full']['gproteins_per_s_mean']:.2f}$\\pm${sc['databases']['afdb_full']['gproteins_per_s_sd']:.2f} & "
         f"{mib_to_gib(sc['databases']['afdb_full']['peak_rss_mb_mean']):.2f} & $3.61\\times$ DB, 88.8\\% retention \\\\"),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ])
    out = OUT_DIR / "supplementary_table_2_scaling.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {out}")


def build_table_3():
    """Supplementary Table 3: 66.7M Pareto Frontier & 241.1M Memory-Wall (Foldseek split-mem vs ByteFold cgroup)."""
    p66 = load_json("deep_bench/pareto_66m.json")
    fs54 = load_json("foldseek_baseline_54m.json")
    fswall = load_json("foldseek_wall_214m.json")
    fsplit = load_json("deep_bench/foldseek_splitmem_214m.json")
    cg = load_json("deep_bench/cgroup_lowmem_214m.json")

    m_by = {m["method"]: m for m in p66["methods"]}

    lines = [
        "% Supplementary Table 3: 66.7M Pareto Baselines & 241.1M Memory-Wall Sandbox Comparison",
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{\textbf{Speed--memory--sensitivity Pareto frontier on AFDB50 (66.7M, $N_q=100$) and memory-wall comparison on full AFDB (241.1M).} Top section reports full local structural recall against Foldseek default (\texttt{-s 9.5}, non-self $\text{alnTM}\ge 0.50$, 83 queries with $\ge 1$ truth hit, median 734 hits/query) with explicit cache state (warm vs.\ cold). Bottom section contrasts Foldseek \texttt{--split-memory-limit} probes ($N_q=10$, 1,800 s timeout) against ByteFold \texttt{--low-mem} under kernel-enforced \texttt{systemd-run} cgroup v2 hard memory ceilings with swap disabled (\texttt{MemorySwapMax=0}, $N_q=20$).}",
        r"\label{tab:supp_pareto_memwall}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{@{}llrrrrrrl@{}}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Method / Configuration} & \textbf{Cache} & \textbf{$N_q$} & \textbf{Wall (s)} & \textbf{Peak RSS (GiB)} & \textbf{R@100} & \textbf{R@500} & \textbf{Status / Parity} \\",
        r"\midrule",
        # 66.7M Pareto
        (f"AFDB50 (66.7M) & Foldseek default (\\texttt{{-s 9.5}}, search) & Warm & 100 & "
         f"{fs54['foldseek_search_wall_s']:.2f} & {mib_to_gib(fs54['foldseek_peak_rss_mb']):.1f} & 1.000 & 1.000 & Reference (+34.94 s \\texttt{{convertalis}}) \\\\"),
        (f"AFDB50 (66.7M) & Foldseek fast (\\texttt{{-s 7.5}}) & Warm & 100 & "
         f"{m_by['foldseek_fast_s7.5']['wall_s']:.2f} & {mib_to_gib(m_by['foldseek_fast_s7.5']['peak_rss_mb']):.1f} & "
         f"{m_by['foldseek_fast_s7.5']['recall_at_100']:.3f} & {m_by['foldseek_fast_s7.5']['recall_at_500']:.3f} & OK (R@1000 = {m_by['foldseek_fast_s7.5']['recall_at_1000']:.3f}) \\\\"),
        (f"AFDB50 (66.7M) & Foldseek 3Di-only (\\texttt{{--alignment-type 0}}) & Warm & 100 & "
         f"{m_by['foldseek_alntype0_3di_only']['wall_s']:.2f} & {mib_to_gib(m_by['foldseek_alntype0_3di_only']['peak_rss_mb']):.1f} & "
         f"{m_by['foldseek_alntype0_3di_only']['recall_at_100']:.3f} & {m_by['foldseek_alntype0_3di_only']['recall_at_500']:.3f} & OK (R@1000 = {m_by['foldseek_alntype0_3di_only']['recall_at_1000']:.3f}) \\\\"),
        (f"AFDB50 (66.7M) & AA-only sequence (\\texttt{{prefilter -s 7.5}}) & Warm & 100 & "
         f"{m_by['aa_only_sequence_s7.5']['wall_s']:.2f} & {mib_to_gib(m_by['aa_only_sequence_s7.5']['peak_rss_mb']):.1f} & "
         f"{m_by['aa_only_sequence_s7.5']['recall_at_100']:.3f} & {m_by['aa_only_sequence_s7.5']['recall_at_500']:.3f} & OK (R@1000 = {m_by['aa_only_sequence_s7.5']['recall_at_1000']:.3f}) \\\\"),
        (f"AFDB50 (66.7M) & ByteFold Stage-1 ($C=40\\text{{k}}$, Stage-1 run) & Warm & 100 & "
         f"{fs54['bytefold_stage1_top500_wall_s']:.2f} & {mib_to_gib(fs54['bytefold_stage1_peak_rss_mb']):.1f} & "
         f"{m_by['bytefold_stage1_C40000']['recall_at_100']:.3f} & {m_by['bytefold_stage1_C40000']['recall_at_500']:.3f} & 230.2$\\times$ vs FS total; E2E 18.03 s (60.2$\\times$) \\\\"),
        (f"AFDB50 (66.7M) & ByteFold Stage-1 ($C=40\\text{{k}}$, cold Pareto) & Cold & 100 & "
         f"{m_by['bytefold_stage1_C40000']['wall_s']:.2f} & {mib_to_gib(m_by['bytefold_stage1_C40000']['peak_rss_mb']):.1f} & "
         f"{m_by['bytefold_stage1_C40000']['recall_at_100']:.3f} & {m_by['bytefold_stage1_C40000']['recall_at_500']:.3f} & Cold page-cache read ($189.8\\text{{ MiB/s}}$) \\\\"),
        (f"AFDB50 (66.7M) & ByteFold Stage-1 ($C=0$ exact linear) & Warm & 100 & "
         f"{m_by['bytefold_stage1_C0']['wall_s']:.2f} & {mib_to_gib(m_by['bytefold_stage1_C0']['peak_rss_mb']):.1f} & "
         f"{m_by['bytefold_stage1_C0']['recall_at_100']:.3f} & {m_by['bytefold_stage1_C0']['recall_at_500']:.3f} & Global TM$\\ge 0.7$ R@500 = 0.513 \\\\"),
        r"\midrule",
        # 241.1M Memory wall
        (f"AFDB (241.1M) & Foldseek default (no split cap) & Cold/Warm & 10 & "
         f"$>1{{,}}800$ & {mib_to_gib(fswall['peak_rss_mb']):.1f}$^*$ & --- & --- & \\textbf{{TIMEOUT}} (exit 124 @ 1,800 s) \\\\"),
        (f"AFDB (241.1M) & Foldseek \\texttt{{--split-memory-limit 128G}} & Cold/Warm & 10 & "
         f"$>1{{,}}800$ & --- & --- & --- & \\textbf{{TIMEOUT}} (exit 124 @ 1,800 s) \\\\"),
        (f"AFDB (241.1M) & Foldseek \\texttt{{--split-memory-limit 64G}} & Cold/Warm & 10 & "
         f"$>1{{,}}800$ & --- & --- & --- & \\textbf{{TIMEOUT}} (exit 124 @ 1,800 s) \\\\"),
        (f"AFDB (241.1M) & ByteFold default ($C=40\\text{{k}}$ reference) & Warm & 20 & "
         f"{cg['default_reference']['wall_s']:.2f} & {mib_to_gib(cg['default_reference']['peak_rss_mb']):.2f} & --- & --- & OK; SHA-256 ref \\texttt{{c1f41a3d...}} \\\\"),
        (f"AFDB (241.1M) & ByteFold \\texttt{{--low-mem}} (\\texttt{{MemoryMax=16G}}) & Cold & 20 & "
         f"{cg['runs'][0]['wall_s']:.2f} & {mib_to_gib(cg['runs'][0]['peak_rss_mb']):.2f} & --- & --- & \\textbf{{0-OOM}}, SHA-256 exact ({cg['runs'][0]['major_page_faults']:,} maj.) \\\\"),
        (f"AFDB (241.1M) & ByteFold \\texttt{{--low-mem}} (\\texttt{{MemoryMax=8G}}) & Cold & 20 & "
         f"{cg['runs'][1]['wall_s']:.2f} & \\textbf{{{mib_to_gib(cg['runs'][1]['peak_rss_mb']):.2f}}} & --- & --- & \\textbf{{0-OOM}}, SHA-256 exact ({cg['runs'][1]['major_page_faults']:,} maj.) \\\\"),
        r"\bottomrule",
        r"\multicolumn{9}{@{}l@{}}{\scriptsize $^*$Peak RSS observed at the 1,800 s timeout cutoff during Foldseek prefilter initialization on the 495 GiB host.} \\",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]
    out = OUT_DIR / "supplementary_table_3_pareto_memwall.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {out}")


def build_table_4():
    """Supplementary Table 4: Stratified Recall, 4 Recall Diagnostics, and Anchor-CSLS Hubness Ablation."""
    strat = load_csv("deep_bench/stratified_recall_66m.csv")
    diag = load_json("deep_bench/recall_diagnostics_66m.json")
    csls = load_json("deep_bench/csls_ablation_66m_214m.json")

    s_c0 = {(r["stratum_axis"], r["stratum_name"]): r for r in strat if r["mode"] == "exact_C0"}
    s_c40 = {(r["stratum_axis"], r["stratum_name"]): r for r in strat if r["mode"] == "cascade_C40000"}

    d0 = diag["modes"]["exact_C0"]
    d40 = diag["modes"]["cascade_C40000"]

    c50_r = csls["afdb50"]["recall_q100"]
    c50_h = csls["afdb50"]["hubness_q1000_top500"]
    c214_h = csls["afdb_full"]["hubness_q1000_top500"]

    g50_drop = (c50_h["csls_on"]["indegree_gini"] - c50_h["csls_off"]["indegree_gini"]) / c50_h["csls_off"]["indegree_gini"] * 100.0
    g214_drop = (c214_h["csls_on"]["indegree_gini"] - c214_h["csls_off"]["indegree_gini"]) / c214_h["csls_off"]["indegree_gini"] * 100.0

    lines = [
        "% Supplementary Table 4: 66.7M Stratified Recall, Diagnostics, and Cross-20,000x Anchor-CSLS Ablation",
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{\textbf{Stratified sensitivity diagnostics on AFDB50 (66.7M) and cross-20,000$\times$ Anchor-CSLS hubness ablation on 66.7M and 241.1M.} Top: sensitivity breakdown for exact linear scan ($C=0$) and MSB cascade ($C=40\text{k}$) across global structural homology regimes, sequence-identity strata, query length strata, and query-level Hit@K / cap-normalized recall. Bottom: zero-retraining Anchor-CSLS ($M=1{,}024$ frozen SCOPe40 anchors) ON versus \texttt{--disable-csls} across both recall and Top-500 in-degree hubness ($N_q=1{,}000$).}",
        r"\label{tab:supp_recall_csls}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Diagnostic Axis / Stratum} & \textbf{Mode} & \textbf{$N_q$ / Pairs} & \textbf{R@100} & \textbf{R@500} & \textbf{R@1000} & \textbf{R@5000} & \textbf{Hit@500 / Prec@100} \\",
        r"\midrule",
        # Global homolog diagnostics
        (f"Global homolog ($q\\text{{TM}},t\\text{{TM}}\\ge 0.70$) & Exact ($C=0$) & 47 / 6,471 & "
         f"{d0['global_homolog_recall_tm07']['recall_at_100']:.3f} & \\textbf{{{d0['global_homolog_recall_tm07']['recall_at_500']:.3f}}} & "
         f"{d0['global_homolog_recall_tm07']['recall_at_1000']:.3f} & \\textbf{{{d0['global_homolog_recall_tm07']['recall_at_5000']:.3f}}} & --- \\\\"),
        (f"Global homolog ($q\\text{{TM}},t\\text{{TM}}\\ge 0.70$) & Cascade ($C=40\\text{{k}}$) & 47 / 6,471 & "
         f"{d40['global_homolog_recall_tm07']['recall_at_100']:.3f} & {d40['global_homolog_recall_tm07']['recall_at_500']:.3f} & "
         f"{d40['global_homolog_recall_tm07']['recall_at_1000']:.3f} & {d40['global_homolog_recall_tm07']['recall_at_5000']:.3f} & --- \\\\"),
        (f"Global homolog ($q\\text{{TM}},t\\text{{TM}}\\ge 0.50$) & Exact ($C=0$) & 62 / 20,817 & "
         f"{d0['global_homolog_recall_tm05']['recall_at_100']:.3f} & {d0['global_homolog_recall_tm05']['recall_at_500']:.3f} & "
         f"{d0['global_homolog_recall_tm05']['recall_at_1000']:.3f} & {d0['global_homolog_recall_tm05']['recall_at_5000']:.3f} & "
         f"\\textbf{{{d0['cap_norm_hit_prec_global05']['hit_at_500']*100:.1f}\\%}} / {d0['cap_norm_hit_prec_global05']['precision_at_100']*100:.1f}\\% \\\\"),
        (f"Global homolog ($q\\text{{TM}},t\\text{{TM}}\\ge 0.50$) & Cascade ($C=40\\text{{k}}$) & 62 / 20,817 & "
         f"{d40['global_homolog_recall_tm05']['recall_at_100']:.3f} & {d40['global_homolog_recall_tm05']['recall_at_500']:.3f} & "
         f"{d40['global_homolog_recall_tm05']['recall_at_1000']:.3f} & {d40['global_homolog_recall_tm05']['recall_at_5000']:.3f} & "
         f"{d40['cap_norm_hit_prec_global05']['hit_at_500']*100:.1f}\\% / {d40['cap_norm_hit_prec_global05']['precision_at_100']*100:.1f}\\% \\\\"),
        (f"All local ($\\text{{alnTM}}\\ge 0.50$; med. 734/q) & Exact ($C=0$) & 83 / 49,969 & "
         f"{float(s_c0[('overall','all_tm_ge_0.50')]['recall_at_100']):.3f} & {float(s_c0[('overall','all_tm_ge_0.50')]['recall_at_500']):.3f} & "
         f"{float(s_c0[('overall','all_tm_ge_0.50')]['recall_at_1000']):.3f} & {float(s_c0[('overall','all_tm_ge_0.50')]['recall_at_5000']):.3f} & "
         f"{d0['cap_norm_hit_prec_alntm05']['hit_at_500']*100:.1f}\\% / {d0['cap_norm_hit_prec_alntm05']['precision_at_100']*100:.1f}\\% \\\\"),
        (f"Strongest Top-10 / Top-50 local truth & Exact ($C=0$) & 83 / 752 & "
         f"{d0['strongest_top10_recall']['recall_at_100']:.3f} & {d0['strongest_top10_recall']['recall_at_500']:.3f} & "
         f"{d0['strongest_top10_recall']['recall_at_1000']:.3f} & {d0['strongest_top10_recall']['recall_at_5000']:.3f} & "
         f"Cap-norm R@100: {d0['cap_norm_hit_prec_alntm05']['cap_norm_recall_at_100']:.3f} \\\\"),
        r"\midrule",
        # fident strata (C=0)
        (f"Stratum: $\\text{{fident}} < 0.20$ (twilight) & Exact ($C=0$) & 71 / 16,197 & "
         f"{float(s_c0[('fident','fident_lt_0.20')]['recall_at_100']):.3f} & {float(s_c0[('fident','fident_lt_0.20')]['recall_at_500']):.3f} & "
         f"{float(s_c0[('fident','fident_lt_0.20')]['recall_at_1000']):.3f} & {float(s_c0[('fident','fident_lt_0.20')]['recall_at_5000']):.3f} & "
         f"$C=40\\text{{k}}$ R@500: {float(s_c40[('fident','fident_lt_0.20')]['recall_at_500']):.3f} \\\\"),
        (f"Stratum: $0.20 \\le \\text{{fident}} \\le 0.30$ & Exact ($C=0$) & 74 / 19,463 & "
         f"{float(s_c0[('fident','fident_0.20_0.30')]['recall_at_100']):.3f} & {float(s_c0[('fident','fident_0.20_0.30')]['recall_at_500']):.3f} & "
         f"{float(s_c0[('fident','fident_0.20_0.30')]['recall_at_1000']):.3f} & {float(s_c0[('fident','fident_0.20_0.30')]['recall_at_5000']):.3f} & "
         f"$C=40\\text{{k}}$ R@500: {float(s_c40[('fident','fident_0.20_0.30')]['recall_at_500']):.3f} \\\\"),
        (f"Stratum: $\\text{{fident}} > 0.30$ & Exact ($C=0$) & 73 / 14,309 & "
         f"{float(s_c0[('fident','fident_gt_0.30')]['recall_at_100']):.3f} & {float(s_c0[('fident','fident_gt_0.30')]['recall_at_500']):.3f} & "
         f"{float(s_c0[('fident','fident_gt_0.30')]['recall_at_1000']):.3f} & {float(s_c0[('fident','fident_gt_0.30')]['recall_at_5000']):.3f} & "
         f"$C=40\\text{{k}}$ R@500: {float(s_c40[('fident','fident_gt_0.30')]['recall_at_500']):.3f} \\\\"),
        # Length strata (C=0)
        (f"Stratum: $L_q < 100$ aa & Exact ($C=0$) & 13 / 2,330 & "
         f"{float(s_c0[('qlen','qlen_lt_100')]['recall_at_100']):.3f} & {float(s_c0[('qlen','qlen_lt_100')]['recall_at_500']):.3f} & "
         f"{float(s_c0[('qlen','qlen_lt_100')]['recall_at_1000']):.3f} & {float(s_c0[('qlen','qlen_lt_100')]['recall_at_5000']):.3f} & "
         f"$C=40\\text{{k}}$ R@500: {float(s_c40[('qlen','qlen_lt_100')]['recall_at_500']):.3f} \\\\"),
        (f"Stratum: $100 \\le L_q \\le 400$ aa & Exact ($C=0$) & 48 / 35,380 & "
         f"{float(s_c0[('qlen','qlen_100_400')]['recall_at_100']):.3f} & {float(s_c0[('qlen','qlen_100_400')]['recall_at_500']):.3f} & "
         f"{float(s_c0[('qlen','qlen_100_400')]['recall_at_1000']):.3f} & {float(s_c0[('qlen','qlen_100_400')]['recall_at_5000']):.3f} & "
         f"$C=40\\text{{k}}$ R@500: {float(s_c40[('qlen','qlen_100_400')]['recall_at_500']):.3f} \\\\"),
        (f"Stratum: $L_q > 400$ aa & Exact ($C=0$) & 22 / 12,259 & "
         f"{float(s_c0[('qlen','qlen_gt_400')]['recall_at_100']):.3f} & {float(s_c0[('qlen','qlen_gt_400')]['recall_at_500']):.3f} & "
         f"{float(s_c0[('qlen','qlen_gt_400')]['recall_at_1000']):.3f} & {float(s_c0[('qlen','qlen_gt_400')]['recall_at_5000']):.3f} & "
         f"$C=40\\text{{k}}$ R@500: {float(s_c40[('qlen','qlen_gt_400')]['recall_at_500']):.3f} \\\\"),
        r"\midrule",
        # Anchor-CSLS ablation
        r"\multicolumn{8}{@{}l@{}}{\textbf{Anchor-CSLS Hubness \& Recall Ablation ($M=1{,}024$ frozen SCOPe40 anchors, $C=40\text{k}$, zero retraining)}} \\",
        r"\midrule",
        (f"AFDB50 (66.7M) Recall ($N_q=83$) & Anchor-CSLS ON & 83 / 49,969 & "
         f"{c50_r['csls_on']['recall_at_100']:.4f} & {c50_r['csls_on']['recall_at_500']:.4f} & "
         f"{c50_r['csls_on']['recall_at_1000']:.4f} & {c50_r['csls_on']['recall_at_5000']:.4f} & "
         f"\\textbf{{+0.40 to +1.19 pp}} across $K$ \\\\"),
        (f"AFDB50 (66.7M) Recall ($N_q=83$) & \\texttt{{--disable-csls}} & 83 / 49,969 & "
         f"{c50_r['csls_off']['recall_at_100']:.4f} & {c50_r['csls_off']['recall_at_500']:.4f} & "
         f"{c50_r['csls_off']['recall_at_1000']:.4f} & {c50_r['csls_off']['recall_at_5000']:.4f} & Baseline (no bias) \\\\"),
        (f"AFDB50 (66.7M) Top-500 Hubness & ON vs OFF & 1,000 / 499k & "
         f"\\multicolumn{{2}}{{r}}{{Gini: {c50_h['csls_on']['indegree_gini']:.4f} vs {c50_h['csls_off']['indegree_gini']:.4f}}} & "
         f"\\multicolumn{{2}}{{r}}{{Max hub: {c50_h['csls_on']['max_hub_freq']} vs {c50_h['csls_off']['max_hub_freq']}}} & "
         f"\\textbf{{Gini {g50_drop:.1f}\\%}}, +7,496 unique \\\\"),
        (f"AFDB (241.1M) Top-500 Hubness & ON vs OFF & 1,000 / 499k & "
         f"\\multicolumn{{2}}{{r}}{{Gini: {c214_h['csls_on']['indegree_gini']:.4f} vs {c214_h['csls_off']['indegree_gini']:.4f}}} & "
         f"\\multicolumn{{2}}{{r}}{{Max hub: {c214_h['csls_on']['max_hub_freq']} vs {c214_h['csls_off']['max_hub_freq']}}} & "
         f"\\textbf{{Gini {g214_drop:.1f}\\%}}, +1,282 unique \\\\"),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]
    out = OUT_DIR / "supplementary_table_4_recall_csls.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {out}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_table_2()
    build_table_3()
    build_table_4()


if __name__ == "__main__":
    main()
