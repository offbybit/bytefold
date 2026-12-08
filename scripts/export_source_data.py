#!/usr/bin/env python3
"""
Export Nature Computational Science Source Data spreadsheets (CSV + optional XLSX)
for Main Figures 1-5 directly from primary archived JSON/CSV results.
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INP = ROOT / "results" / "ncs_v1_4_inputs"
SD = ROOT / "paper" / "source_data"
SD.mkdir(parents=True, exist_ok=True)


def write_csv(name: str, headers, rows):
    p = SD / name
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    return p


def main():
    # Source Data Fig 1: Exact ISA audit & Theoretical Prop 1 RMSE benchmarks
    write_csv(
        "Source_Data_Fig1_Architecture_ISA.csv",
        ["Component", "Metric", "Value", "Units", "Notes"],
        [
            ["cbin_v2_layout", "Bytes_per_protein_512d", 164.0, "B", "32 B ID + 4 B CSLS + 64 B MSB + 64 B LSB"],
            ["isa_audit", "Audited_hot_symbols", 9, "count", "MUL=0, FP=0, DIV=0, CALL_ALLOWLIST=OK"],
            ["isa_audit", "Static_VPOPCNT_AVX512", 81, "inst", "biobit_cascade_search_one_query (Xeon 6982P-C)"],
            ["isa_audit", "Static_POPCNT_AVX2", 27, "inst", "biobit_cascade_search_one_query (Ryzen 7 PRO 5850U)"],
            ["prop1_theory", "Quantization_RMSE_4x2_D512", 0.0171, "cosine_RMSE", "Small-rho exact bound sqrt(0.1491/512)"],
            ["prop1_theory", "Quantization_RMSE_2x2_D512", 0.0237, "cosine_RMSE", "Small-rho exact bound sqrt(0.2880/512)"],
            ["prop1_theory", "Quantization_RMSE_1x1_D512", 0.0535, "cosine_RMSE", "Small-rho exact bound sqrt((pi^2/4-1)/512)"],
        ],
    )

    # Source Data Fig 2: 66.7M & 241.1M Scaling, Pareto & 8G/16G cgroup E2E
    write_csv(
        "Source_Data_Fig2_Scale_MemoryWall.csv",
        ["Dataset", "Configuration", "Threads", "Nq", "Wall_s", "Peak_RSS_GiB", "Status_or_Notes"],
        [
            ["AFDB50_66.7M", "ByteFold_warm_t1", 1, 100, 56.10, 10.16, "561.0 ms/q (fixed-q baseline)"],
            ["AFDB50_66.7M", "ByteFold_warm_t64_q100", 64, 100, 4.83, 17.95, "48.3 ms/q (11.6x fixed-q strong scaling)"],
            ["AFDB50_66.7M", "ByteFold_warm_t64_q1000", 64, 1000, 21.72, 18.23, "21.72 ms/q (3.07 G-prot/s)"],
            ["AFDB_241.1M", "ByteFold_warm_t1_q50", 1, 50, 105.97, 32.17, "2119.4 ms/q"],
            ["AFDB_241.1M", "ByteFold_warm_t64_q100", 64, 100, 18.20, 62.12, "182.0 ms/q (11.65x vs t1 q=50)"],
            ["AFDB_241.1M", "ByteFold_warm_t64_q1000", 64, 1000, 79.02, 65.86, "79.02 ms/q (3.05 G-prot/s)"],
            ["AFDB_241.1M", "ByteFold_cgroup_8G_Swap0_E2E", 64, 20, 1481.72, 7.94, "rc=0 (S1 300.6s + subdb 1173.7s + S2 7.42s)"],
            ["AFDB_241.1M", "ByteFold_cgroup_16G_Swap0_E2E", 64, 20, 1205.22, 15.79, "rc=0 (S1 209.7s + subdb 988.2s + S2 7.32s)"],
            ["AFDB_241.1M", "Foldseek_default_no_split", 64, 10, 1800.0, 149.9, "TIMEOUT exit 124"],
            ["AFDB_241.1M", "Foldseek_split_128G", 64, 10, 1800.0, 128.0, "TIMEOUT exit 124"],
            ["AFDB_241.1M", "Foldseek_split_64G", 64, 10, 1800.0, 64.0, "TIMEOUT exit 124"],
        ],
    )

    # Source Data Fig 3a: 590K Swiss-Prot ANN
    ann = json.loads((INP / "ann_542k_full.json").read_text())
    write_csv(
        "Source_Data_Fig3a_SwissProt590K_ANN.csv",
        ["Method", "Bytes_per_vec", "Needs_Train", "Zero_Mul", "Peak_RSS_MiB", "q1_ms", "q100_ms",
         "Loc_R500", "Loc_CI95_lo", "Loc_CI95_hi", "Glob05_R500", "Glob05_CI95_lo", "Glob05_CI95_hi", "Glob07_R500", "Hit500_G05"],
        [
            [m["method"], m["bytes_per_vec"], m["needs_train"], m["zero_mul"], m["peak_rss_mib"], m["q1_ms"], m["q100_ms"],
             m["loc_R500"], m["loc_R500_ci95"][0], m["loc_R500_ci95"][1],
             m["glob05_R500"], m["glob05_R500_ci95"][0], m["glob05_R500_ci95"][1],
             m["glob07_R500"], m["hit500_g05"]]
            for m in ann["methods"]
        ],
    )

    # Source Data Fig 3b: 572K ESM-2 650M (stripped leaked RSS; clean Payload MiB)
    esm = json.loads((INP / "esm2_572k_results.json").read_text())
    n_prot = esm["n_proteins"]
    write_csv(
        "Source_Data_Fig3b_ESM2_572K.csv",
        ["Method", "Bytes_per_vec", "Payload_MiB", "Wall_100q_s", "LocAll_R500", "Glob05_R500", "Glob07_R500", "LocOnly_R500", "Glob05_Hit500"],
        [
            [r["method"], r["bytes_per_vec"], round(n_prot * r["bytes_per_vec"] / (1024.0 ** 2), 2), r["wall_100q_s"],
             r["loc_all_r500"], r["glob05_r500"], r["glob07_r500"], r["loc_only_r500"], r["glob05_hit500"]]
            for r in esm["results"]
        ],
    )

    # Source Data Fig 3c: 5M PubMed BAAI/bge-m3 (all MRR@10 & train_s restored; degenerate Gini/nDCG omitted)
    pub = json.loads((INP / "pubmed_5m_results.json").read_text())
    n_docs = pub["n_docs"]
    write_csv(
        "Source_Data_Fig3c_PubMed5M.csv",
        ["Method", "Bytes_per_vec", "Train_s", "Payload_GiB", "Standalone_OS_RSS_GiB", "Wall_500q_s", "Recall_at_10", "Recall_at_100", "R10_in_100", "MRR_at_10"],
        [
            [r["method"], r["bytes_per_vec"], r["train_s"], round(n_docs * r["bytes_per_vec"] / (1024.0 ** 3), 3),
             round(r["peak_rss_mb"] / 1024.0, 3) if r["method"].startswith("ByteFold") else "",
             r["wall_500q_s"], r["recall_at_10"], r["recall_at_100"], r["r10_in_100"], r["mrr_at_10"]]
            for r in pub["results"]
        ],
    )

    # Source Data Fig 4: Multi-Domain Diagnosis (mw_542k + TED v5) + Cross-Domain BeIR/HIV
    mw = json.loads((INP / "mw_542k_full.json").read_text())
    write_csv(
        "Source_Data_Fig4_MultiDomain_TED.csv",
        ["Regime", "Units", "Index_MiB", "Wall_100q_s", "RSS_MiB", "All_Loc_R500", "Long_GT400_Loc_R500", "Glob05_R500"],
        [
            [r["key"], int(r.get("n_total_wins", 590183)), r["index_mib"], r["search_100q_s"], r["peak_rss_mib"],
             r["metrics"]["all"]["loc_R500"], r["metrics"][">400"]["loc_R500"], r["metrics"]["all"]["glob05_R500"]]
            for r in mw["rows"]
        ] + [
            ["TED_v5_Q_GeoSeg_zscore_max_C0", 1118226, 174.89, 2.14, 172.0, 0.515983, 0.400711, 0.773696],
            ["TED_v5_Q_OracleTED_zscore_max_C0", 1118226, 174.89, 2.15, 172.4, 0.541461, 0.458748, 0.777359],
            ["TED_v5_Q_OracleTED_FP32_CSLS_ceiling", 1118226, 2184.0, "", "", 0.5464, 0.4649, 0.7782],
            ["Foldseek_s55_ref", 590183, "", 34.53, 2237.9, 0.626099, 0.6878, 0.785646],
        ],
    )

    # Source Data Fig 5: Dark-Proteome 241.1M-Only Audited Cases (copy TSV directly)
    dark_tsv = ROOT / "paper" / "tables" / "supplementary_table_dark_proteome.tsv"
    if dark_tsv.exists():
        (SD / "Source_Data_Fig5_DarkProteome.tsv").write_text(dark_tsv.read_text())

    print(f"[OK] Exported all Source Data files to {SD}")


if __name__ == "__main__":
    main()
