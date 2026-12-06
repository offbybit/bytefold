#!/usr/bin/env python3
"""
Generate Supplementary Table: Top-10 Independent Dark-Proteome Twilight-Zone
Structural Discoveries (including O66616 moved to Supplementary and all
micro-structural / genomic synteny audit verdicts).

Reads:
  - results/cloud_bundle_v1.3/fig4_candidates.tsv (40 curated pairs, 10 unique dark queries)

Outputs:
  - paper/tables/supplementary_table_dark_proteome.tsv
  - paper/tables/supplementary_table_dark_proteome.tex (Nature-style booktabs LaTeX)
"""

import csv
from pathlib import Path

ROOT = Path("/home/liujie/workspace/biobit/exp01_3di/release")
IN_TSV = ROOT / "results/cloud_bundle_v1.3/fig4_candidates.tsv"
OUT_DIR = ROOT / "paper/tables"

# Verified micro-audit verdicts & placement notes from fig4_micro_audit.md
MICRO_AUDIT = {
    "O83763": (
        "Main Fig. 4b",
        "1.23 Å (143 aa)",
        "10/10 vs 9/9 β-jellyroll strands; blind rediscovery of non-LPS glycolipid LptC ortholog in LPS-lacking T. pallidum",
    ),
    "O67900": (
        "Main Fig. 4c",
        "2.49 Å (249 aa)",
        "Globular 8α/14β fold (elong. 1.13); genomic synteny with aq_2147 (pal, OM lipoprotein) & aq_2151 (pilU, T4P ATPase)",
    ),
    "Q09245": (
        "Main Fig. 4d",
        "1.91 Å (202 aa)",
        "Metazoan (C. elegans) Rossmann FkbM; intact SAM VT-G---D (0.32–1.88 Å), catalytic core & C-term FLVNxExxECR (0.30–1.01 Å)",
    ),
    "P29581": (
        "Main Fig. 4e",
        "1.76 Å (106 aa)",
        "Catalytically inactive PD-(D/E)XK pseudo-nuclease: Mg²⁺ tetrad E10/D34/E47/K49 → I4/V28/M41/L43, DNA-binding K9/K48/R69 conserved",
    ),
    "P29580": (
        "Supplementary",
        "~1.8 Å (paralog)",
        "Paralog of P29581 (ORF6, 122 aa, same operon); same catalytically inactive Hjc-fold PD-(D/E)XK pseudo-nuclease architecture",
    ),
    "O66616": (
        "Supplementary",
        "2.45 Å / 1.88 Å",
        "High-pLDDT (95.5) PF12804 Rossmann fold (also hits A0A9X1VKF5, alnTM 0.849), but lacks MobA GTP P-loop (L9-A10-G11→V6-F7-Y8) & D98→G88",
    ),
    "O67130": (
        "Supplementary",
        "—",
        "Compact α/β fold (3H/5E, pLDDT 91.6) matching Type II toxin-antitoxin RelE/ParE family toxin (PF05973); putative RNase toxin fold",
    ),
    "O67492": (
        "Supplementary",
        "—",
        "α/β fold (2H/9E, pLDDT 88.4) matching ABC-type transport auxiliary lipoprotein component domain (PF03886)",
    ),
    "Q45603": (
        "Supplementary",
        "—",
        "Compact β-rich α/β fold (2H/8E, pLDDT 89.6) in B. subtilis (YycS) matching PrcB C-terminal domain (PF14343)",
    ),
    "Q58173": (
        "Supplementary",
        "—",
        "Globular 4-helix bundle (4H/0E, pLDDT 92.1) in M. jannaschii matching rubrerythrin diiron-binding domain (PF02915)",
    ),
}

# Preferred presentation order: 4 Main Fig. 4 showcases first, then top Supplementary cases
ORDER = [
    "O83763", "O67900", "Q09245", "P29581",
    "O66616", "P29580", "O67130", "O67492", "Q45603", "Q58173"
]

SHORT_ORG = {
    "Treponema pallidum": "T. pallidum",
    "Aquifex aeolicus": "A. aeolicus",
    "Caenorhabditis elegans": "C. elegans",
    "Methanothermobacter thermautotrophicus": "M. thermautotrophicus",
    "Bacillus subtilis": "B. subtilis",
    "Methanocaldococcus jannaschii": "M. jannaschii",
}


def shorten_org(org: str) -> str:
    for full, short in SHORT_ORG.items():
        if org.startswith(full):
            return short
    parts = org.split()
    return f"{parts[0][0]}. {parts[1]}" if len(parts) >= 2 else org


CONCISE_FUNC = {
    "O83763": "LptC periplasmic protein",
    "O67900": "Pilus assembly protein PilM",
    "Q09245": "FkbM methyltransferase",
    "P29581": "Hjc resolvase (EC 3.1.21.10)",
    "O66616": "MobA guanylyltransferase (EC 2.7.7.77)",
    "P29580": "Hjc resolvase (EC 3.1.21.10)",
    "O67130": "RelE/ParE family toxin",
    "O67492": "ABC transport aux. lipoprotein",
    "Q45603": "PrcB C-terminal domain",
    "Q58173": "Rubrerythrin diiron domain",
}


def tex_escape(s: str) -> str:
    rep = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("_", r"\_"),
        ("#", r"\#"),
        ("~", r"\textasciitilde{}"),
        ("β", r"$\beta$"),
        ("α", r"$\alpha$"),
        ("Å", r"\AA{}"),
        ("→", r"$\rightarrow$"),
        ("²⁺", r"$^{2+}$"),
        ("–", "--"),
        ("—", "---"),
    ]
    for k, v in rep:
        s = s.replace(k, v)
    return s


def main():
    # Pick top-ranked row per unique dark query
    best_by_q = {}
    with open(IN_TSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            q = row["query_acc"]
            if q not in best_by_q:
                best_by_q[q] = row

    assert set(ORDER) == set(best_by_q.keys()), f"Mismatch: {set(ORDER) ^ set(best_by_q.keys())}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tsv_path = OUT_DIR / "supplementary_table_dark_proteome.tsv"
    tex_path = OUT_DIR / "supplementary_table_dark_proteome.tex"

    headers = [
        "table_idx", "placement", "query_acc", "query_name", "query_organism",
        "query_len", "query_plddt", "query_fold",
        "target_acc", "target_pfam", "target_ec", "target_function",
        "fident", "alntmscore", "qtmscore", "ttmscore", "lddt",
        "kabsch_rmsd", "micro_audit_verdict"
    ]

    records = []
    for idx, q in enumerate(ORDER, start=1):
        r = best_by_q[q]
        placement, rmsd_str, verdict = MICRO_AUDIT[q]
        pfam = r["target_pfam"].rstrip(";")
        ec = r["target_ec"] if r["target_ec"] != "NONE" else "—"
        rec = {
            "table_idx": str(idx),
            "placement": placement,
            "query_acc": q,
            "query_name": r["query_name"],
            "query_organism": shorten_org(r["query_organism"]),
            "query_len": r["query_len"],
            "query_plddt": f"{float(r['query_plddt']):.1f}",
            "query_fold": r["query_ss_counts"].split(" ")[0],
            "target_acc": r["target_acc"],
            "target_pfam": pfam,
            "target_ec": ec,
            "target_function": CONCISE_FUNC[q],
            "fident": f"{float(r['fident']) * 100:.1f}%",
            "alntmscore": f"{float(r['alntmscore']):.3f}",
            "qtmscore": f"{float(r['qtmscore']):.3f}",
            "ttmscore": f"{float(r['ttmscore']):.3f}",
            "lddt": f"{float(r['lddt']):.3f}",
            "kabsch_rmsd": rmsd_str,
            "micro_audit_verdict": verdict,
        }
        records.append(rec)

    # Write clean TSV
    with open(tsv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=headers, delimiter="\t")
        w.writeheader()
        w.writerows(records)

    # Write publication-ready LaTeX booktabs table
    tex_lines = [
        "% Supplementary Table: Top-10 Independent Dark-Proteome Twilight-Zone Structural Discoveries",
        "% Auto-generated from results/cloud_bundle_v1.3/fig4_candidates.tsv & fig4_micro_audit.md",
        "% Requires: \\usepackage{booktabs,array,makecell}",
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{\textbf{Top-10 independent dark-proteome twilight-zone structural discoveries mined from 241.1M AlphaFold DB structures.} All ten query proteins are reviewed UniProt/Swiss-Prot uncharacterized entries with zero Pfam and zero InterPro domain annotations ($\text{pLDDT} \ge 82$, length $\ge 121$ aa, globular non-rod architectures). Every structural match falls in the sequence twilight zone ($\text{fident} < 20\%$, $\text{alnTM} \ge 0.65$, global $q\text{TM}, t\text{TM} \ge 0.56$). Micro-structural active-site inspection and genomic synteny auditing prevent false catalytic transfer (e.g., distinguishing the catalytically inactive PD-(D/E)XK pseudo-nuclease P29581 and P-loop-divergent O66616 from active-site-conserved Q09245).}",
        r"\label{tab:supp_dark_proteome}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\renewcommand{\arraystretch}{1.16}",
        r"\begin{tabular}{@{}cllllrrrrlp{4.4cm}@{}}",
        r"\toprule",
        r"\textbf{\#} & \textbf{Placement} & \textbf{Dark Query (Org.)} & \textbf{Target (Pfam)} & \textbf{Known Function} & \textbf{pLDDT} & \textbf{fident} & \textbf{alnTM} & \textbf{lDDT} & \textbf{RMSD} & \textbf{Micro-Audit \& Biological Verdict} \\",
        r"\midrule",
    ]
    for rec in records:
        q_col = f"\\textbf{{{tex_escape(rec['query_acc'])}}} (\\textit{{{tex_escape(rec['query_organism'])}}})"
        t_col = f"{tex_escape(rec['target_acc'])} ({tex_escape(rec['target_pfam'])})"
        fn_col = tex_escape(rec["target_function"])
        pl_col = f"\\textbf{{{tex_escape(rec['placement'])}}}" if "Main" in rec["placement"] else tex_escape(rec["placement"])
        line = (
            f"{rec['table_idx']} & {pl_col} & {q_col} & {t_col} & {fn_col} & "
            f"{rec['query_plddt']} & {tex_escape(rec['fident'])} & {rec['alntmscore']} & {rec['lddt']} & "
            f"{tex_escape(rec['kabsch_rmsd'])} & {tex_escape(rec['micro_audit_verdict'])} \\\\"
        )
        tex_lines.append(line)
        if rec["query_acc"] == "P29581":
            tex_lines.append(r"\midrule")

    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ])

    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines))

    print(f"Saved: {tsv_path} ({len(records)} rows)")
    print(f"Saved: {tex_path} ({tex_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
