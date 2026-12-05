#!/usr/bin/env python3
"""
Extract Top-50 twilight-zone / remote structural homology discoveries from
Foldseek verified alignments (dark_proteome_verified_alignments.tsv[.gz]).

Strict discovery criteria:
  - Non-self hit: canonical UniProt accession query_acc != target_acc
  - Sequence identity: fident < 0.20 (auto-normalizes percentage if > 1.0)
  - Structural similarity: alntmscore >= 0.60, qtmscore >= 0.50, ttmscore >= 0.50

Supports both 9-column and 10-column Foldseek convertalis outputs:
  query,target,fident,alnlen,evalue,bits,alntmscore,qtmscore,ttmscore[,lddt]

Designed for Stage 3 (3_mine_dark_proteome.sh) and reusable in Stage 4.6
(4_reviewer_deep_bench.sh).
"""

import argparse
import gzip
import json
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

AF_ID_RE = re.compile(r"^AF-([A-Za-z0-9]+)-F\d+")


def extract_accession(raw_id: str) -> str:
    """Normalize AF-<ACC>-F1-model_v4, sp|<ACC>|NAME, or bare <ACC> to canonical accession."""
    s = raw_id.strip().lstrip(">").split()[0]
    m = AF_ID_RE.match(s)
    if m:
        return m.group(1)
    if "|" in s:
        parts = s.split("|")
        if len(parts) >= 2 and parts[1]:
            return parts[1]
    if s.endswith(".pdb") or s.endswith(".cif"):
        s = s[:-4]
    return s


def load_curated_meta(tsv_path: Optional[str]) -> Dict[str, Dict[str, str]]:
    meta: Dict[str, Dict[str, str]] = {}
    if not tsv_path or not os.path.isfile(tsv_path):
        return meta
    with open(tsv_path, "r", encoding="utf-8") as f:
        header = f.readline()
        if not header:
            return meta
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 5:
                continue
            acc = parts[0].strip()
            meta[acc] = {
                "organism": parts[1].strip(),
                "length": parts[2].strip(),
                "protein_name": parts[3].strip(),
                "pfam": parts[4].strip(),
            }
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Filter strict remote structural homologs -> dark_top50_cases.json")
    ap.add_argument("alignments_tsv", help="Foldseek convertalis TSV or .tsv.gz")
    ap.add_argument("output_json", help="Output JSON path (e.g. dark_top50_cases.json)")
    ap.add_argument("--curated-tsv", default="", help="Optional curated_dark_queries_2000.tsv for query metadata")
    ap.add_argument("--top-n", type=int, default=50, help="Number of top cases to emit (default: 50)")
    ap.add_argument("--max-fident", type=float, default=0.20, help="Strict fident upper bound (<, default: 0.20)")
    ap.add_argument("--min-alntm", type=float, default=0.60, help="Minimum alntmscore (>=, default: 0.60)")
    ap.add_argument("--min-qtm", type=float, default=0.50, help="Minimum qtmscore (>=, default: 0.50)")
    ap.add_argument("--min-ttm", type=float, default=0.50, help="Minimum ttmscore (>=, default: 0.50)")
    args = ap.parse_args()

    meta = load_curated_meta(args.curated_tsv)
    opener = gzip.open if args.alignments_tsv.endswith(".gz") else open

    total_rows = 0
    self_hits_excluded = 0
    non_self_rows = 0
    tm_bins = {
        "lt_0.30": 0,
        "0.30_to_0.50": 0,
        "0.50_to_0.60": 0,
        "0.60_to_0.70": 0,
        "ge_0.70": 0,
    }
    best_by_pair: Dict[Tuple[str, str], Dict[str, Any]] = {}

    with opener(args.alignments_tsv, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            p = s.split("\t")
            if len(p) < 9:
                continue
            total_rows += 1
            q_id, t_id = p[0], p[1]
            q_acc = extract_accession(q_id)
            t_acc = extract_accession(t_id)
            if q_id == t_id or q_acc == t_acc:
                self_hits_excluded += 1
                continue
            non_self_rows += 1
            try:
                fident = float(p[2])
                if fident > 1.0:
                    fident /= 100.0
                alnlen = int(p[3])
                evalue = float(p[4])
                bits = float(p[5])
                alntm = float(p[6])
                qtm = float(p[7])
                ttm = float(p[8])
                lddt = float(p[9]) if len(p) >= 10 else None
                qlen = int(p[10]) if len(p) >= 11 else None
                tlen = int(p[11]) if len(p) >= 12 else None
            except ValueError:
                continue

            vals = [fident, evalue, bits, alntm, qtm, ttm] + ([lddt] if lddt is not None else [])
            if not all(math.isfinite(v) for v in vals) or alnlen <= 0:
                continue

            if alntm < 0.30:
                tm_bins["lt_0.30"] += 1
            elif alntm < 0.50:
                tm_bins["0.30_to_0.50"] += 1
            elif alntm < 0.60:
                tm_bins["0.50_to_0.60"] += 1
            elif alntm < 0.70:
                tm_bins["0.60_to_0.70"] += 1
            else:
                tm_bins["ge_0.70"] += 1

            if (
                fident < args.max_fident
                and alntm >= args.min_alntm
                and qtm >= args.min_qtm
                and ttm >= args.min_ttm
            ):
                pair_key = (q_acc, t_acc)
                rec: Dict[str, Any] = {
                    "query_id": q_id,
                    "target_id": t_id,
                    "query_acc": q_acc,
                    "target_acc": t_acc,
                    "fident": round(fident, 6),
                    "alntmscore": round(alntm, 6),
                    "qtmscore": round(qtm, 6),
                    "ttmscore": round(ttm, 6),
                    "lddt": round(lddt, 6) if lddt is not None else -1.0,
                    "alnlen": alnlen,
                    "evalue": evalue,
                    "bits": bits,
                    "strict_remote_homolog": True,
                }
                if qlen is not None and tlen is not None:
                    rec["qlen"] = qlen
                    rec["tlen"] = tlen
                q_meta = meta.get(q_acc)
                if q_meta:
                    rec["query_organism"] = q_meta["organism"]
                    rec["query_protein_name"] = q_meta["protein_name"]
                    rec["query_pfam"] = q_meta["pfam"]

                prev = best_by_pair.get(pair_key)
                if prev is None or (rec["alntmscore"], rec["lddt"], rec["alnlen"]) > (
                    prev["alntmscore"],
                    prev["lddt"],
                    prev["alnlen"],
                ):
                    best_by_pair[pair_key] = rec

    ranked = sorted(
        best_by_pair.values(),
        key=lambda r: (r["alntmscore"], r["lddt"], r["alnlen"], -r["fident"]),
        reverse=True,
    )
    top_cases: List[Dict[str, Any]] = []
    for idx, rec in enumerate(ranked[: args.top_n], start=1):
        entry = {"rank": idx}
        entry.update(rec)
        top_cases.append(entry)

    payload = {
        "source_alignments": os.path.basename(args.alignments_tsv),
        "thresholds": {
            "exclude_self_hit": True,
            "fident_lt": args.max_fident,
            "alntmscore_ge": args.min_alntm,
            "qtmscore_ge": args.min_qtm,
            "ttmscore_ge": args.min_ttm,
        },
        "total_alignments_scanned": total_rows,
        "self_hits_excluded": self_hits_excluded,
        "non_self_alignments": non_self_rows,
        "alntmscore_bins": tm_bins,
        "strict_remote_homologs_count": len(ranked),
        "unique_dark_queries_with_strict_hit": len({r["query_acc"] for r in ranked}),
        "top_cases_count": len(top_cases),
        "cases": top_cases,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"[dark_top50] Scanned {total_rows:,} alignments (excluded {self_hits_excluded:,} self-hits); "
        f"found {len(ranked):,} strict remote homologs across "
        f"{payload['unique_dark_queries_with_strict_hit']:,} unique dark queries -> "
        f"wrote Top-{len(top_cases)} to {args.output_json}"
    )


if __name__ == "__main__":
    main()
