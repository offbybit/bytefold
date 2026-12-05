#!/usr/bin/env python3
"""
Fetch a curated, publication-grade dark-proteome query list (2,000 UniProtKB
Swiss-Prot reviewed "Uncharacterized protein" entries, 100-600 aa, with
AlphaFoldDB cross-references) via the public UniProt REST API.

Composition (deterministic, zero cloud-side network dependency):
  1. Priority Tier 1: Homo sapiens (organism_id:9606), reviewed:true,
     protein_name:"Uncharacterized protein", length:[100 TO 600],
     database:alphafolddb (no-Pfam/no-GO ordered first).
  2. Priority Tier 2: All-species reviewed:true (Swiss-Prot),
     protein_name:"Uncharacterized protein", length:[100 TO 600],
     database:alphafolddb, prioritizing entries with ZERO Pfam and ZERO GO
     annotations, then no-Pfam, then remaining reviewed entries up to --target.

Output TSV columns:
  accession\torganism\tlength\tprotein_name\tpfam
"""

import argparse
import hashlib
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Tuple

UNIPROT_STREAM_URL = "https://rest.uniprot.org/uniprotkb/stream"
UNIPROT_ACC_RE = re.compile(
    r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$"
)

TIERS: List[Tuple[str, str]] = [
    (
        "human_reviewed_nopfam_nogo",
        'organism_id:9606 AND reviewed:true AND protein_name:"Uncharacterized protein" '
        "AND length:[100 TO 600] AND database:alphafolddb NOT (xref:pfam-*) NOT (go:*)",
    ),
    (
        "human_reviewed_nopfam",
        'organism_id:9606 AND reviewed:true AND protein_name:"Uncharacterized protein" '
        "AND length:[100 TO 600] AND database:alphafolddb NOT (xref:pfam-*)",
    ),
    (
        "human_reviewed_all",
        'organism_id:9606 AND reviewed:true AND protein_name:"Uncharacterized protein" '
        "AND length:[100 TO 600] AND database:alphafolddb",
    ),
    (
        "all_reviewed_nopfam_nogo",
        'reviewed:true AND protein_name:"Uncharacterized protein" '
        "AND length:[100 TO 600] AND database:alphafolddb NOT (xref:pfam-*) NOT (go:*)",
    ),
    (
        "all_reviewed_nopfam",
        'reviewed:true AND protein_name:"Uncharacterized protein" '
        "AND length:[100 TO 600] AND database:alphafolddb NOT (xref:pfam-*)",
    ),
    (
        "all_reviewed_any",
        'reviewed:true AND protein_name:"Uncharacterized protein" '
        "AND length:[100 TO 600] AND database:alphafolddb",
    ),
]


def clean_field(val: str) -> str:
    return " ".join(val.replace("\t", " ").replace("\r", " ").replace("\n", " ").split())


def fetch_uniprot_tsv(query: str, retries: int = 3) -> List[Dict[str, str]]:
    params = {
        "query": query,
        "format": "tsv",
        "fields": "accession,organism_name,length,protein_name,xref_pfam",
    }
    url = f"{UNIPROT_STREAM_URL}?{urllib.parse.urlencode(params)}"
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "ByteFold-DarkProteome/1.2 (https://github.com/offbybit/bytefold)"
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            rows: List[Dict[str, str]] = []
            lines = raw.splitlines()
            if not lines:
                return rows
            for line in lines[1:]:
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) < 4:
                    continue
                acc = clean_field(parts[0])
                if not UNIPROT_ACC_RE.match(acc):
                    continue
                org = clean_field(parts[1]) or "Unknown"
                try:
                    length = int(clean_field(parts[2]))
                except ValueError:
                    continue
                if not (100 <= length <= 600):
                    continue
                pname = clean_field(parts[3]) or "Uncharacterized protein"
                pfam_raw = clean_field(parts[4]) if len(parts) >= 5 else ""
                pfam_tokens = [p.strip() for p in pfam_raw.split(";") if p.strip()]
                pfam = ";".join(pfam_tokens) if pfam_tokens else "NONE"
                rows.append(
                    {
                        "accession": acc,
                        "organism": org,
                        "length": str(length),
                        "protein_name": pname,
                        "pfam": pfam,
                    }
                )
            rows.sort(key=lambda r: r["accession"])
            return rows
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            print(f"  [warn] attempt {attempt}/{retries} failed: {exc}", file=sys.stderr)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to query UniProt REST API after {retries} attempts: {last_err}")


def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_out = os.path.join(script_dir, "curated_dark_queries_2000.tsv")

    ap = argparse.ArgumentParser(description="Fetch curated dark-proteome UniProt accessions")
    ap.add_argument("-o", "--output", default=default_out, help="Output TSV path")
    ap.add_argument("--target", type=int, default=2000, help="Target number of entries (default: 2000)")
    ap.add_argument("--min-required", type=int, default=1500, help="Minimum required valid accessions")
    args = ap.parse_args()

    selected: List[Dict[str, str]] = []
    seen = set()

    for tier_name, query in TIERS:
        if len(selected) >= args.target:
            break
        print(f"[fetch] Querying tier '{tier_name}' ...", file=sys.stderr)
        rows = fetch_uniprot_tsv(query)
        added = 0
        for row in rows:
            acc = row["accession"]
            if acc in seen:
                continue
            seen.add(acc)
            selected.append(row)
            added += 1
            if len(selected) >= args.target:
                break
        print(
            f"  -> fetched {len(rows):,} matching rows, added {added:,} new (total={len(selected):,}/{args.target:,})",
            file=sys.stderr,
        )

    if len(selected) < args.min_required:
        print(
            f"ERROR: Only collected {len(selected)} valid UniProt accessions (< {args.min_required}).",
            file=sys.stderr,
        )
        sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8", newline="\n") as f:
        f.write("accession\torganism\tlength\tprotein_name\tpfam\n")
        for row in selected:
            f.write(
                f"{row['accession']}\t{row['organism']}\t{row['length']}\t"
                f"{row['protein_name']}\t{row['pfam']}\n"
            )

    with open(args.output, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()
    size_kb = os.path.getsize(args.output) / 1024.0
    n_human = sum(1 for r in selected if "Homo sapiens" in r["organism"])
    n_no_pfam = sum(1 for r in selected if r["pfam"] == "NONE")
    n_orgs = len({r["organism"] for r in selected})
    lengths = [int(r["length"]) for r in selected]

    print(
        f"[fetch] Wrote {len(selected):,} curated dark-proteome queries -> {args.output}\n"
        f"        size={size_kb:.1f} KB, sha256={sha256}\n"
        f"        Homo sapiens={n_human:,}, no-Pfam={n_no_pfam:,}, unique_organisms={n_orgs:,}\n"
        f"        length min/median/max = {min(lengths)}/{int(statistics.median(lengths))}/{max(lengths)} aa"
    )


if __name__ == "__main__":
    main()
