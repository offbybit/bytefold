#!/usr/bin/env bash
# One-click reproducible SCOPe40 data preparation pipeline for biobit/exp01_3di.
#
# Fetches:
#   1. Foldseek Linux AVX2 static binary (mmseqs.com)
#   2. Standard Foldseek SCOPe40 2.01 benchmark lookup (steineggerlab/foldseek-analysis)
#   3. Official UC Berkeley SCOPe 2.01 40% PDB-style domain structures
#      (fallback for deprecated gwdg.de scp40pdb.tar.gz which returns 404)
#
# Exports to DRIVE_EXP_DIR/data/ (and keeps local copy in WORK_EXP_DIR/data/):
#   - scope40_aa.fasta
#   - scope40_3di.fasta
#   - scope40_meta.tsv (domain_id, class, fold, superfamily, family, length)
#   - scope40_db* (Foldseek database for Phase 2 baseline)

set -euo pipefail

DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/biobit}"
WORK_ROOT="${WORK_ROOT:-/content/work/biobit}"
DRIVE_EXP="${DRIVE_ROOT}/exp01_3di"
WORK_EXP="${WORK_ROOT}/exp01_3di"

FOLDSEEK_URL="https://mmseqs.com/foldseek/foldseek-linux-avx2.tar.gz"
SCOP_LOOKUP_URL="https://raw.githubusercontent.com/steineggerlab/foldseek-analysis/main/scopbenchmark/data/scop_lookup.fix.tsv"
SCOP_PDB_URL="https://scop.berkeley.edu/downloads/pdbstyle/pdbstyle-sel-gs-bib-40-2.01.tgz"

mkdir -p "${DRIVE_ROOT}/common" \
         "${DRIVE_EXP}/data" "${DRIVE_EXP}/bin" "${DRIVE_EXP}/src" "${DRIVE_EXP}/scripts" "${DRIVE_EXP}/results" \
         "${WORK_EXP}/data" "${WORK_EXP}/bin" "${WORK_EXP}/pdb_raw" "${WORK_EXP}/pdb_matched" "${WORK_EXP}/db" "${WORK_EXP}/tmp"

echo "=== [1/5] Fetching Foldseek AVX2 static binary ==="
FOLDSEEK_BIN="${WORK_EXP}/bin/foldseek_bin"
if [[ ! -x "${FOLDSEEK_BIN}" ]]; then
    curl -fSL "${FOLDSEEK_URL}" -o "${WORK_EXP}/bin/foldseek-linux-avx2.tar.gz"
    tar -xzf "${WORK_EXP}/bin/foldseek-linux-avx2.tar.gz" -C "${WORK_EXP}/bin/"
    cp "${WORK_EXP}/bin/foldseek/bin/foldseek" "${FOLDSEEK_BIN}"
    chmod +x "${FOLDSEEK_BIN}"
fi
cp "${FOLDSEEK_BIN}" "${DRIVE_EXP}/bin/foldseek"
chmod +x "${DRIVE_EXP}/bin/foldseek"
echo "Foldseek version: $("${FOLDSEEK_BIN}" version)"

echo "=== [2/5] Downloading SCOPe40 lookup & PDB-style domain archive ==="
LOOKUP_FILE="${WORK_EXP}/data/scop_lookup.fix.tsv"
if [[ ! -s "${LOOKUP_FILE}" ]]; then
    curl -fSL "${SCOP_LOOKUP_URL}" -o "${LOOKUP_FILE}"
fi
echo "Lookup entries: $(wc -l < "${LOOKUP_FILE}")"

PDB_TGZ="${WORK_EXP}/data/pdbstyle-sel-gs-bib-40-2.01.tgz"
if [[ ! -s "${PDB_TGZ}" ]]; then
    curl -fSL "${SCOP_PDB_URL}" -o "${PDB_TGZ}"
fi

if [[ -z "$(ls -A "${WORK_EXP}/pdb_raw" 2>/dev/null)" ]]; then
    echo "Extracting SCOPe40 PDB tarball to local work disk..."
    tar -xzf "${PDB_TGZ}" -C "${WORK_EXP}/pdb_raw"
fi

echo "=== [3/5] Matching & normalizing PDB domains against scop_lookup.fix.tsv ==="
# Normalize each PDB to single MODEL (MODEL 1 for NMR) and single chain 'A'
# (for the 49 multi-chain SCOPe genetic domains like d1o7d.1) so Foldseek createdb
# produces exact 1-to-1 entries matching the 11,211 SCOPe40 benchmark domains.
rm -rf "${WORK_EXP}/pdb_matched" && mkdir -p "${WORK_EXP}/pdb_matched"
python3 - "${LOOKUP_FILE}" "${WORK_EXP}/pdb_raw" "${WORK_EXP}/pdb_matched" <<'PYEOF'
import os, sys

lookup_path, raw_dir, matched_dir = sys.argv[1], sys.argv[2], sys.argv[3]

lookup_ids = []
with open(lookup_path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        did = line.split("\t")[0].strip()
        lookup_ids.append(did)
lookup_set = set(lookup_ids)

# Index all .ent / .pdb files under raw_dir by stem
found_files = {}
for root, _, files in os.walk(raw_dir):
    for fn in files:
        if fn.endswith(".ent") or fn.endswith(".pdb"):
            stem = fn.rsplit(".", 1)[0]
            if stem in lookup_set and stem not in found_files:
                found_files[stem] = os.path.join(root, fn)

missing_pdb = [did for did in lookup_ids if did not in found_files]
nmr_trimmed = 0
multichain_merged = 0

for did, src in found_files.items():
    dst = os.path.join(matched_dir, f"{did}.pdb")
    chains_seen = set()
    has_model = False
    out_lines = []
    with open(src, "r", encoding="utf-8", errors="ignore") as fin:
        for line in fin:
            rec = line[:6].strip()
            if rec == "MODEL":
                has_model = True
                continue
            if rec == "ENDMDL":
                break
            if rec == "TER":
                continue
            if rec in ("ATOM", "HETATM") and len(line) >= 22:
                chains_seen.add(line[21])
                line = line[:21] + "A" + line[22:]
            out_lines.append(line)
    if has_model:
        nmr_trimmed += 1
    if len(chains_seen) > 1:
        multichain_merged += 1
    with open(dst, "w", encoding="utf-8") as fout:
        fout.writelines(out_lines)

print(f"Lookup total      : {len(lookup_ids)}")
print(f"Matched PDB files : {len(found_files)}")
print(f"Missing PDB files : {len(missing_pdb)}")
print(f"NMR MODEL-1 trim  : {nmr_trimmed}")
print(f"Multi-chain merge : {multichain_merged}")
if missing_pdb:
    print(f"Sample missing    : {missing_pdb[:10]}")
PYEOF

echo "=== [4/5] Building Foldseek DB and exporting AA + 3Di FASTA ==="
DB_PREFIX="${WORK_EXP}/db/scope40"
rm -f "${DB_PREFIX}"*
"${FOLDSEEK_BIN}" createdb "${WORK_EXP}/pdb_matched" "${DB_PREFIX}" --threads "$(nproc)" -v 2

# Export AA FASTA
"${FOLDSEEK_BIN}" convert2fasta "${DB_PREFIX}" "${WORK_EXP}/data/raw_aa.fasta" -v 2

# Export 3Di FASTA (link header DB to _ss DB)
"${FOLDSEEK_BIN}" lndb "${DB_PREFIX}_h" "${DB_PREFIX}_ss_h" -v 2
"${FOLDSEEK_BIN}" convert2fasta "${DB_PREFIX}_ss" "${WORK_EXP}/data/raw_3di.fasta" -v 2

echo "=== [5/5] Exporting clean scope40_aa.fasta, scope40_3di.fasta, scope40_meta.tsv & validating ==="
python3 - "${LOOKUP_FILE}" "${WORK_EXP}/data/raw_aa.fasta" "${WORK_EXP}/data/raw_3di.fasta" "${WORK_EXP}/data" <<'PYEOF'
import os, sys
from collections import Counter

lookup_path, raw_aa_path, raw_3di_path, out_dir = sys.argv[1:5]

def read_fasta(path):
    seqs = {}
    cur_id = None
    buf = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    seqs[cur_id] = "".join(buf)
                hdr = line[1:].split()[0]
                # Strip .pdb / .ent suffix if present
                if hdr.endswith(".pdb") or hdr.endswith(".ent"):
                    hdr = hdr.rsplit(".", 1)[0]
                cur_id = hdr
                buf = []
            else:
                buf.append(line)
        if cur_id is not None:
            seqs[cur_id] = "".join(buf)
    return seqs

lookup = []
with open(lookup_path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        did, fam = parts[0].strip(), parts[1].strip()
        lookup.append((did, fam))

aa_seqs = read_fasta(raw_aa_path)
di_seqs = read_fasta(raw_3di_path)

aa_out = os.path.join(out_dir, "scope40_aa.fasta")
di_out = os.path.join(out_dir, "scope40_3di.fasta")
meta_out = os.path.join(out_dir, "scope40_meta.tsv")

missing_3di = 0
len_mismatch = 0
kept_records = []

with open(aa_out, "w", encoding="utf-8") as faa, \
     open(di_out, "w", encoding="utf-8") as fdi, \
     open(meta_out, "w", encoding="utf-8") as fmeta:
    fmeta.write("domain_id\tclass\tfold\tsuperfamily\tfamily\tlength\n")
    for did, fam in lookup:
        aa = aa_seqs.get(did, "")
        di = di_seqs.get(did, "")
        if not aa or not di:
            missing_3di += 1
            continue
        if len(aa) != len(di):
            len_mismatch += 1
            continue
        parts = fam.split(".")
        cls = parts[0]
        fold = ".".join(parts[:2])
        sf = ".".join(parts[:3])
        faa.write(f">{did}\n{aa}\n")
        fdi.write(f">{did}\n{di}\n")
        fmeta.write(f"{did}\t{cls}\t{fold}\t{sf}\t{fam}\t{len(aa)}\n")
        kept_records.append((did, cls, fold, sf, fam, len(aa)))

sf_counts = Counter(r[3] for r in kept_records)
total_sfs = len(sf_counts)
rare_sfs = sum(1 for c in sf_counts.values() if c <= 5)
rare_sf_domains = sum(c for c in sf_counts.values() if c <= 5)

print("========================================")
print(" SCOPe40 Data Validation Statistics")
print("========================================")
print(f"1. 总条目数 (Total valid domains)           : {len(kept_records)} (lookup={len(lookup)})")
print(f"2. 缺失 3Di 条目数 (Missing/empty 3Di)      : {missing_3di} (AA/3Di length mismatch: {len_mismatch})")
print(f"3. 成员数 <= 5 的长尾 Superfamily 占比      : {rare_sfs}/{total_sfs} = {100.0 * rare_sfs / total_sfs:.2f}% (按 Superfamily 计); {rare_sf_domains}/{len(kept_records)} = {100.0 * rare_sf_domains / len(kept_records):.2f}% (按结构域条目计)")
print("========================================")
PYEOF

echo "Syncing key outputs to ${DRIVE_EXP}/data/ ..."
cp "${WORK_EXP}/data/scope40_aa.fasta" \
   "${WORK_EXP}/data/scope40_3di.fasta" \
   "${WORK_EXP}/data/scope40_meta.tsv" \
   "${WORK_EXP}/data/scop_lookup.fix.tsv" \
   "${DRIVE_EXP}/data/"

echo "Done! Phase 1 data setup completed successfully."
