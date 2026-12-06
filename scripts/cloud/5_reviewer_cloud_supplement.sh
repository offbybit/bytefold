#!/usr/bin/env bash
# ==============================================================================
# Stage 5 (v1.3.2 Reviewer Cloud Supplement — Reusing Mounted 2 TB /data Volume)
#
# Strictly READ-ONLY against all existing /data/raw, /data/index, /data/models,
# and /data/results artifacts. Writes ALL new outputs exclusively to:
#   /data/results_v1.3.2_supp/
#
# Sub-steps (each independently checkpointed via .done files):
#   5.0 Preflight read-only /data asset self-check (fail-fast before billing)
#   5.1 Foldseek official low-memory modes (--sort-by-structure-bits 0,
#       --prefilter-mode 1, and combined) on 66.7M (q100) & 241.1M (q10)
#   5.2 66.7M Iso-Recall Pareto points: Foldseek -s 4.0 & -s 5.5 (q100)
#   5.3 True End-to-End (ByteFold --low-mem -> createsubdb -> structurealign)
#       inside systemd-run cgroup v2 MemoryMax=8G & 16G (MemorySwapMax=0)
#       on 66.7M (q100) & 241.1M (q20)
#   5.4 AFDB 1,000,000-protein multi-domain FP32 vs 4x2-bit quantization ablation
#   5.5 Batch latency (q=1,10,100 default & --low-mem) + pure-AVX2 (-mno-avx512f
#       -mavx2) t=64 & taskset 8-core + MSB N_survivors telemetry (66.7M & 241.1M)
#   5.6 Dark-proteome Foldseek overlap audit on 66.7M AFDB50 (Top-10 -s 9.5 & 164 -s 7.5)
#   5.7 Package /data/results_v1.3.2_supp.tar.gz + MANIFEST_SHA256.txt + .sha256
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=lib_telemetry.sh
source "${SCRIPT_DIR}/lib_telemetry.sh"

DATA_DIR="${DATA_DIR:-/data}"
OLD_RES_DIR="${OLD_RES_DIR:-${DATA_DIR}/results}"
OUT_DIR="${OUT_DIR:-${DATA_DIR}/results_v1.3.2_supp}"
STATE_DIR="${OUT_DIR}/state"
LOG_DIR="${OUT_DIR}/logs"
WORK_DIR="${WORK_DIR:-${DATA_DIR}/work_v1.3.2_supp}"

FOLDSEEK_BIN="${FOLDSEEK_BIN:-${DATA_DIR}/tools/foldseek/bin/foldseek}"
MODEL_BENC="${MODEL_BENC:-${DATA_DIR}/models/bytefold_d512.benc}"
ANCHORS_4B="${ANCHORS_4B:-${DATA_DIR}/models/scope40_anc1024_4b.cbin}"

# Auto-detect 66.7M AFDB50 & 241.1M Full AFDB paths
RAW_54M="${RAW_54M:-${DATA_DIR}/raw/afdb50/afdb50}"
IDX_54M="${IDX_54M:-${DATA_DIR}/index/afdb50}"
CBIN_54M="${CBIN_54M:-${IDX_54M}/afdb50.cbin}"
IDMAP_54M="${IDMAP_54M:-${IDX_54M}/afdb50.idmap}"

if [[ -z "${RAW_214M:-}" ]]; then
    if [[ -f "${DATA_DIR}/raw/afdb214m/afdb214m.index" ]]; then
        RAW_214M="${DATA_DIR}/raw/afdb214m/afdb214m"
    else
        RAW_214M="${DATA_DIR}/raw/afdb/afdb"
    fi
fi
if [[ -z "${IDX_214M:-}" ]]; then
    if [[ -f "${DATA_DIR}/index/afdb214m/afdb214m.cbin" ]]; then
        IDX_214M="${DATA_DIR}/index/afdb214m"
        CBIN_214M="${CBIN_214M:-${IDX_214M}/afdb214m.cbin}"
        IDMAP_214M="${IDMAP_214M:-${IDX_214M}/afdb214m.idmap}"
    else
        IDX_214M="${DATA_DIR}/index/afdb"
        CBIN_214M="${CBIN_214M:-${IDX_214M}/afdb.cbin}"
        IDMAP_214M="${IDMAP_214M:-${IDX_214M}/afdb.idmap}"
    fi
else
    CBIN_214M="${CBIN_214M:-${IDX_214M}/afdb214m.cbin}"
    IDMAP_214M="${IDMAP_214M:-${IDX_214M}/afdb214m.idmap}"
fi

# Existing Stage 1-3 query & truth artifacts (read-only)
Q100_IDS_54M="${IDX_54M}/q100_fs_ids.txt"
Q100_CBIN_54M="${IDX_54M}/q100_4b.cbin"
Q100_AA_54M="${IDX_54M}/q100_aa.fa"
Q100_DI_54M="${IDX_54M}/q100_3di.fa"
TRUTH_54M_GZ="${OLD_RES_DIR}/foldseek_baseline_54m.tsv.gz"

Q10_IDS_214M="${IDX_214M}/q10_fs_ids.txt"
Q50_AA_214M="${IDX_214M}/q50_aa.fa"
Q50_DI_214M="${IDX_214M}/q50_3di.fa"
Q100_AA_214M="${IDX_214M}/q100_aa.fa"
Q100_DI_214M="${IDX_214M}/q100_3di.fa"
Q1000_AA_214M="${IDX_214M}/q1000_aa.fa"
Q1000_DI_214M="${IDX_214M}/q1000_3di.fa"

DARK_WORK_DIR="${DARK_WORK_DIR:-${DATA_DIR}/dark_proteome}"
DARK_RUN_NAME="${DARK_RUN_NAME:-dark_proteome_v1}"
DARK_Q_DB="${DARK_WORK_DIR}/${DARK_RUN_NAME}_query_db"
DARK_VERIFIED_GZ="${OLD_RES_DIR}/dark_proteome_verified_alignments.tsv.gz"

# Tunables
MAX_THREADS="${MAX_THREADS:-$(nproc)}"
CASCADE_C="${CASCADE_C:-40000}"
TOPK="${TOPK:-500}"
TIMEOUT_S="${TIMEOUT_S:-1800}"
HELPER_PY="${SCRIPT_DIR}/supp5_helpers.py"
TIME_BIN="/usr/bin/time"
BUNDLE_TGZ="${DATA_DIR}/results_v1.3.2_supp.tar.gz"

mkdir -p "$OUT_DIR" "$STATE_DIR" "$LOG_DIR" "$WORK_DIR"

# ==============================================================================
# Sub-step 5.0: Read-Only /data Asset Preflight Self-Check (Fail-Fast)
# ==============================================================================
echo "========================================================================"
echo "[Stage 5.0] Preflight read-only /data asset self-check..."
echo "========================================================================"
MISSING=0
check_file() {
    local label="$1" path="$2"
    if [[ -e "$path" ]]; then
        echo "  [OK]   ${label}: ${path}"
    else
        echo "  [MISS] ${label}: ${path}" >&2
        MISSING=$((MISSING + 1))
    fi
}

check_file "time binary"           "$TIME_BIN"
check_file "foldseek binary"       "$FOLDSEEK_BIN"
check_file "supp5_helpers.py"      "$HELPER_PY"
check_file "model .benc"           "$MODEL_BENC"
check_file "1024 anchors .cbin"    "$ANCHORS_4B"
check_file "66.7M raw index"       "${RAW_54M}.index"
check_file "66.7M raw _ss"         "${RAW_54M}_ss.index"
check_file "66.7M raw _h"          "${RAW_54M}_h.index"
check_file "66.7M raw _ca"         "${RAW_54M}_ca.index"
check_file "66.7M .cbin"           "$CBIN_54M"
check_file "66.7M .idmap"          "$IDMAP_54M"
check_file "66.7M q100_fs_ids"     "$Q100_IDS_54M"
check_file "66.7M q100_4b.cbin"    "$Q100_CBIN_54M"
check_file "66.7M truth tsv.gz"    "$TRUTH_54M_GZ"
check_file "241.1M raw index"      "${RAW_214M}.index"
check_file "241.1M raw _ss"        "${RAW_214M}_ss.index"
check_file "241.1M raw _h"         "${RAW_214M}_h.index"
check_file "241.1M raw _ca"        "${RAW_214M}_ca.index"
check_file "241.1M .cbin"          "$CBIN_214M"
check_file "241.1M .idmap"         "$IDMAP_214M"
check_file "241.1M q10_fs_ids"     "$Q10_IDS_214M"
check_file "241.1M q50_aa.fa"      "$Q50_AA_214M"
check_file "241.1M q50_3di.fa"     "$Q50_DI_214M"
check_file "dark verified tsv.gz"  "$DARK_VERIFIED_GZ"

if [[ "$MISSING" -gt 0 ]]; then
    echo "ERROR: ${MISSING} required /data asset(s) missing. Aborting immediately!" >&2
    exit 1
fi

FS_VER="$("$FOLDSEEK_BIN" version 2>/dev/null | head -n 1 || echo unknown)"
echo "  [INFO] Foldseek version: ${FS_VER}"
if [[ "$FS_VER" != 13c1b67* ]]; then
    echo "  [WARN] Foldseek commit (${FS_VER}) differs from expected 13c1b67*!" >&2
fi

# Build native ByteFold binaries + audit 0-multiply
echo "[Stage 5.0] Compiling ByteFold C99 binaries (with --survivor-log & --dump-fp32) + ISA audit..."
make -C "$REPO_DIR" all >/dev/null
make -C "$REPO_DIR" audit > "${OUT_DIR}/native_isa_audit.log" 2>&1
ENC_BIN="${REPO_DIR}/bin/bytefold_encode_db"
SRC_BIN="${REPO_DIR}/bin/bytefold_cascade_search"

# Build pure-AVX2 binary (-mno-avx512f -mavx2) for Sub-step 5.5 + audit 0-multiply
AVX2_SRC_BIN="${WORK_DIR}/bytefold_cascade_search_avx2"
gcc -O3 -mno-avx512f -mavx2 -mpopcnt -std=c99 -D_FILE_OFFSET_BITS=64 \
    -Wall -Wextra -Wconversion -Wsign-conversion -Werror -fopenmp \
    -I"${REPO_DIR}/src" "${REPO_DIR}/src/biobit_cascade_search.c" -o "$AVX2_SRC_BIN"
"${REPO_DIR}/scripts/audit_isa.sh" "$AVX2_SRC_BIN" biobit_cascade_search_one_query > "${OUT_DIR}/avx2_isa_audit.log" 2>&1
echo "  [OK]   Native & pure-AVX2 binaries compiled and passed 0-multiply ISA audit."

if [[ ! -f "${STATE_DIR}/5_0_sysinfo.done" ]]; then
    collect_sysinfo "${OUT_DIR}/sysinfo" "$REPO_DIR" "$DATA_DIR" "$FOLDSEEK_BIN"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "${STATE_DIR}/5_0_sysinfo.done"
fi

# Safe /usr/bin/time -v parser (returns zeros if file missing/empty after kill)
safe_time_fields() {
    local tfile="$1"
    if [[ -s "$tfile" ]]; then
        parse_time_v_fields "$tfile"
    else
        echo "0.000000 0.0000 0 0"
    fi
}

# Helper: detect systemd-run cgroup v2 capability
detect_systemd_run() {
    if ! command -v systemd-run >/dev/null 2>&1; then
        echo "NONE"; return
    fi
    if [[ "$(id -u)" -eq 0 ]]; then
        if systemd-run --scope -p MemoryMax=16G -p MemorySwapMax=0 true >/dev/null 2>&1; then
            echo "DIRECT"; return
        fi
    elif command -v sudo >/dev/null 2>&1; then
        if sudo -n systemd-run --scope -p MemoryMax=16G -p MemorySwapMax=0 true >/dev/null 2>&1; then
            echo "SUDO"; return
        fi
    fi
    echo "UNAVAILABLE"
}

# Populate global CG_PREFIX array for external exec (safe to pass to /usr/bin/time)
set_cg_prefix() {
    local mode="$1" cap="$2"
    if [[ "$mode" == "DIRECT" ]]; then
        CG_PREFIX=(systemd-run --scope -p "MemoryMax=${cap}" -p MemorySwapMax=0 --)
    elif [[ "$mode" == "SUDO" ]]; then
        CG_PREFIX=(sudo -n systemd-run --scope -p "MemoryMax=${cap}" -p MemorySwapMax=0 --)
    else
        CG_PREFIX=()
    fi
}

make_subdb() {
    local ids="$1" raw="$2" dst="$3"
    rm -f "${dst}" "${dst}".* "${dst}"_*
    "$FOLDSEEK_BIN" createsubdb "$ids" "$raw" "$dst" >/dev/null
    "$FOLDSEEK_BIN" createsubdb "$ids" "${raw}_ss" "${dst}_ss" >/dev/null
    "$FOLDSEEK_BIN" createsubdb "$ids" "${raw}_h" "${dst}_h" >/dev/null
    if [[ -f "${raw}_ca.index" ]]; then
        "$FOLDSEEK_BIN" createsubdb "$ids" "${raw}_ca" "${dst}_ca" >/dev/null
    fi
}

slice_fasta_pair() {
    local aa_in="$1" di_in="$2" aa_out="$3" di_out="$4" lim="$5"
    python3 - "$aa_in" "$di_in" "$aa_out" "$di_out" "$lim" <<'PYEOF'
import sys
aa_in, di_in, aa_out, di_out, n = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
def take(src, dst, k):
    c = 0
    with open(src, "r", encoding="utf-8") as fi, open(dst, "w", encoding="utf-8") as fo:
        for line in fi:
            if line.startswith(">"):
                c += 1
                if c > k: break
            if c <= k: fo.write(line)
    assert c >= k, f"Only {c} records in {src} (needed {k})"
take(aa_in, aa_out, n)
take(di_in, di_out, n)
PYEOF
}

# Build shared query subdbs once in WORK_DIR
Q100_FSDB_54M="${WORK_DIR}/q100_54m_db"
[[ -f "${Q100_FSDB_54M}.index" ]] || make_subdb "$Q100_IDS_54M" "$RAW_54M" "$Q100_FSDB_54M"
Q10_FSDB_214M="${WORK_DIR}/q10_214m_db"
[[ -f "${Q10_FSDB_214M}.index" ]] || make_subdb "$Q10_IDS_214M" "$RAW_214M" "$Q10_FSDB_214M"

# ==============================================================================
# Sub-step 5.1: Foldseek Official Low-Memory Modes (66.7M q100 & 241.1M q10)
# ==============================================================================
DONE_51="${STATE_DIR}/5_1_foldseek_lowmem.done"
if [[ ! -f "$DONE_51" ]]; then
    echo "========================================================================"
    echo "[Stage 5.1] Foldseek low-memory modes on 66.7M (q100) & 241.1M (q10)..."
    echo "========================================================================"
    W51="${WORK_DIR}/s51_fs_lowmem"
    rm -rf "$W51"; mkdir -p "$W51"

    # --- 5.1a: 66.7M AFDB50 (q100, -s 9.5, timeout 1800s) ---
    J51A="${W51}/fs_lowmem_66m.jsonl"; : > "$J51A"
    for SPEC in \
        "sort0:--sort-by-structure-bits 0" \
        "pmode1:--prefilter-mode 1" \
        "sort0_pmode1:--sort-by-structure-bits 0 --prefilter-mode 1"
    do
        TAG="${SPEC%%:*}"
        EXTRA="${SPEC#*:}"
        echo "  [5.1a] 66.7M Foldseek -s 9.5 ${EXTRA}..."
        MTMP="${W51}/tmp_66m_${TAG}"; MALN="${W51}/aln_66m_${TAG}"; MTSV="${W51}/hits_66m_${TAG}.tsv"
        MTIME="${LOG_DIR}/5_1a_fs_66m_${TAG}.time"
        mkdir -p "$MTMP"
        set +e
        # shellcheck disable=SC2086
        "$TIME_BIN" -v -o "$MTIME" \
            timeout --signal=TERM --kill-after=30 "$TIMEOUT_S" \
            "$FOLDSEEK_BIN" search "$Q100_FSDB_54M" "$RAW_54M" "$MALN" "$MTMP" \
            -s 9.5 -a 1 --threads "$MAX_THREADS" --max-seqs 1000 $EXTRA \
            > "${LOG_DIR}/5_1a_fs_66m_${TAG}.log" 2>&1
        RC=$?
        set -e
        read -r W_S RSS_MB MAJ MIN < <(safe_time_fields "$MTIME")
        EVAL_JSON='{}'
        if [[ "$RC" -eq 0 ]]; then
            "$FOLDSEEK_BIN" convertalis "$Q100_FSDB_54M" "$RAW_54M" "$MALN" "$MTSV" \
                --threads "$MAX_THREADS" \
                --format-output "query,target,fident,alnlen,evalue,bits,alntmscore,qtmscore,ttmscore" >/dev/null
            EVAL_JSON="$(python3 "$HELPER_PY" eval-hits "$MTSV" "$TRUTH_54M_GZ" --ks 100,500,1000)"
        fi
        python3 - "$TAG" "$EXTRA" "$RC" "$W_S" "$RSS_MB" "$MAJ" "$TIMEOUT_S" "$EVAL_JSON" >> "$J51A" <<'PYEOF'
import json, sys
tag, flags, rc = sys.argv[1], sys.argv[2], int(sys.argv[3])
w, rss, maj, tout, ev = float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), json.loads(sys.argv[8])
st = "ok" if rc == 0 else ("timeout" if rc == 124 else ("oom_killed" if rc == 137 else f"failed_rc{rc}"))
print(json.dumps({
    "mode": tag, "flags": flags, "status": st, "exit_code": rc,
    "timeout_s": tout, "wall_s": round(w, 3), "peak_rss_mb": round(rss, 2),
    "peak_rss_gib": round(rss / 1024.0, 2), "major_page_faults": maj, "eval": ev,
}))
PYEOF
        rm -rf "$MTMP" "${MALN}"* "$MTSV"
    done
    python3 - "$J51A" "${OUT_DIR}/foldseek_lowmem_66m.json" "$FS_VER" "$MAX_THREADS" <<'PYEOF'
import json, sys
runs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
out = {"dataset": "afdb50_66.7m", "n_queries": 100, "threads": int(sys.argv[4]),
       "foldseek_version": sys.argv[3], "sensitivity": 9.5, "runs": runs}
open(sys.argv[2], "w").write(json.dumps(out, indent=2))
print(f"[5.1a] Wrote {sys.argv[2]}")
PYEOF

    # --- 5.1b: 241.1M Full AFDB (q10, -s 9.5, timeout 1800s; smart short-circuit if both single modes fail) ---
    J51B="${W51}/fs_lowmem_214m.jsonl"; : > "$J51B"
    SINGLE_FAILS=0
    for SPEC in \
        "sort0:--sort-by-structure-bits 0" \
        "pmode1:--prefilter-mode 1" \
        "sort0_pmode1:--sort-by-structure-bits 0 --prefilter-mode 1"
    do
        TAG="${SPEC%%:*}"
        EXTRA="${SPEC#*:}"
        if [[ "$TAG" == "sort0_pmode1" && "$SINGLE_FAILS" -ge 2 ]]; then
            echo "  [5.1b] Skipping combined mode (both single low-mem modes already hit timeout/OOM)."
            python3 - "$TAG" "$EXTRA" "$TIMEOUT_S" >> "$J51B" <<'PYEOF'
import json, sys
print(json.dumps({"mode": sys.argv[1], "flags": sys.argv[2], "status": "skipped_both_singles_failed",
                  "timeout_s": int(sys.argv[3])}))
PYEOF
            continue
        fi
        echo "  [5.1b] 241.1M Foldseek -s 9.5 ${EXTRA} (q10, timeout=${TIMEOUT_S}s)..."
        MTMP="${W51}/tmp_214m_${TAG}"; MALN="${W51}/aln_214m_${TAG}"
        MTIME="${LOG_DIR}/5_1b_fs_214m_${TAG}.time"
        mkdir -p "$MTMP"
        set +e
        # shellcheck disable=SC2086
        "$TIME_BIN" -v -o "$MTIME" \
            timeout --signal=TERM --kill-after=30 "$TIMEOUT_S" \
            "$FOLDSEEK_BIN" search "$Q10_FSDB_214M" "$RAW_214M" "$MALN" "$MTMP" \
            -s 9.5 -a 1 --threads "$MAX_THREADS" --max-seqs 1000 $EXTRA \
            > "${LOG_DIR}/5_1b_fs_214m_${TAG}.log" 2>&1
        RC=$?
        set -e
        read -r W_S RSS_MB MAJ MIN < <(safe_time_fields "$MTIME")
        if [[ "$RC" -ne 0 && "$TAG" != "sort0_pmode1" ]]; then
            SINGLE_FAILS=$((SINGLE_FAILS + 1))
        fi
        python3 - "$TAG" "$EXTRA" "$RC" "$W_S" "$RSS_MB" "$MAJ" "$TIMEOUT_S" >> "$J51B" <<'PYEOF'
import json, sys
tag, flags, rc = sys.argv[1], sys.argv[2], int(sys.argv[3])
w, rss, maj, tout = float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
st = "ok" if rc == 0 else ("timeout" if rc == 124 else ("oom_killed" if rc == 137 else f"failed_rc{rc}"))
print(json.dumps({
    "mode": tag, "flags": flags, "status": st, "exit_code": rc,
    "timeout_s": tout, "wall_s": round(w, 3), "peak_rss_mb": round(rss, 2),
    "peak_rss_gib": round(rss / 1024.0, 2), "major_page_faults": maj,
}))
PYEOF
        rm -rf "$MTMP" "${MALN}"*
    done
    python3 - "$J51B" "${OUT_DIR}/foldseek_lowmem_214m.json" "$FS_VER" "$MAX_THREADS" <<'PYEOF'
import json, sys
runs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
out = {"dataset": "afdb_full_241.1m", "n_queries": 10, "threads": int(sys.argv[4]),
       "foldseek_version": sys.argv[3], "sensitivity": 9.5, "runs": runs}
open(sys.argv[2], "w").write(json.dumps(out, indent=2))
print(f"[5.1b] Wrote {sys.argv[2]}")
PYEOF

    rm -rf "$W51"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$DONE_51"
else
    echo "[Stage 5.1] Already done, skipping."
fi

# ==============================================================================
# Sub-step 5.2: 66.7M Iso-Recall Pareto Points (Foldseek -s 4.0 & -s 5.5)
# ==============================================================================
DONE_52="${STATE_DIR}/5_2_isorecall_66m.done"
if [[ ! -f "$DONE_52" ]]; then
    echo "========================================================================"
    echo "[Stage 5.2] 66.7M Iso-Recall Pareto: Foldseek -s 4.0 & -s 5.5 (q100)..."
    echo "========================================================================"
    W52="${WORK_DIR}/s52_isorecall"
    rm -rf "$W52"; mkdir -p "$W52"
    J52="${W52}/isorecall.jsonl"; : > "$J52"

    for SENS in 4.0 5.5; do
        TAG="s${SENS/./p}"
        echo "  [5.2] 66.7M Foldseek -s ${SENS}..."
        MTMP="${W52}/tmp_${TAG}"; MALN="${W52}/aln_${TAG}"; MTSV="${W52}/hits_${TAG}.tsv"
        MTIME="${LOG_DIR}/5_2_fs_66m_${TAG}.time"
        mkdir -p "$MTMP"
        set +e
        "$TIME_BIN" -v -o "$MTIME" \
            timeout --signal=TERM --kill-after=30 "$TIMEOUT_S" \
            "$FOLDSEEK_BIN" search "$Q100_FSDB_54M" "$RAW_54M" "$MALN" "$MTMP" \
            -s "$SENS" -a 1 --threads "$MAX_THREADS" --max-seqs 1000 \
            > "${LOG_DIR}/5_2_fs_66m_${TAG}.log" 2>&1
        RC=$?
        set -e
        read -r W_S RSS_MB MAJ MIN < <(safe_time_fields "$MTIME")
        EVAL_JSON='{}'
        if [[ "$RC" -eq 0 ]]; then
            "$FOLDSEEK_BIN" convertalis "$Q100_FSDB_54M" "$RAW_54M" "$MALN" "$MTSV" \
                --threads "$MAX_THREADS" \
                --format-output "query,target,fident,alnlen,evalue,bits,alntmscore,qtmscore,ttmscore" >/dev/null
            EVAL_JSON="$(python3 "$HELPER_PY" eval-hits "$MTSV" "$TRUTH_54M_GZ" --ks 100,500,1000)"
        fi
        python3 - "$SENS" "$RC" "$W_S" "$RSS_MB" "$MAJ" "$EVAL_JSON" >> "$J52" <<'PYEOF'
import json, sys
s, rc, w, rss, maj, ev = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), json.loads(sys.argv[6])
print(json.dumps({
    "method": f"foldseek_s{s}", "sensitivity": s,
    "status": "ok" if rc == 0 else f"failed_rc{rc}", "exit_code": rc,
    "wall_s": round(w, 3), "ms_per_query": round(w * 1000.0 / 100.0, 2),
    "peak_rss_mb": round(rss, 2), "peak_rss_gib": round(rss / 1024.0, 2),
    "major_page_faults": maj, "eval": ev,
}))
PYEOF
        rm -rf "$MTMP" "${MALN}"* "$MTSV"
    done
    python3 - "$J52" "${OUT_DIR}/foldseek_isorecall_66m.json" "$FS_VER" "$MAX_THREADS" <<'PYEOF'
import json, sys
runs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
open(sys.argv[2], "w").write(json.dumps({
    "dataset": "afdb50_66.7m", "n_queries": 100, "threads": int(sys.argv[4]),
    "foldseek_version": sys.argv[3], "runs": runs
}, indent=2))
print(f"[5.2] Wrote {sys.argv[2]}")
PYEOF
    rm -rf "$W52"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$DONE_52"
else
    echo "[Stage 5.2] Already done, skipping."
fi

# ==============================================================================
# Sub-step 5.3: True End-to-End (Stage-1 --low-mem -> createsubdb -> structurealign)
#               inside systemd-run cgroup v2 MemoryMax=8G & 16G (MemorySwapMax=0)
# ==============================================================================
DONE_53="${STATE_DIR}/5_3_true_e2e_cgroup.done"
if [[ ! -f "$DONE_53" ]]; then
    echo "========================================================================"
    echo "[Stage 5.3] True E2E cgroup MemoryMax=8G & 16G (66.7M q100 & 241.1M q20)..."
    echo "========================================================================"
    CG_MODE="$(detect_systemd_run)"
    echo "  [5.3] cgroup probe mode: ${CG_MODE}"
    W53="${WORK_DIR}/s53_e2e_cg"
    rm -rf "$W53"; mkdir -p "$W53"

    # Prepare 241.1M q20 FASTA + 4-bit .cbin + Foldseek query subdb
    Q20_AA_214="${W53}/q20_214m_aa.fa"
    Q20_DI_214="${W53}/q20_214m_3di.fa"
    Q20_CBIN_214="${W53}/q20_214m_4b.cbin"
    slice_fasta_pair "$Q50_AA_214M" "$Q50_DI_214M" "$Q20_AA_214" "$Q20_DI_214" 20
    "$ENC_BIN" "$MODEL_BENC" "$Q20_AA_214" "$Q20_DI_214" "$Q20_CBIN_214" 4 -t "$MAX_THREADS" >/dev/null
    Q20_IDS_214="${W53}/q20_214m_fs_ids.txt"
    python3 - "$HELPER_PY" "$Q20_AA_214" "$RAW_214M" "$Q20_IDS_214" <<'PYEOF'
import importlib.util, sys
spec = importlib.util.spec_from_file_location("h", sys.argv[1])
h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
toks = set()
with open(sys.argv[2]) as f:
    for line in f:
        if line.startswith(">"): toks.add(line[1:].strip().split()[0])
m = h.map_tokens_to_fs_ids(sys.argv[3], toks)
ids = sorted({m[t] if t in m else m[h.extract_acc(t)] for t in toks if (t in m or h.extract_acc(t) in m)})
with open(sys.argv[4], "w") as f:
    for i in ids: f.write(f"{i}\n")
print(f"[5.3] Mapped {len(ids)}/{len(toks)} q20 241.1M Foldseek query IDs")
PYEOF
    Q20_FSDB_214="${W53}/q20_214m_db"
    make_subdb "$Q20_IDS_214" "$RAW_214M" "$Q20_FSDB_214"

    J53="${W53}/e2e_cg.jsonl"; : > "$J53"

    run_e2e_case() {
        local ds="$1" nq="$2" q_cbin="$3" db_cbin="$4" db_idmap="$5" q_fsdb="$6" raw_db="$7" cap="$8"
        local cdir="${W53}/${ds}_${cap}"
        rm -rf "$cdir"; mkdir -p "$cdir"
        local s1_tsv="${cdir}/s1.tsv" s1_t="${LOG_DIR}/5_3_${ds}_${cap}_s1.time"
        local map_t="${LOG_DIR}/5_3_${ds}_${cap}_subdb.time"
        local s2_t="${LOG_DIR}/5_3_${ds}_${cap}_s2.time"
        local tids="${cdir}/t_ids.txt" pref="${cdir}/bf_pref" tsub="${cdir}/t_sub" aln="${cdir}/aln" aln_tsv="${cdir}/aln.tsv"

        echo "  [5.3] E2E ${ds} (q=${nq}) under MemoryMax=${cap}, MemorySwapMax=0..."
        drop_page_cache "${cdir}/drop.log" || true
        local -a CG_PREFIX=()
        set_cg_prefix "$CG_MODE" "$cap"

        # Step A: ByteFold Stage-1 --low-mem
        set +e
        "$TIME_BIN" -v -o "$s1_t" \
            "${CG_PREFIX[@]}" \
            "$SRC_BIN" "$q_cbin" "$db_cbin" "$s1_tsv" "$TOPK" "$CASCADE_C" \
            -t "$MAX_THREADS" --low-mem --idmap "$db_idmap" \
            > "${LOG_DIR}/5_3_${ds}_${cap}_s1.log" 2>&1
        local rc1=$?
        set -e
        read -r w1 r1 maj1 _ < <(safe_time_fields "$s1_t")

        local rc2=-1 w2=0 r2=0 maj2=0
        local rc3=-1 w3=0 r3=0 maj3=0
        local n_aligned=0
        if [[ "$rc1" -eq 0 ]]; then
            # Step B: Build prefilter DB + createsubdb inside the SAME cgroup cap
            set +e
            "$TIME_BIN" -v -o "$map_t" \
                "${CG_PREFIX[@]}" \
                bash -c '
                    set -euo pipefail
                    python3 "$1" build-pref "$2" "$3" "$4" "$5" "$6" "$7"
                    "$8" createsubdb "$6" "$5" "$9" >/dev/null
                    "$8" createsubdb "$6" "${5}_ss" "${9}_ss" >/dev/null
                    "$8" createsubdb "$6" "${5}_h" "${9}_h" >/dev/null
                    "$8" createsubdb "$6" "${5}_ca" "${9}_ca" >/dev/null
                ' _ "$HELPER_PY" "$s1_tsv" "$TOPK" "$q_fsdb" "$raw_db" "$tids" "$pref" "$FOLDSEEK_BIN" "$tsub" \
                > "${LOG_DIR}/5_3_${ds}_${cap}_subdb.log" 2>&1
            rc2=$?
            set -e
            read -r w2 r2 maj2 _ < <(safe_time_fields "$map_t")
        fi

        if [[ "$rc1" -eq 0 && "$rc2" -eq 0 ]]; then
            # Step C: Foldseek Stage-2 structurealign + convertalis inside the SAME cgroup cap
            set +e
            "$TIME_BIN" -v -o "$s2_t" \
                "${CG_PREFIX[@]}" \
                bash -c '
                    set -euo pipefail
                    "$1" structurealign "$2" "$3" "$4" "$5" --alignment-type 2 -a 1 --threads "$6" >/dev/null
                    "$1" convertalis "$2" "$3" "$5" "$7" --threads "$6" \
                        --format-output "query,target,fident,alnlen,evalue,bits,alntmscore,qtmscore,ttmscore,lddt" >/dev/null
                ' _ "$FOLDSEEK_BIN" "$q_fsdb" "$tsub" "$pref" "$aln" "$MAX_THREADS" "$aln_tsv" \
                > "${LOG_DIR}/5_3_${ds}_${cap}_s2.log" 2>&1
            rc3=$?
            set -e
            read -r w3 r3 maj3 _ < <(safe_time_fields "$s2_t")
            if [[ "$rc3" -eq 0 && -f "$aln_tsv" ]]; then
                n_aligned="$(wc -l < "$aln_tsv" | tr -d ' ')"
            fi
        fi

        python3 - "$ds" "$nq" "$cap" "$rc1" "$w1" "$r1" "$maj1" "$rc2" "$w2" "$r2" "$maj2" "$rc3" "$w3" "$r3" "$maj3" "$n_aligned" >> "$J53" <<'PYEOF'
import json, sys
ds, nq, cap = sys.argv[1], int(sys.argv[2]), sys.argv[3]
rc1, w1, r1, m1 = int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7])
rc2, w2, r2, m2 = int(sys.argv[8]), float(sys.argv[9]), float(sys.argv[10]), int(sys.argv[11])
rc3, w3, r3, m3 = int(sys.argv[12]), float(sys.argv[13]), float(sys.argv[14]), int(sys.argv[15])
na = int(sys.argv[16])
ok = (rc1 == 0 and rc2 == 0 and rc3 == 0)
oom = (rc1 == 137 or rc2 == 137 or rc3 == 137)
print(json.dumps({
    "dataset": ds, "n_queries": nq, "memory_cap": cap, "memory_swap_max": "0",
    "e2e_ok": ok, "oom_killed": oom,
    "e2e_total_wall_s": round(w1 + w2 + w3, 3) if ok else None,
    "e2e_max_rss_gib": round(max(r1, r2, r3) / 1024.0, 2),
    "n_verified_alignments": na,
    "stage1_bytefold_lowmem": {"rc": rc1, "wall_s": round(w1, 3), "peak_rss_gib": round(r1/1024.0, 2), "major_faults": m1},
    "stage_createsubdb_map":  {"rc": rc2, "wall_s": round(w2, 3), "peak_rss_gib": round(r2/1024.0, 2), "major_faults": m2},
    "stage2_structurealign":  {"rc": rc3, "wall_s": round(w3, 3), "peak_rss_gib": round(r3/1024.0, 2), "major_faults": m3},
}))
PYEOF
        rm -rf "$cdir"
    }

    for CAP in 8G 16G; do
        run_e2e_case "afdb50_66.7m" 100 "$Q100_CBIN_54M" "$CBIN_54M" "$IDMAP_54M" "$Q100_FSDB_54M" "$RAW_54M" "$CAP"
    done
    for CAP in 8G 16G; do
        run_e2e_case "afdb_full_241.1m" 20 "$Q20_CBIN_214" "$CBIN_214M" "$IDMAP_214M" "$Q20_FSDB_214" "$RAW_214M" "$CAP"
    done

    python3 - "$J53" "${OUT_DIR}/true_e2e_cgroup_66m_214m.json" "$CG_MODE" "$MAX_THREADS" <<'PYEOF'
import json, sys
runs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
open(sys.argv[2], "w").write(json.dumps({
    "cgroup_mode": sys.argv[3], "threads": int(sys.argv[4]), "runs": runs
}, indent=2))
print(f"[5.3] Wrote {sys.argv[2]}")
PYEOF
    rm -rf "$W53"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$DONE_53"
else
    echo "[Stage 5.3] Already done, skipping."
fi

# ==============================================================================
# Sub-step 5.4: AFDB 1,000,000-Protein Multi-Domain FP32 vs 4x2-bit Ablation
# ==============================================================================
DONE_54="${STATE_DIR}/5_4_afdb_1m_quant.done"
if [[ ! -f "$DONE_54" ]]; then
    echo "========================================================================"
    echo "[Stage 5.4] AFDB 1M multi-domain FP32 vs 4x2-bit quantization ablation..."
    echo "========================================================================"
    W54="${WORK_DIR}/s54_afdb_1m"
    rm -rf "$W54"; mkdir -p "$W54"

    IDS_1M="${W54}/ids_1m.txt"
    SAMPLE_META="$(python3 "$HELPER_PY" sample-1m-ids "$Q100_IDS_54M" "$TRUTH_54M_GZ" "$RAW_54M" "$IDS_1M" --target-n 1000000 --seed 42)"
    echo "$SAMPLE_META"

    SUB_1M="${W54}/afdb_1m_db"
    make_subdb "$IDS_1M" "$RAW_54M" "$SUB_1M"

    # Encode 1M DB into exact .cbin + .idmap + 512-d FP32 in ONE pass (~22s on 64 cores!)
    CBIN_1M="${W54}/afdb_1m.cbin"
    IDMAP_1M="${W54}/afdb_1m.idmap"
    F32_1M="${W54}/afdb_1m.f32"
    "$ENC_BIN" "$MODEL_BENC" --foldseek-db "$SUB_1M" "$CBIN_1M" 2 "$ANCHORS_4B" \
        -t "$MAX_THREADS" --idmap "$IDMAP_1M" --dump-fp32 "$F32_1M"

    # Encode 100 queries into exact 4-bit .cbin + 512-d FP32
    Q100_CBIN_1M="${W54}/q100_4b.cbin"
    Q100_F32_1M="${W54}/q100.f32"
    "$ENC_BIN" "$MODEL_BENC" --foldseek-db "$Q100_FSDB_54M" "$Q100_CBIN_1M" 4 \
        -t "$MAX_THREADS" --dump-fp32 "$Q100_F32_1M"

    # 1) Exact 512-d FP32 cosine (no CSLS)
    TSV_FP32="${W54}/fp32_nocsls.tsv"
    python3 "$HELPER_PY" fp32-search-1m "$Q100_CBIN_1M" "$Q100_F32_1M" "$CBIN_1M" "$F32_1M" "$TSV_FP32" --topk 5000
    EV_FP32="$(python3 "$HELPER_PY" eval-hits "$TSV_FP32" "$TRUTH_54M_GZ" --ks 100,500,1000,5000)"

    # 2) 4x2-bit exact C=0 (no CSLS)
    TSV_C0_OFF="${W54}/4x2_c0_nocsls.tsv"
    "$SRC_BIN" "$Q100_CBIN_1M" "$CBIN_1M" "$TSV_C0_OFF" 5000 0 -t "$MAX_THREADS" --idmap "$IDMAP_1M" --disable-csls
    EV_C0_OFF="$(python3 "$HELPER_PY" eval-hits "$TSV_C0_OFF" "$TRUTH_54M_GZ" --ks 100,500,1000,5000)"

    # 3) 4x2-bit Cascade C=40,000 (no CSLS)
    TSV_C40_OFF="${W54}/4x2_c40k_nocsls.tsv"
    "$SRC_BIN" "$Q100_CBIN_1M" "$CBIN_1M" "$TSV_C40_OFF" 5000 "$CASCADE_C" -t "$MAX_THREADS" --idmap "$IDMAP_1M" --disable-csls
    EV_C40_OFF="$(python3 "$HELPER_PY" eval-hits "$TSV_C40_OFF" "$TRUTH_54M_GZ" --ks 100,500,1000,5000)"

    # 4) 4x2-bit exact C=0 + Anchor-CSLS
    TSV_C0_ON="${W54}/4x2_c0_csls.tsv"
    "$SRC_BIN" "$Q100_CBIN_1M" "$CBIN_1M" "$TSV_C0_ON" 5000 0 -t "$MAX_THREADS" --idmap "$IDMAP_1M"
    EV_C0_ON="$(python3 "$HELPER_PY" eval-hits "$TSV_C0_ON" "$TRUTH_54M_GZ" --ks 100,500,1000,5000)"

    # 5) 4x2-bit Cascade C=40,000 + Anchor-CSLS
    TSV_C40_ON="${W54}/4x2_c40k_csls.tsv"
    "$SRC_BIN" "$Q100_CBIN_1M" "$CBIN_1M" "$TSV_C40_ON" 5000 "$CASCADE_C" -t "$MAX_THREADS" --idmap "$IDMAP_1M"
    EV_C40_ON="$(python3 "$HELPER_PY" eval-hits "$TSV_C40_ON" "$TRUTH_54M_GZ" --ks 100,500,1000,5000)"

    python3 - "${OUT_DIR}/afdb_1m_quant_ablation.json" "$SAMPLE_META" \
        "$EV_FP32" "$EV_C0_OFF" "$EV_C40_OFF" "$EV_C0_ON" "$EV_C40_ON" <<'PYEOF'
import json, sys
out = {
    "dataset": "afdb50_1m_multidomain_subset",
    "sampling": json.loads(sys.argv[2]),
    "methods": {
        "FP32_exact_cosine_noCSLS":      json.loads(sys.argv[3]),
        "4x2_exact_C0_noCSLS":           json.loads(sys.argv[4]),
        "4x2_cascade_C40000_noCSLS":     json.loads(sys.argv[5]),
        "4x2_exact_C0_AnchorCSLS":       json.loads(sys.argv[6]),
        "4x2_cascade_C40000_AnchorCSLS": json.loads(sys.argv[7]),
    }
}
open(sys.argv[1], "w").write(json.dumps(out, indent=2))
print(f"[5.4] Wrote {sys.argv[1]}")
PYEOF
    rm -rf "$W54"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$DONE_54"
else
    echo "[Stage 5.4] Already done, skipping."
fi

# ==============================================================================
# Sub-step 5.5: Batch Latency (q=1,10,100) + Pure-AVX2 (t=64 & 8-core) + MSB Survivors
# ==============================================================================
DONE_55="${STATE_DIR}/5_5_batch_avx2_survivors.done"
if [[ ! -f "$DONE_55" ]]; then
    echo "========================================================================"
    echo "[Stage 5.5] Batch latency (q=1,10,100), pure-AVX2 & MSB survivors..."
    echo "========================================================================"
    W55="${WORK_DIR}/s55_lat_avx2"
    rm -rf "$W55"; mkdir -p "$W55"

    # Ensure we have >=100-query FASTA pairs for both 66.7M and 241.1M
    SRC_AA_54="$Q100_AA_54M"; SRC_DI_54="$Q100_DI_54M"
    if [[ ! -f "$SRC_AA_54" ]]; then
        SRC_AA_54="${IDX_54M}/q1000_aa.fa"; SRC_DI_54="${IDX_54M}/q1000_3di.fa"
    fi
    if [[ ! -f "$SRC_AA_54" ]]; then
        SRC_AA_54="${W55}/fallback_54m_q100_aa.fa"; SRC_DI_54="${W55}/fallback_54m_q100_3di.fa"
        "$FOLDSEEK_BIN" convert2fasta "$Q100_FSDB_54M" "$SRC_AA_54" >/dev/null
        "$FOLDSEEK_BIN" convert2fasta "${Q100_FSDB_54M}_ss" "$SRC_DI_54" >/dev/null
    fi
    SRC_AA_214="$Q100_AA_214M"; SRC_DI_214="$Q100_DI_214M"
    if [[ ! -f "$SRC_AA_214" ]]; then
        SRC_AA_214="$Q1000_AA_214M"; SRC_DI_214="$Q1000_DI_214M"
    fi
    if [[ ! -f "$SRC_AA_214" ]]; then
        head -n 100 "${RAW_214M}.index" | cut -f1 > "${W55}/fb214_ids.txt"
        make_subdb "${W55}/fb214_ids.txt" "$RAW_214M" "${W55}/fb214_db"
        SRC_AA_214="${W55}/fallback_214m_q100_aa.fa"; SRC_DI_214="${W55}/fallback_214m_q100_3di.fa"
        "$FOLDSEEK_BIN" convert2fasta "${W55}/fb214_db" "$SRC_AA_214" >/dev/null
        "$FOLDSEEK_BIN" convert2fasta "${W55}/fb214_db_ss" "$SRC_DI_214" >/dev/null
    fi

    # --- 5.5a: Batch Latency (q=1, 10, 100; default & --low-mem; warm page cache) ---
    J55A="${W55}/batch_lat.jsonl"; : > "$J55A"
    for DS in afdb50 afdb_full; do
        if [[ "$DS" == "afdb50" ]]; then
            DB_C="$CBIN_54M"; DB_I="$IDMAP_54M"; SAA="$SRC_AA_54"; SDI="$SRC_DI_54"
        else
            DB_C="$CBIN_214M"; DB_I="$IDMAP_214M"; SAA="$SRC_AA_214"; SDI="$SRC_DI_214"
        fi
        # Warm cache once with 1 query
        slice_fasta_pair "$SAA" "$SDI" "${W55}/warm_aa.fa" "${W55}/warm_3di.fa" 1
        "$ENC_BIN" "$MODEL_BENC" "${W55}/warm_aa.fa" "${W55}/warm_3di.fa" "${W55}/warm.cbin" 4 -t "$MAX_THREADS" >/dev/null
        "$SRC_BIN" "${W55}/warm.cbin" "$DB_C" "${W55}/warm.tsv" "$TOPK" "$CASCADE_C" -t "$MAX_THREADS" --idmap "$DB_I" >/dev/null

        for NQ in 1 10 100; do
            QAA="${W55}/${DS}_q${NQ}_aa.fa"; QDI="${W55}/${DS}_q${NQ}_3di.fa"; QCB="${W55}/${DS}_q${NQ}_4b.cbin"
            slice_fasta_pair "$SAA" "$SDI" "$QAA" "$QDI" "$NQ"
            ET="${W55}/${DS}_q${NQ}_enc.time"
            "$TIME_BIN" -v -o "$ET" "$ENC_BIN" "$MODEL_BENC" "$QAA" "$QDI" "$QCB" 4 -t "$MAX_THREADS" >/dev/null 2>&1
            read -r EW ER _ _ < <(parse_time_v_fields "$ET")

            for LM_MODE in default lowmem; do
                ST="${W55}/${DS}_q${NQ}_${LM_MODE}.time"
                EXTRA_LM=()
                [[ "$LM_MODE" == "lowmem" ]] && EXTRA_LM=(--low-mem)
                "$TIME_BIN" -v -o "$ST" "$SRC_BIN" "$QCB" "$DB_C" "${W55}/out.tsv" "$TOPK" "$CASCADE_C" \
                    -t "$MAX_THREADS" --idmap "$DB_I" "${EXTRA_LM[@]}" >/dev/null 2>&1
                read -r SW SR _ _ < <(parse_time_v_fields "$ST")
                python3 - "$DS" "$NQ" "$LM_MODE" "$EW" "$SW" "$SR" >> "$J55A" <<'PYEOF'
import json, sys
ds, nq, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ew, sw, sr = float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
print(json.dumps({
    "dataset": ds, "n_queries": nq, "mode": mode,
    "encode_wall_s": round(ew, 4), "search_wall_s": round(sw, 4),
    "e2e_wall_s": round(ew + sw, 4),
    "search_ms_per_query": round(sw * 1000.0 / nq, 3),
    "e2e_ms_per_query": round((ew + sw) * 1000.0 / nq, 3),
    "peak_rss_gib": round(sr / 1024.0, 2),
}))
PYEOF
            done
        done
    done
    python3 - "$J55A" "${OUT_DIR}/batch_latency_66m_214m.json" "$MAX_THREADS" <<'PYEOF'
import json, sys
runs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
open(sys.argv[2], "w").write(json.dumps({"threads": int(sys.argv[3]), "runs": runs}, indent=2))
print(f"[5.5a] Wrote {sys.argv[2]}")
PYEOF

    # --- 5.5b: Pure-AVX2 (-mno-avx512f -mavx2) t=64 & taskset -c 0-7 t=8 (66.7M & 241.1M, q=100) ---
    J55B="${W55}/avx2.jsonl"; : > "$J55B"
    for DS in afdb50 afdb_full; do
        if [[ "$DS" == "afdb50" ]]; then
            DB_C="$CBIN_54M"; DB_I="$IDMAP_54M"; QCB="${W55}/afdb50_q100_4b.cbin"; NDB=66725340
        else
            DB_C="$CBIN_214M"; DB_I="$IDMAP_214M"; QCB="${W55}/afdb_full_q100_4b.cbin"; NDB=241070489
        fi
        for CONF in "avx2_t64:64:" "avx2_t8_pinned:8:taskset -c 0-7"; do
            CTAG="${CONF%%:*}"
            REST="${CONF#*:}"
            THR="${REST%%:*}"
            PIN="${REST#*:}"
            AT="${W55}/${DS}_${CTAG}.time"
            if [[ -n "$PIN" ]]; then
                # shellcheck disable=SC2086
                $PIN "$TIME_BIN" -v -o "$AT" "$AVX2_SRC_BIN" "$QCB" "$DB_C" "${W55}/out_avx2.tsv" \
                    "$TOPK" "$CASCADE_C" -t "$THR" --idmap "$DB_I" >/dev/null 2>&1
            else
                "$TIME_BIN" -v -o "$AT" "$AVX2_SRC_BIN" "$QCB" "$DB_C" "${W55}/out_avx2.tsv" \
                    "$TOPK" "$CASCADE_C" -t "$THR" --idmap "$DB_I" >/dev/null 2>&1
            fi
            read -r AW AR _ _ < <(parse_time_v_fields "$AT")
            python3 - "$DS" "$CTAG" "$THR" "$NDB" "$AW" "$AR" >> "$J55B" <<'PYEOF'
import json, sys
ds, tag, thr, ndb, aw, ar = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
print(json.dumps({
    "dataset": ds, "config": tag, "threads": thr, "n_queries": 100,
    "wall_s": round(aw, 3), "ms_per_query": round(aw * 1000.0 / 100.0, 2),
    "gproteins_per_s": round(ndb * 100.0 / aw / 1e9, 4) if aw > 0 else 0.0,
    "peak_rss_gib": round(ar / 1024.0, 2),
}))
PYEOF
        done
    done
    python3 - "$J55B" "${OUT_DIR}/avx2_desktop_bench.json" <<'PYEOF'
import json, sys
runs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
open(sys.argv[2], "w").write(json.dumps({
    "compiler_flags": "-O3 -mno-avx512f -mavx2 -mpopcnt -fopenmp", "runs": runs
}, indent=2))
print(f"[5.5b] Wrote {sys.argv[2]}")
PYEOF

    # --- 5.5c: Exact MSB N_survivors Telemetry (C=40,000, q=100 on 66.7M & 241.1M) ---
    SURV_54="${OUT_DIR}/survivors_66m_c40k.tsv"
    SURV_214="${OUT_DIR}/survivors_214m_c40k.tsv"
    "$SRC_BIN" "${W55}/afdb50_q100_4b.cbin" "$CBIN_54M" "${W55}/out_s54.tsv" \
        "$TOPK" "$CASCADE_C" -t "$MAX_THREADS" --idmap "$IDMAP_54M" --survivor-log "$SURV_54" >/dev/null
    "$SRC_BIN" "${W55}/afdb_full_q100_4b.cbin" "$CBIN_214M" "${W55}/out_s214.tsv" \
        "$TOPK" "$CASCADE_C" -t "$MAX_THREADS" --idmap "$IDMAP_214M" --survivor-log "$SURV_214" >/dev/null

    S54_JSON="$(python3 "$HELPER_PY" summarize-surv "$SURV_54" "$CASCADE_C")"
    S214_JSON="$(python3 "$HELPER_PY" summarize-surv "$SURV_214" "$CASCADE_C")"
    python3 - "${OUT_DIR}/msb_survivors_66m_214m.json" "$S54_JSON" "$S214_JSON" <<'PYEOF'
import json, sys
open(sys.argv[1], "w").write(json.dumps({
    "afdb50_66.7m": json.loads(sys.argv[2]),
    "afdb_full_241.1m": json.loads(sys.argv[3]),
}, indent=2))
print(f"[5.5c] Wrote {sys.argv[1]}")
PYEOF

    rm -rf "$W55"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$DONE_55"
else
    echo "[Stage 5.5] Already done, skipping."
fi

# ==============================================================================
# Sub-step 5.6: Dark-Proteome Foldseek Overlap Audit on 66.7M AFDB50
#               (Top-10 independent @ -s 9.5; all 164 twilight @ -s 7.5)
# ==============================================================================
DONE_56="${STATE_DIR}/5_6_dark_overlap.done"
if [[ ! -f "$DONE_56" ]]; then
    echo "========================================================================"
    echo "[Stage 5.6] Dark-proteome Foldseek overlap audit on 66.7M AFDB50..."
    echo "========================================================================"
    W56="${WORK_DIR}/s56_dark_overlap"
    rm -rf "$W56"; mkdir -p "$W56"

    # Use existing Stage 3 query DB if present, else fallback to RAW_214M directly
    SRC_DARK_DB="$DARK_Q_DB"
    [[ -f "${SRC_DARK_DB}.index" ]] || SRC_DARK_DB="$RAW_214M"

    TOP10_IDS="${W56}/top10_ids.txt"
    TW164_IDS="${W56}/tw164_ids.txt"
    EXT_META="$(python3 "$HELPER_PY" extract-dark-qids "$DARK_VERIFIED_GZ" "$SRC_DARK_DB" "$TOP10_IDS" "$TW164_IDS")"
    echo "$EXT_META"

    # Run 1: Top-10 independent dark proteins vs 66.7M AFDB50 at Foldseek -s 9.5
    Q10_DARK="${W56}/q_top10_db"
    make_subdb "$TOP10_IDS" "$SRC_DARK_DB" "$Q10_DARK"
    mkdir -p "${W56}/tmp_top10"
    "$TIME_BIN" -v -o "${LOG_DIR}/5_6_dark_top10_s95.time" \
        "$FOLDSEEK_BIN" search "$Q10_DARK" "$RAW_54M" "${W56}/aln_top10" "${W56}/tmp_top10" \
        -s 9.5 -a 1 --threads "$MAX_THREADS" --max-seqs 1000 \
        > "${LOG_DIR}/5_6_dark_top10_s95.log" 2>&1
    "$FOLDSEEK_BIN" convertalis "$Q10_DARK" "$RAW_54M" "${W56}/aln_top10" "${W56}/fs_top10.tsv" \
        --threads "$MAX_THREADS" \
        --format-output "query,target,fident,alnlen,evalue,bits,alntmscore,qtmscore,ttmscore,lddt" >/dev/null
    read -r W_T10 R_T10 _ _ < <(parse_time_v_fields "${LOG_DIR}/5_6_dark_top10_s95.time")
    OV_TOP10="$(python3 "$HELPER_PY" dark-overlap "$DARK_VERIFIED_GZ" "${W56}/fs_top10.tsv" \
        --focus-accs "O83763,O67900,Q09245,P29581,O66616,P29580,O67130,O67492,Q45603,Q58173")"
    gzip -c -6 "${W56}/fs_top10.tsv" > "${OUT_DIR}/dark_top10_fs_s95_66m.tsv.gz"

    # Run 2: All 164 twilight-zone dark proteins vs 66.7M AFDB50 at Foldseek -s 7.5
    Q164_DARK="${W56}/q_tw164_db"
    make_subdb "$TW164_IDS" "$SRC_DARK_DB" "$Q164_DARK"
    mkdir -p "${W56}/tmp_tw164"
    "$TIME_BIN" -v -o "${LOG_DIR}/5_6_dark_164_s75.time" \
        "$FOLDSEEK_BIN" search "$Q164_DARK" "$RAW_54M" "${W56}/aln_tw164" "${W56}/tmp_tw164" \
        -s 7.5 -a 1 --threads "$MAX_THREADS" --max-seqs 1000 \
        > "${LOG_DIR}/5_6_dark_164_s75.log" 2>&1
    "$FOLDSEEK_BIN" convertalis "$Q164_DARK" "$RAW_54M" "${W56}/aln_tw164" "${W56}/fs_tw164.tsv" \
        --threads "$MAX_THREADS" \
        --format-output "query,target,fident,alnlen,evalue,bits,alntmscore,qtmscore,ttmscore,lddt" >/dev/null
    read -r W_164 R_164 _ _ < <(parse_time_v_fields "${LOG_DIR}/5_6_dark_164_s75.time")
    OV_164="$(python3 "$HELPER_PY" dark-overlap "$DARK_VERIFIED_GZ" "${W56}/fs_tw164.tsv")"
    gzip -c -6 "${W56}/fs_tw164.tsv" > "${OUT_DIR}/dark_164_fs_s75_66m.tsv.gz"

    python3 - "${OUT_DIR}/dark_foldseek_overlap_66m.json" "$EXT_META" \
        "$W_T10" "$R_T10" "$OV_TOP10" "$W_164" "$R_164" "$OV_164" <<'PYEOF'
import json, sys
open(sys.argv[1], "w").write(json.dumps({
    "target_db": "afdb50_66.7m",
    "extraction": json.loads(sys.argv[2]),
    "top10_foldseek_s9.5": {
        "wall_s": round(float(sys.argv[3]), 3),
        "peak_rss_gib": round(float(sys.argv[4]) / 1024.0, 2),
        "overlap": json.loads(sys.argv[5]),
    },
    "twilight164_foldseek_s7.5": {
        "wall_s": round(float(sys.argv[6]), 3),
        "peak_rss_gib": round(float(sys.argv[7]) / 1024.0, 2),
        "overlap": json.loads(sys.argv[8]),
    },
}, indent=2))
print(f"[5.6] Wrote {sys.argv[1]}")
PYEOF
    rm -rf "$W56"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$DONE_56"
else
    echo "[Stage 5.6] Already done, skipping."
fi

# ==============================================================================
# Sub-step 5.7: Cryptographic Packaging (/data/results_v1.3.2_supp.tar.gz + sha256)
# ==============================================================================
echo "========================================================================"
echo "[Stage 5.7] Generating MANIFEST_SHA256.txt and packaging ${BUNDLE_TGZ}..."
echo "========================================================================"
(
    cd "$OUT_DIR"
    rm -f MANIFEST_SHA256.txt
    find . -type f ! -name "MANIFEST_SHA256.txt" | sort | sed 's|^\./||' | xargs sha256sum > MANIFEST_SHA256.txt
)
tar -czf "$BUNDLE_TGZ" -C "$DATA_DIR" "$(basename "$OUT_DIR")"
sha256sum "$BUNDLE_TGZ" > "${BUNDLE_TGZ}.sha256"

echo "========================================================================"
echo "[Stage 5 DONE] All supplementary cloud benchmarks completed!"
ls -lh "$BUNDLE_TGZ" "${BUNDLE_TGZ}.sha256"
cat "${BUNDLE_TGZ}.sha256"
echo "========================================================================"
