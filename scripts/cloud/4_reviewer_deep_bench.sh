#!/usr/bin/env bash
# Stage 4 (Nature-Journal Reviewer Deep-Bench Supplement — 64-core / 256 GB Host):
# Reuses /data/raw and Stage 1-3 .cbin/.idmap/Foldseek artifacts (automatically
# supporting both /data/raw/afdb214m/afdb214m and /data/raw/afdb/afdb layouts and
# dynamic Oct-2025 DB sizes 66.7M / 241.1M). Every sub-step has its own .done checkpoint.
#
# Sub-steps (all outputs under /data/results/deep_bench/):
#   4.1 cgroup_lowmem_214m.json       : 241.1M hard MemoryMax=16G / 8G (MemorySwapMax=0) sandbox
#   4.2 pareto_66m.json               : 66.7M Foldseek -s 7.5, --alignment-type 0 & AA-only Pareto
#       foldseek_splitmem_214m.json   : 241.1M Foldseek --split-memory-limit 128G / 64G (timeout 1800s)
#   4.3 csls_ablation_66m_214m.json   : Anchor-CSLS ON vs --disable-csls (Recall@K + Hubness Gini/Skew)
#   4.4 stratified_recall_66m.csv     : 66.7M twilight-zone stratified Recall@K (C=0 vs C=40000)
#   4.5 scope40_cross_scale.json      : Unified SCOPe40 q100 3-repeat warm scaling (66.7M vs 241.1M)
#   4.6 dark_proteome_deep_verified.tsv.gz & refreshed dark_top50_cases.json (Top-2,000 non-self pairs)
#   4.7 Merge deep_bench/ into /data/results/export_bundle.tar.gz, refresh MANIFEST_SHA256.txt,
#       enforce < 200 MB cap, and run verify_export_bundle.py.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=lib_telemetry.sh
source "${SCRIPT_DIR}/lib_telemetry.sh"

DATA_DIR="${DATA_DIR:-/data}"
RES_DIR="${DATA_DIR}/results"
DEEP_DIR="${RES_DIR}/deep_bench"
LAT_DIR="${RES_DIR}/latency"
SYS_DIR="${RES_DIR}/sysinfo"
STATE_DIR="${DATA_DIR}/state"
LOG_DIR="${DATA_DIR}/logs"
WORK_DIR="${WORK_DIR:-${DATA_DIR}/deep_bench_work}"
FOLDSEEK_BIN="${FOLDSEEK_BIN:-${DATA_DIR}/tools/foldseek/bin/foldseek}"
MODEL_BENC="${MODEL_BENC:-${DATA_DIR}/models/bytefold_d512.benc}"

# Auto-detect AFDB50 (66.7M) paths
RAW_54M="${RAW_54M:-${DATA_DIR}/raw/afdb50/afdb50}"
IDX_54M="${IDX_54M:-${DATA_DIR}/index/afdb50}"
CBIN_54M="${CBIN_54M:-${IDX_54M}/afdb50.cbin}"
IDMAP_54M="${IDMAP_54M:-${IDX_54M}/afdb50.idmap}"

# Auto-detect full AFDB (241.1M) paths (compatible with both afdb214m/ and afdb/)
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

# Tunable parameters
MAX_THREADS="${MAX_THREADS:-$(nproc)}"
CASCADE_C="${CASCADE_C:-40000}"
TOPK="${TOPK:-500}"
SPLIT_TIMEOUT_S="${SPLIT_TIMEOUT_S:-1800}"
DEEP_VERIFY_PAIRS="${DEEP_VERIFY_PAIRS:-2000}"
SCOPE_REPEATS="${SCOPE_REPEATS:-3}"
DARK_RUN_NAME="${DARK_RUN_NAME:-dark_proteome_v1}"
DARK_WORK_DIR="${DARK_WORK_DIR:-${DATA_DIR}/dark_proteome}"
CURATED_DARK_TSV="${CURATED_DARK_TSV:-${SCRIPT_DIR}/curated_dark_queries_2000.tsv}"
SCOPE_Q100_AA="${SCOPE_Q100_AA:-${SCRIPT_DIR}/scope40_q100_aa.fasta}"
SCOPE_Q100_3DI="${SCOPE_Q100_3DI:-${SCRIPT_DIR}/scope40_q100_3di.fasta}"
EXPORT_BUNDLE="${EXPORT_BUNDLE:-${RES_DIR}/export_bundle.tar.gz}"
MAX_BUNDLE_MB="${MAX_BUNDLE_MB:-200}"
SKIP_BUNDLE_VERIFY="${SKIP_BUNDLE_VERIFY:-0}"

mkdir -p "$RES_DIR" "$DEEP_DIR" "$LAT_DIR" "$SYS_DIR" "$STATE_DIR" "$LOG_DIR" "$WORK_DIR"

TIME_BIN="/usr/bin/time"
[[ -x "$TIME_BIN" ]] || { echo "ERROR: /usr/bin/time not found." >&2; exit 1; }
[[ -f "$MODEL_BENC" ]] || { echo "ERROR: Missing MODEL_BENC=${MODEL_BENC}" >&2; exit 1; }
[[ -f "$CBIN_54M" ]] || { echo "ERROR: Missing CBIN_54M=${CBIN_54M}" >&2; exit 1; }
[[ -f "$CBIN_214M" ]] || { echo "ERROR: Missing CBIN_214M=${CBIN_214M}" >&2; exit 1; }
[[ -f "${RAW_54M}.index" ]] || { echo "ERROR: Missing RAW_54M=${RAW_54M}.index" >&2; exit 1; }
[[ -f "${RAW_214M}.index" ]] || { echo "ERROR: Missing RAW_214M=${RAW_214M}.index" >&2; exit 1; }

echo "[Stage 4] Building ByteFold C99 binaries (with --disable-csls)..."
make -C "$REPO_DIR" all >/dev/null
ENC_BIN="${REPO_DIR}/bin/bytefold_encode_db"
SRC_BIN="${REPO_DIR}/bin/bytefold_cascade_search"
METRICS_PY="${SCRIPT_DIR}/deep_bench_metrics.py"
TOP50_PY="${SCRIPT_DIR}/extract_dark_top50.py"

read_cbin_n_items() {
    python3 - "$1" <<'PYEOF'
import struct, sys
with open(sys.argv[1], "rb") as f:
    hdr = f.read(128)
magic, ver = struct.unpack_from("<2I", hdr, 0)
if ver == 2:
    n_items = struct.unpack_from("<Q", hdr, 24)[0]
else:
    n_items = struct.unpack_from("<I", hdr, 4)[0]
print(n_items)
PYEOF
}

N_54M="$(read_cbin_n_items "$CBIN_54M")"
N_214M="$(read_cbin_n_items "$CBIN_214M")"
echo "[Stage 4] Detected DB sizes: AFDB50=${N_54M} items, Full AFDB=${N_214M} items, threads=${MAX_THREADS}"

# Helper: run systemd-run --scope with root or passwordless sudo
detect_systemd_run() {
    if ! command -v systemd-run >/dev/null 2>&1; then
        echo "NONE"
        return
    fi
    if [[ "$(id -u)" -eq 0 ]]; then
        if systemd-run --scope -p MemoryMax=16G -p MemorySwapMax=0 true >/dev/null 2>&1; then
            echo "DIRECT"
            return
        fi
    elif command -v sudo >/dev/null 2>&1; then
        if sudo -n systemd-run --scope -p MemoryMax=16G -p MemorySwapMax=0 true >/dev/null 2>&1; then
            echo "SUDO"
            return
        fi
    fi
    echo "UNAVAILABLE"
}

# ==============================================================================
# Sub-step 4.1: 241.1M Hard Memory-Cap cgroup Sandbox (16G & 8G, MemorySwapMax=0)
# ==============================================================================
DONE_41="${STATE_DIR}/4_1_cgroup_lowmem.done"
if [[ ! -f "$DONE_41" ]]; then
    echo "[Stage 4.1] Running 241.1M hard cgroup MemoryMax=16G & 8G sandbox (--low-mem, q=20, t=${MAX_THREADS})..."
    W41="${WORK_DIR}/s41_cgroup"
    rm -rf "$W41"
    mkdir -p "$W41"

    # Build 20-query subset from Stage 2's q50 FASTA
    Q50_AA="${IDX_214M}/q50_aa.fa"
    Q50_DI="${IDX_214M}/q50_3di.fa"
    [[ -f "$Q50_AA" && -f "$Q50_DI" ]] || { echo "ERROR: Missing Stage 2 q50 FASTA in ${IDX_214M}" >&2; exit 1; }
    Q20_AA="${W41}/q20_aa.fa"
    Q20_DI="${W41}/q20_3di.fa"
    Q20_CBIN="${W41}/q20_4b.cbin"
    python3 - "$Q50_AA" "$Q50_DI" "$Q20_AA" "$Q20_DI" 20 <<'PYEOF'
import sys
aa_in, di_in, aa_out, di_out, limit = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
def take_n(src, dst, n):
    cnt = 0
    with open(src, "r", encoding="utf-8") as fi, open(dst, "w", encoding="utf-8") as fo:
        for line in fi:
            if line.startswith(">"):
                cnt += 1
                if cnt > n:
                    break
            if cnt <= n:
                fo.write(line)
    assert cnt >= n, f"Only {cnt} records in {src}"
take_n(aa_in, aa_out, limit)
take_n(di_in, di_out, limit)
PYEOF
    "$ENC_BIN" "$MODEL_BENC" "$Q20_AA" "$Q20_DI" "$Q20_CBIN" 4 -t "$MAX_THREADS" >/dev/null

    # Reference default-mode run for byte-exact SHA-256 parity check
    DEF_TSV="${W41}/q20_default.tsv"
    "$TIME_BIN" -v -o "${W41}/q20_default.time" \
        "$SRC_BIN" "$Q20_CBIN" "$CBIN_214M" "$DEF_TSV" "$TOPK" "$CASCADE_C" \
        -t "$MAX_THREADS" --idmap "$IDMAP_214M"
    DEF_SHA="$(sha256sum "$DEF_TSV" | awk '{print $1}')"
    read -r DEF_WALL DEF_RSS DEF_MAJ DEF_MIN < <(parse_time_v_fields "${W41}/q20_default.time")
    rm -f "$DEF_TSV"

    SD_MODE="$(detect_systemd_run)"
    echo "[Stage 4.1] systemd-run cgroup probe mode: ${SD_MODE} (ref default_sha256=${DEF_SHA})"

    RUN_RECS="${W41}/cgroup_runs.jsonl"
    : > "$RUN_RECS"

    for CAP in 16G 8G; do
        if [[ "$SD_MODE" == "DIRECT" || "$SD_MODE" == "SUDO" ]]; then
            drop_page_cache "${W41}/drop_${CAP}.log" || true
            CAP_TSV="${W41}/q20_lowmem_${CAP}.tsv"
            CAP_LAT="${W41}/lat_q20_lowmem_${CAP}.tsv"
            CAP_SUM="${W41}/lat_q20_lowmem_${CAP}.summary.json"
            CAP_TIME="${W41}/q20_lowmem_${CAP}.time"
            set +e
            if [[ "$SD_MODE" == "DIRECT" ]]; then
                systemd-run --scope -p "MemoryMax=${CAP}" -p MemorySwapMax=0 \
                    "$TIME_BIN" -v -o "$CAP_TIME" \
                    "$SRC_BIN" "$Q20_CBIN" "$CBIN_214M" "$CAP_TSV" "$TOPK" "$CASCADE_C" \
                    -t "$MAX_THREADS" --low-mem --idmap "$IDMAP_214M" --latency-log "$CAP_LAT"
                RC=$?
            else
                sudo -n systemd-run --scope -p "MemoryMax=${CAP}" -p MemorySwapMax=0 \
                    "$TIME_BIN" -v -o "$CAP_TIME" \
                    "$SRC_BIN" "$Q20_CBIN" "$CBIN_214M" "$CAP_TSV" "$TOPK" "$CASCADE_C" \
                    -t "$MAX_THREADS" --low-mem --idmap "$IDMAP_214M" --latency-log "$CAP_LAT"
                RC=$?
            fi
            set -e

            if [[ -f "$CAP_TIME" ]]; then
                read -r CW CR CMAJ CMIN < <(parse_time_v_fields "$CAP_TIME")
            else
                CW="0.0"; CR="0.0"; CMAJ="0"; CMIN="0"
            fi
            if [[ "$RC" -eq 0 && -f "$CAP_LAT" ]]; then
                summarize_latency_csv "$CAP_LAT" "$CAP_SUM"
                CAP_SHA="$(sha256sum "$CAP_TSV" | awk '{print $1}')"
                STATUS="ok"
            elif [[ "$RC" -eq 137 ]]; then
                CAP_SHA=""
                STATUS="oom_killed"
            else
                CAP_SHA=""
                STATUS="failed"
            fi
            rm -f "$CAP_TSV"
            python3 - "$CAP" "$STATUS" "$RC" "$CW" "$CR" "$CMAJ" "$CMIN" "$CAP_SHA" "$DEF_SHA" "$CAP_SUM" >> "$RUN_RECS" <<'PYEOF'
import json, os, sys
cap, status, rc = sys.argv[1], sys.argv[2], int(sys.argv[3])
wall_s, rss_mb, maj, minf = float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
csha, dsha, sum_p = sys.argv[8], sys.argv[9], sys.argv[10]
lat = json.load(open(sum_p)) if (sum_p and os.path.isfile(sum_p)) else {}
rec = {
    "memory_cap": cap,
    "memory_swap_max": "0",
    "status": status,
    "exit_code": rc,
    "oom_killed": (rc == 137),
    "wall_s": round(wall_s, 4),
    "peak_rss_mb": round(rss_mb, 2),
    "major_page_faults": maj,
    "minor_page_faults": minf,
    "latency_ms": lat,
    "output_sha256": csha,
    "sha256_exact_match": bool(csha and csha == dsha),
}
print(json.dumps(rec))
PYEOF
        else
            python3 - "$CAP" "$SD_MODE" >> "$RUN_RECS" <<'PYEOF'
import json, sys
cap, mode = sys.argv[1], sys.argv[2]
print(json.dumps({
    "memory_cap": cap,
    "memory_swap_max": "0",
    "status": "skipped",
    "reason": f"systemd-run cgroup v2 scope unavailable on host (probe={mode})",
    "exit_code": -1,
    "oom_killed": False,
    "sha256_exact_match": False,
}))
PYEOF
        fi
    done

    python3 - "$RUN_RECS" "${DEEP_DIR}/cgroup_lowmem_214m.json" "$N_214M" "$MAX_THREADS" "$TOPK" "$CASCADE_C" \
              "$SD_MODE" "$DEF_SHA" "$DEF_WALL" "$DEF_RSS" <<'PYEOF'
import json, sys
recs = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
out = {
    "dataset": "afdb_full",
    "n_db_items": int(sys.argv[3]),
    "n_queries": 20,
    "threads": int(sys.argv[4]),
    "topk": int(sys.argv[5]),
    "cascade_C": int(sys.argv[6]),
    "cgroup_probe_mode": sys.argv[7],
    "default_reference": {
        "sha256": sys.argv[8],
        "wall_s": round(float(sys.argv[9]), 4),
        "peak_rss_mb": round(float(sys.argv[10]), 2),
    },
    "runs": recs,
}
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"[Stage 4.1] Wrote {sys.argv[2]} ({len(recs)} cgroup runs)")
PYEOF

    rm -rf "$W41"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$DONE_41"
else
    echo "[Stage 4.1] Already completed (${DONE_41}), skipping."
fi

# ==============================================================================
# Sub-step 4.2: Fair Baseline Completion (66.7M Pareto + 241.1M --split-memory-limit)
# ==============================================================================
DONE_42="${STATE_DIR}/4_2_pareto_splitmem.done"
if [[ ! -f "$DONE_42" ]]; then
    echo "[Stage 4.2] Running 66.7M Pareto baselines & 241.1M Foldseek --split-memory-limit..."
    [[ -x "$FOLDSEEK_BIN" ]] || { echo "ERROR: Foldseek binary missing at ${FOLDSEEK_BIN}" >&2; exit 1; }
    W42="${WORK_DIR}/s42_baselines"
    rm -rf "$W42"
    mkdir -p "$W42/tmp_s75" "$W42/tmp_at0" "$W42/tmp_aa" "$W42/tmp_128g" "$W42/tmp_64g"

    # --- 4.2a: 66.7M Pareto on identical Stage 1 q100 queries ---
    Q100_IDS_54M="${IDX_54M}/q100_fs_ids.txt"
    Q100_CBIN_54M="${IDX_54M}/q100_4b.cbin"
    TRUTH_54M_GZ="${RES_DIR}/foldseek_baseline_54m.tsv.gz"
    [[ -f "$Q100_IDS_54M" && -f "$Q100_CBIN_54M" && -f "$TRUTH_54M_GZ" ]] || {
        echo "ERROR: Missing Stage 1 q100 or foldseek_baseline_54m.tsv.gz artifacts." >&2
        exit 1
    }

    Q100_FSDB="${W42}/q100_54m_db"
    "$FOLDSEEK_BIN" createsubdb "$Q100_IDS_54M" "$RAW_54M" "$Q100_FSDB"
    "$FOLDSEEK_BIN" createsubdb "$Q100_IDS_54M" "${RAW_54M}_ss" "${Q100_FSDB}_ss"
    "$FOLDSEEK_BIN" createsubdb "$Q100_IDS_54M" "${RAW_54M}_h" "${Q100_FSDB}_h"
    if [[ -f "${RAW_54M}_ca.index" ]]; then
        "$FOLDSEEK_BIN" createsubdb "$Q100_IDS_54M" "${RAW_54M}_ca" "${Q100_FSDB}_ca"
    fi

    PARETO_JSONL="${W42}/pareto_points.jsonl"
    : > "$PARETO_JSONL"

    # Point 0: Stage 1 Foldseek default (-s 9.5) reference
    FS95_WALL="0.0"; FS95_RSS="0.0"
    if [[ -f "${LOG_DIR}/1_fs_search_54m.time" ]]; then
        read -r FS95_WALL FS95_RSS _ _ < <(parse_time_v_fields "${LOG_DIR}/1_fs_search_54m.time")
    fi
    python3 - "$FS95_WALL" "$FS95_RSS" >> "$PARETO_JSONL" <<'PYEOF'
import json, sys
w, r = float(sys.argv[1]), float(sys.argv[2])
print(json.dumps({
    "method": "foldseek_default_s9.5",
    "status": "ok",
    "wall_s": round(w, 4),
    "ms_per_query": round(w * 1000.0 / 100.0, 4),
    "peak_rss_mb": round(r, 2),
    "recall_at_100": 1.0,
    "recall_at_500": 1.0,
    "recall_at_1000": 1.0,
}))
PYEOF

    # Point 1: Foldseek fast (-s 7.5)
    S75_TSV="${W42}/fs_s75.tsv"
    set +e
    "$TIME_BIN" -v -o "${W42}/fs_s75.time" \
        "$FOLDSEEK_BIN" search "$Q100_FSDB" "$RAW_54M" "${W42}/aln_s75" "${W42}/tmp_s75" \
        -s 7.5 -a 1 --threads "$MAX_THREADS" --max-seqs 1000
    RC_S75=$?
    if [[ "$RC_S75" -eq 0 ]]; then
        "$FOLDSEEK_BIN" convertalis "$Q100_FSDB" "$RAW_54M" "${W42}/aln_s75" "$S75_TSV" \
            --threads "$MAX_THREADS" \
            --format-output "query,target,fident,alnlen,evalue,bits,alntmscore,qtmscore,ttmscore"
        RC_S75=$?
    fi
    set -e
    read -r W_S75 R_S75 _ _ < <(parse_time_v_fields "${W42}/fs_s75.time")
    if [[ "$RC_S75" -eq 0 && -f "$S75_TSV" ]]; then
        REC_S75="$(python3 "$METRICS_PY" recall "$S75_TSV" "$TRUTH_54M_GZ" --ks 100,500,1000)"
    else
        REC_S75='{}'
    fi
    python3 - "foldseek_fast_s7.5" "$RC_S75" "$W_S75" "$R_S75" "$REC_S75" >> "$PARETO_JSONL" <<'PYEOF'
import json, sys
m, rc, w, r, rj = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), json.loads(sys.argv[5])
rec = {"method": m, "status": "ok" if rc == 0 else "failed", "exit_code": rc,
       "wall_s": round(w, 4), "ms_per_query": round(w * 1000.0 / 100.0, 4), "peak_rss_mb": round(r, 2)}
rec.update(rj)
print(json.dumps(rec))
PYEOF
    rm -rf "${W42}/tmp_s75" "${W42}/aln_s75"* "$S75_TSV"

    # Point 2: Foldseek --alignment-type 0 (3Di-only Gotoh-SW, no AA/TM)
    AT0_TSV="${W42}/fs_at0.tsv"
    set +e
    "$TIME_BIN" -v -o "${W42}/fs_at0.time" \
        "$FOLDSEEK_BIN" search "$Q100_FSDB" "$RAW_54M" "${W42}/aln_at0" "${W42}/tmp_at0" \
        --alignment-type 0 -a 1 --threads "$MAX_THREADS" --max-seqs 1000
    RC_AT0=$?
    if [[ "$RC_AT0" -eq 0 ]]; then
        "$FOLDSEEK_BIN" convertalis "$Q100_FSDB" "$RAW_54M" "${W42}/aln_at0" "$AT0_TSV" \
            --threads "$MAX_THREADS" \
            --format-output "query,target,fident,alnlen,evalue,bits"
        RC_AT0=$?
    fi
    set -e
    read -r W_AT0 R_AT0 _ _ < <(parse_time_v_fields "${W42}/fs_at0.time")
    if [[ "$RC_AT0" -eq 0 && -f "$AT0_TSV" ]]; then
        REC_AT0="$(python3 "$METRICS_PY" recall "$AT0_TSV" "$TRUTH_54M_GZ" --ks 100,500,1000)"
    else
        REC_AT0='{}'
    fi
    python3 - "foldseek_alntype0_3di_only" "$RC_AT0" "$W_AT0" "$R_AT0" "$REC_AT0" >> "$PARETO_JSONL" <<'PYEOF'
import json, sys
m, rc, w, r, rj = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), json.loads(sys.argv[5])
rec = {"method": m, "status": "ok" if rc == 0 else "failed", "exit_code": rc,
       "wall_s": round(w, 4), "ms_per_query": round(w * 1000.0 / 100.0, 4), "peak_rss_mb": round(r, 2)}
rec.update(rj)
print(json.dumps(rec))
PYEOF
    rm -rf "${W42}/tmp_at0" "${W42}/aln_at0"* "$AT0_TSV"

    # Point 3: Pure AA sequence baseline (MMseqs2 AA prefilter + AA align embedded inside foldseek)
    AA_TSV="${W42}/aa_only.tsv"
    set +e
    "$TIME_BIN" -v -o "${W42}/aa_only.time" bash -c '
        set -euo pipefail
        "$1" prefilter "$2" "$3" "$4/aa_pref" --threads "$5" -s 7.5 --max-seqs 1000
        "$1" align "$2" "$3" "$4/aa_pref" "$4/aa_aln" --threads "$5" -a 1
        "$1" convertalis "$2" "$3" "$4/aa_aln" "$6" --threads "$5" --format-output "query,target,fident,alnlen,evalue,bits"
    ' _ "$FOLDSEEK_BIN" "$Q100_FSDB" "$RAW_54M" "${W42}/tmp_aa" "$MAX_THREADS" "$AA_TSV"
    RC_AA=$?
    set -e
    read -r W_AA R_AA _ _ < <(parse_time_v_fields "${W42}/aa_only.time")
    if [[ "$RC_AA" -eq 0 && -f "$AA_TSV" ]]; then
        REC_AA="$(python3 "$METRICS_PY" recall "$AA_TSV" "$TRUTH_54M_GZ" --ks 100,500,1000)"
    else
        REC_AA='{}'
    fi
    python3 - "aa_only_sequence_s7.5" "$RC_AA" "$W_AA" "$R_AA" "$REC_AA" >> "$PARETO_JSONL" <<'PYEOF'
import json, sys
m, rc, w, r, rj = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), json.loads(sys.argv[5])
rec = {"method": m, "status": "ok" if rc == 0 else "failed", "exit_code": rc,
       "wall_s": round(w, 4), "ms_per_query": round(w * 1000.0 / 100.0, 4), "peak_rss_mb": round(r, 2)}
rec.update(rj)
print(json.dumps(rec))
PYEOF
    rm -rf "${W42}/tmp_aa" "$AA_TSV"

    # Point 4 & 5: ByteFold Stage-1 (C=40000 and C=0) on the exact same q100 for complete Pareto table
    for BFC in "$CASCADE_C" 0; do
        BF_TSV="${W42}/bf_c${BFC}.tsv"
        "$TIME_BIN" -v -o "${W42}/bf_c${BFC}.time" \
            "$SRC_BIN" "$Q100_CBIN_54M" "$CBIN_54M" "$BF_TSV" 1000 "$BFC" \
            -t "$MAX_THREADS" --idmap "$IDMAP_54M"
        read -r W_BF R_BF _ _ < <(parse_time_v_fields "${W42}/bf_c${BFC}.time")
        REC_BF="$(python3 "$METRICS_PY" recall "$BF_TSV" "$TRUTH_54M_GZ" --ks 100,500,1000)"
        python3 - "bytefold_stage1_C${BFC}" 0 "$W_BF" "$R_BF" "$REC_BF" >> "$PARETO_JSONL" <<'PYEOF'
import json, sys
m, rc, w, r, rj = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), json.loads(sys.argv[5])
rec = {"method": m, "status": "ok", "exit_code": rc,
       "wall_s": round(w, 4), "ms_per_query": round(w * 1000.0 / 100.0, 4), "peak_rss_mb": round(r, 2)}
rec.update(rj)
print(json.dumps(rec))
PYEOF
        rm -f "$BF_TSV"
    done

    python3 - "$PARETO_JSONL" "${DEEP_DIR}/pareto_66m.json" "$N_54M" "$MAX_THREADS" <<'PYEOF'
import json, sys
pts = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
out = {
    "dataset": "afdb50",
    "n_db_items": int(sys.argv[3]),
    "n_queries": 100,
    "threads": int(sys.argv[4]),
    "truth_reference": "foldseek_baseline_54m.tsv.gz (default -s 9.5, non-self alntmscore >= 0.50)",
    "methods": pts,
}
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"[Stage 4.2a] Wrote {sys.argv[2]} ({len(pts)} Pareto methods)")
PYEOF

    # --- 4.2b: 241.1M Foldseek --split-memory-limit 128G & 64G on Stage 2 q10 ---
    Q10_IDS_214M="${IDX_214M}/q10_fs_ids.txt"
    [[ -f "$Q10_IDS_214M" ]] || { echo "ERROR: Missing Stage 2 q10_fs_ids.txt in ${IDX_214M}" >&2; exit 1; }
    Q10_FSDB="${W42}/q10_214m_db"
    "$FOLDSEEK_BIN" createsubdb "$Q10_IDS_214M" "$RAW_214M" "$Q10_FSDB"
    "$FOLDSEEK_BIN" createsubdb "$Q10_IDS_214M" "${RAW_214M}_ss" "${Q10_FSDB}_ss"
    "$FOLDSEEK_BIN" createsubdb "$Q10_IDS_214M" "${RAW_214M}_h" "${Q10_FSDB}_h"
    if [[ -f "${RAW_214M}_ca.index" ]]; then
        "$FOLDSEEK_BIN" createsubdb "$Q10_IDS_214M" "${RAW_214M}_ca" "${Q10_FSDB}_ca"
    fi

    SPLIT_JSONL="${W42}/splitmem_runs.jsonl"
    : > "$SPLIT_JSONL"
    for LIM in 128G 64G; do
        echo "[Stage 4.2b] Probing Foldseek 241.1M --split-memory-limit ${LIM} (q=10, timeout=${SPLIT_TIMEOUT_S}s)..."
        STIME="${W42}/fs_split_${LIM}.time"
        STMP="${W42}/tmp_split_${LIM}"
        SALN="${W42}/aln_split_${LIM}"
        mkdir -p "$STMP"
        set +e
        timeout "$SPLIT_TIMEOUT_S" "$TIME_BIN" -v -o "$STIME" \
            "$FOLDSEEK_BIN" search "$Q10_FSDB" "$RAW_214M" "$SALN" "$STMP" \
            --threads "$MAX_THREADS" --split-memory-limit "$LIM" --max-seqs 1000 \
            > "${LOG_DIR}/4_2_fs_split_${LIM}.log" 2>&1
        SRC=$?
        set -e
        if [[ -f "$STIME" ]]; then
            read -r SW SR SMAJ SMIN < <(parse_time_v_fields "$STIME")
        else
            SW="0.0"; SR="0.0"; SMAJ="0"; SMIN="0"
        fi
        rm -rf "$STMP" "${SALN}"*
        python3 - "$LIM" "$SRC" "$SW" "$SR" "$SMAJ" "$SPLIT_TIMEOUT_S" >> "$SPLIT_JSONL" <<'PYEOF'
import json, sys
lim, rc = sys.argv[1], int(sys.argv[2])
wall_s, rss_mb, maj, tout = float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
if rc == 0:
    st = "completed"
elif rc == 124:
    st = "timeout"
elif rc == 137:
    st = "oom_killed"
else:
    st = "failed"
print(json.dumps({
    "split_memory_limit": lim,
    "status": st,
    "exit_code": rc,
    "timeout_limit_s": tout,
    "wall_s": round(wall_s, 4),
    "peak_rss_mb": round(rss_mb, 2),
    "major_page_faults": maj,
}))
PYEOF
    done

    python3 - "$SPLIT_JSONL" "${DEEP_DIR}/foldseek_splitmem_214m.json" "$N_214M" "$MAX_THREADS" <<'PYEOF'
import json, sys
runs = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
out = {
    "dataset": "afdb_full",
    "n_db_items": int(sys.argv[3]),
    "n_queries": 10,
    "threads": int(sys.argv[4]),
    "runs": runs,
}
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"[Stage 4.2b] Wrote {sys.argv[2]} ({len(runs)} split-memory probes)")
PYEOF

    rm -rf "$W42"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$DONE_42"
else
    echo "[Stage 4.2] Already completed (${DONE_42}), skipping."
fi

# ==============================================================================
# Sub-step 4.3: Anchor-CSLS Hubness Ablation across 66.7M & 241.1M
# ==============================================================================
DONE_43="${STATE_DIR}/4_3_csls_ablation.done"
if [[ ! -f "$DONE_43" ]]; then
    echo "[Stage 4.3] Running Anchor-CSLS ON vs --disable-csls ablation on 66.7M & 241.1M..."
    W43="${WORK_DIR}/s43_csls"
    rm -rf "$W43"
    mkdir -p "$W43"

    Q100_54M="${IDX_54M}/q100_4b.cbin"
    Q1000_54M="${IDX_54M}/q1000_4b.cbin"
    Q1000_214M="${IDX_214M}/q1000_4b.cbin"
    TRUTH_54M_GZ="${RES_DIR}/foldseek_baseline_54m.tsv.gz"

    # 66.7M Recall@K (q100, K=5000): CSLS ON vs OFF
    "$SRC_BIN" "$Q100_54M" "$CBIN_54M" "${W43}/m54_q100_on.tsv" 5000 "$CASCADE_C" -t "$MAX_THREADS" --idmap "$IDMAP_54M"
    "$SRC_BIN" "$Q100_54M" "$CBIN_54M" "${W43}/m54_q100_off.tsv" 5000 "$CASCADE_C" -t "$MAX_THREADS" --idmap "$IDMAP_54M" --disable-csls
    REC54_ON="$(python3 "$METRICS_PY" recall "${W43}/m54_q100_on.tsv" "$TRUTH_54M_GZ" --ks 100,500,1000,5000)"
    REC54_OFF="$(python3 "$METRICS_PY" recall "${W43}/m54_q100_off.tsv" "$TRUTH_54M_GZ" --ks 100,500,1000,5000)"
    rm -f "${W43}/m54_q100_on.tsv" "${W43}/m54_q100_off.tsv"

    # 66.7M Hubness (q1000, Top-500): CSLS ON vs OFF
    "$SRC_BIN" "$Q1000_54M" "$CBIN_54M" "${W43}/m54_q1000_on.tsv" 500 "$CASCADE_C" -t "$MAX_THREADS" --idmap "$IDMAP_54M"
    "$SRC_BIN" "$Q1000_54M" "$CBIN_54M" "${W43}/m54_q1000_off.tsv" 500 "$CASCADE_C" -t "$MAX_THREADS" --idmap "$IDMAP_54M" --disable-csls
    HUB54_ON="$(python3 "$METRICS_PY" hubness "${W43}/m54_q1000_on.tsv" --topk 500)"
    HUB54_OFF="$(python3 "$METRICS_PY" hubness "${W43}/m54_q1000_off.tsv" --topk 500)"
    rm -f "${W43}/m54_q1000_on.tsv" "${W43}/m54_q1000_off.tsv"

    # 241.1M Hubness (q1000, Top-500, --low-mem): CSLS ON vs OFF
    "$SRC_BIN" "$Q1000_214M" "$CBIN_214M" "${W43}/m214_q1000_on.tsv" 500 "$CASCADE_C" -t "$MAX_THREADS" --low-mem --idmap "$IDMAP_214M"
    "$SRC_BIN" "$Q1000_214M" "$CBIN_214M" "${W43}/m214_q1000_off.tsv" 500 "$CASCADE_C" -t "$MAX_THREADS" --low-mem --idmap "$IDMAP_214M" --disable-csls
    HUB214_ON="$(python3 "$METRICS_PY" hubness "${W43}/m214_q1000_on.tsv" --topk 500)"
    HUB214_OFF="$(python3 "$METRICS_PY" hubness "${W43}/m214_q1000_off.tsv" --topk 500)"
    rm -f "${W43}/m214_q1000_on.tsv" "${W43}/m214_q1000_off.tsv"

    python3 - "${DEEP_DIR}/csls_ablation_66m_214m.json" "$N_54M" "$N_214M" "$CASCADE_C" "$MAX_THREADS" \
              "$REC54_ON" "$REC54_OFF" "$HUB54_ON" "$HUB54_OFF" "$HUB214_ON" "$HUB214_OFF" <<'PYEOF'
import json, sys
out_path = sys.argv[1]
n54, n214, cc, nt = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
r_on, r_off = json.loads(sys.argv[6]), json.loads(sys.argv[7])
h54_on, h54_off = json.loads(sys.argv[8]), json.loads(sys.argv[9])
h214_on, h214_off = json.loads(sys.argv[10]), json.loads(sys.argv[11])

recall_delta = {
    f"delta_recall_at_{k}": round(r_on.get(f"recall_at_{k}", 0.0) - r_off.get(f"recall_at_{k}", 0.0), 6)
    for k in (100, 500, 1000, 5000)
}
out = {
    "cascade_C": cc,
    "threads": nt,
    "afdb50": {
        "n_db_items": n54,
        "recall_q100": {
            "csls_on": r_on,
            "csls_off": r_off,
            "delta_on_minus_off": recall_delta,
        },
        "hubness_q1000_top500": {
            "csls_on": h54_on,
            "csls_off": h54_off,
        },
    },
    "afdb_full": {
        "n_db_items": n214,
        "hubness_q1000_top500": {
            "csls_on": h214_on,
            "csls_off": h214_off,
        },
    },
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"[Stage 4.3] Wrote {out_path}")
PYEOF

    rm -rf "$W43"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$DONE_43"
else
    echo "[Stage 4.3] Already completed (${DONE_43}), skipping."
fi

# ==============================================================================
# Sub-step 4.4: 66.7M Twilight-Zone Stratified Recall & Error Attribution
# ==============================================================================
DONE_44="${STATE_DIR}/4_4_stratified_recall.done"
if [[ ! -f "$DONE_44" ]]; then
    echo "[Stage 4.4] Computing 66.7M twilight-zone stratified Recall@K (C=0 vs C=${CASCADE_C})..."
    W44="${WORK_DIR}/s44_stratified"
    rm -rf "$W44"
    mkdir -p "$W44"

    Q100_54M="${IDX_54M}/q100_4b.cbin"
    Q100_AA_54M="${IDX_54M}/q100_aa.fa"
    TRUTH_54M_GZ="${RES_DIR}/foldseek_baseline_54m.tsv.gz"

    "$SRC_BIN" "$Q100_54M" "$CBIN_54M" "${W44}/exact_c0.tsv" 5000 0 -t "$MAX_THREADS" --idmap "$IDMAP_54M"
    "$SRC_BIN" "$Q100_54M" "$CBIN_54M" "${W44}/cascade_c.tsv" 5000 "$CASCADE_C" -t "$MAX_THREADS" --idmap "$IDMAP_54M"

    python3 "$METRICS_PY" stratified \
        "$TRUTH_54M_GZ" "$Q100_AA_54M" \
        "${W44}/exact_c0.tsv" "${W44}/cascade_c.tsv" "$CASCADE_C" \
        "${DEEP_DIR}/stratified_recall_66m.csv"

    python3 "$METRICS_PY" diagnostics \
        "$TRUTH_54M_GZ" \
        "${W44}/exact_c0.tsv" "${W44}/cascade_c.tsv" "$CASCADE_C" \
        "${DEEP_DIR}/recall_diagnostics_66m.json"

    rm -rf "$W44"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$DONE_44"
else
    echo "[Stage 4.4] Already completed (${DONE_44}), skipping."
fi

# ==============================================================================
# Sub-step 4.5: Unified SCOPe40 Cross-Scale Scaling Law (3-Repeat Warm Variance)
# ==============================================================================
DONE_45="${STATE_DIR}/4_5_scope40_cross_scale.done"
if [[ ! -f "$DONE_45" ]]; then
    echo "[Stage 4.5] Running unified SCOPe40 q100 cross-scale warm benchmark (${SCOPE_REPEATS} repeats each)..."
    [[ -f "$SCOPE_Q100_AA" && -f "$SCOPE_Q100_3DI" ]] || {
        echo "ERROR: Missing unified SCOPe40 query FASTAs: ${SCOPE_Q100_AA}, ${SCOPE_Q100_3DI}" >&2
        exit 1
    }
    W45="${WORK_DIR}/s45_scope40"
    rm -rf "$W45"
    mkdir -p "$W45"

    SCOPE_CBIN="${W45}/scope40_q100_4b.cbin"
    "$ENC_BIN" "$MODEL_BENC" "$SCOPE_Q100_AA" "$SCOPE_Q100_3DI" "$SCOPE_CBIN" 4 -t "$MAX_THREADS" >/dev/null

    RUN_S45_JSONL="${W45}/scope40_runs.jsonl"
    : > "$RUN_S45_JSONL"

    run_scope_db() {
        local label="$1" cbin="$2" idmap="$3" n_items="$4" extra_flag="$5"
        echo "[Stage 4.5] Warm-up pass on ${label} (N=${n_items})..."
        local cmd_args=("$SCOPE_CBIN" "$cbin" "${W45}/warm_${label}.tsv" "$TOPK" "$CASCADE_C" -t "$MAX_THREADS" --idmap "$idmap")
        if [[ -n "$extra_flag" ]]; then
            cmd_args+=("$extra_flag")
        fi
        "$SRC_BIN" "${cmd_args[@]}" >/dev/null
        rm -f "${W45}/warm_${label}.tsv"

        for rep_i in $(seq 1 "$SCOPE_REPEATS"); do
            local r_tsv="${W45}/rep_${label}_${rep_i}.tsv"
            local r_time="${W45}/rep_${label}_${rep_i}.time"
            local r_lat="${W45}/rep_${label}_${rep_i}.lat"
            local r_sum="${W45}/rep_${label}_${rep_i}.sum.json"
            local r_args=("$SCOPE_CBIN" "$cbin" "$r_tsv" "$TOPK" "$CASCADE_C" -t "$MAX_THREADS" --idmap "$idmap" --latency-log "$r_lat")
            if [[ -n "$extra_flag" ]]; then
                r_args+=("$extra_flag")
            fi
            "$TIME_BIN" -v -o "$r_time" "$SRC_BIN" "${r_args[@]}" >/dev/null
            read -r RW RR _ _ < <(parse_time_v_fields "$r_time")
            summarize_latency_csv "$r_lat" "$r_sum"
            rm -f "$r_tsv" "$r_lat"
            python3 - "$label" "$rep_i" "$n_items" "$RW" "$RR" "$r_sum" >> "$RUN_S45_JSONL" <<'PYEOF'
import json, sys
lbl, ri, n_items = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
wall_s, rss_mb, sum_p = float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
lat = json.load(open(sum_p))
nq = int(lat.get("n_queries", 100))
gprot_s = (nq * n_items) / max(1e-9, wall_s) / 1e9
print(json.dumps({
    "db_label": lbl,
    "repeat": ri,
    "n_db_items": n_items,
    "n_queries": nq,
    "wall_s": round(wall_s, 6),
    "ms_per_query_wall": round(wall_s * 1000.0 / max(1, nq), 4),
    "gproteins_per_s": round(gprot_s, 4),
    "peak_rss_mb": round(rss_mb, 2),
    "latency_summary": lat,
}))
PYEOF
        done
    }

    run_scope_db "afdb50" "$CBIN_54M" "$IDMAP_54M" "$N_54M" ""
    run_scope_db "afdb_full" "$CBIN_214M" "$IDMAP_214M" "$N_214M" "--low-mem"

    python3 - "$RUN_S45_JSONL" "${DEEP_DIR}/scope40_cross_scale.json" "$MAX_THREADS" "$TOPK" "$CASCADE_C" "$SCOPE_REPEATS" <<'PYEOF'
import json, statistics, sys
from collections import defaultdict

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
by_db = defaultdict(list)
for r in rows:
    by_db[r["db_label"]].append(r)

def agg(lst):
    walls = [x["wall_s"] for x in lst]
    mpqs = [x["ms_per_query_wall"] for x in lst]
    gps = [x["gproteins_per_s"] for x in lst]
    rss = [x["peak_rss_mb"] for x in lst]
    return {
        "n_db_items": lst[0]["n_db_items"],
        "n_queries": lst[0]["n_queries"],
        "n_repeats": len(lst),
        "wall_s_mean": round(statistics.mean(walls), 4),
        "wall_s_sd": round(statistics.stdev(walls) if len(walls) > 1 else 0.0, 4),
        "ms_per_query_mean": round(statistics.mean(mpqs), 4),
        "ms_per_query_sd": round(statistics.stdev(mpqs) if len(mpqs) > 1 else 0.0, 4),
        "gproteins_per_s_mean": round(statistics.mean(gps), 4),
        "gproteins_per_s_sd": round(statistics.stdev(gps) if len(gps) > 1 else 0.0, 4),
        "peak_rss_mb_mean": round(statistics.mean(rss), 2),
        "repeats": lst,
    }

s50 = agg(by_db["afdb50"])
s214 = agg(by_db["afdb_full"])
n_ratio = s214["n_db_items"] / max(1, s50["n_db_items"])
w_ratio = s214["wall_s_mean"] / max(1e-9, s50["wall_s_mean"])
out = {
    "query_set": "scope40_q100",
    "threads": int(sys.argv[3]),
    "topk": int(sys.argv[4]),
    "cascade_C": int(sys.argv[5]),
    "repeats_per_db": int(sys.argv[6]),
    "databases": {
        "afdb50": s50,
        "afdb_full": s214,
    },
    "cross_scale_summary": {
        "db_size_ratio_full_over_50": round(n_ratio, 4),
        "wall_time_ratio_full_over_50": round(w_ratio, 4),
        "throughput_retention_ratio": round(s214["gproteins_per_s_mean"] / max(1e-9, s50["gproteins_per_s_mean"]), 4),
    },
}
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"[Stage 4.5] Wrote {sys.argv[2]} (size_ratio={n_ratio:.2f}x, wall_ratio={w_ratio:.2f}x)")
PYEOF

    rm -rf "$W45"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$DONE_45"
else
    echo "[Stage 4.5] Already completed (${DONE_45}), skipping."
fi

# ==============================================================================
# Sub-step 4.6: Dark Proteome Deep Verification Expansion (Top-2,000 Pairs + lDDT)
# ==============================================================================
DONE_46="${STATE_DIR}/4_6_dark_deep_verify.done"
if [[ ! -f "$DONE_46" ]]; then
    echo "[Stage 4.6] Expanding dark-proteome structural verification to Top-${DEEP_VERIFY_PAIRS} non-self pairs..."
    [[ -x "$FOLDSEEK_BIN" ]] || { echo "ERROR: Foldseek binary missing at ${FOLDSEEK_BIN}" >&2; exit 1; }
    W46="${WORK_DIR}/s46_dark_deep"
    rm -rf "$W46"
    mkdir -p "$W46"

    # Locate Stage 3 hits TSV (.tsv or .tsv.gz) and query Foldseek DB (with _ca)
    DARK_HITS_IN=""
    if [[ -f "${DARK_WORK_DIR}/${DARK_RUN_NAME}_topk.tsv" ]]; then
        DARK_HITS_IN="${DARK_WORK_DIR}/${DARK_RUN_NAME}_topk.tsv"
    elif [[ -f "${RES_DIR}/dark_proteome_topk.tsv.gz" ]]; then
        DARK_HITS_IN="${RES_DIR}/dark_proteome_topk.tsv.gz"
    else
        echo "ERROR: Missing Stage 3 dark proteome Top-K hits (run Stage 3 first)." >&2
        exit 1
    fi
    DARK_Q_FSDB="${DARK_Q_FSDB:-${DARK_WORK_DIR}/${DARK_RUN_NAME}_query_db}"
    [[ -f "${DARK_Q_FSDB}_ca.index" ]] || {
        echo "ERROR: Missing Stage 3 dark query Foldseek DB with _ca: ${DARK_Q_FSDB}_ca.index" >&2
        exit 1
    }
    [[ -f "${RAW_214M}_ca.index" ]] || {
        echo "ERROR: Missing 241.1M target _ca DB: ${RAW_214M}_ca.index" >&2
        exit 1
    }

    SEL_PAIRS="${W46}/top2000_pairs.tsv"
    python3 "$METRICS_PY" select-pairs "$DARK_HITS_IN" "$SEL_PAIRS" --max-pairs "$DEEP_VERIFY_PAIRS"

    T_IDS_46="${W46}/unique_t_ids.txt"
    PREF_46="${W46}/deep_pref"
    python3 - "$SEL_PAIRS" "$DARK_Q_FSDB" "$RAW_214M" "$T_IDS_46" "$PREF_46" <<'PYEOF'
import os, struct, sys
from collections import defaultdict

pairs_tsv, q_db, raw_db, t_ids_out, pref_out = sys.argv[1:6]

def open_shards(base):
    shards = []
    if os.path.exists(f"{base}.0") and (not os.path.exists(base) or os.path.getsize(base) == 0):
        k, cum = 0, 0
        while os.path.exists(f"{base}.{k}"):
            sz = os.path.getsize(f"{base}.{k}")
            shards.append((cum, sz, open(f"{base}.{k}", "rb")))
            cum += sz; k += 1
    else:
        shards.append((0, os.path.getsize(base), open(base, "rb")))
    return shards

def read_at(shards, off, length):
    rem, cur, out = length, off, bytearray()
    for start, sz, fp in shards:
        if cur < start + sz:
            l_off = cur - start
            take = min(rem, sz - l_off)
            fp.seek(l_off); out.extend(fp.read(take))
            cur += take; rem -= take
            if rem == 0: break
    return bytes(out)

q_acc_to_id = {}
q_sh = open_shards(q_db + "_h")
with open(q_db + "_h.index") as f:
    for line in f:
        rid, off, ln = map(int, line.split()[:3])
        hd = read_at(q_sh, off, ln).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore").lstrip(">")
        acc = hd.split()[0]
        q_acc_to_id[acc[:31]] = rid
        q_acc_to_id[acc] = rid
for _, _, fp in q_sh: fp.close()

needed_t = set()
pairs_by_q = defaultdict(list)
with open(pairs_tsv) as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) < 3: continue
        q, t, sc = p[0], p[1], int(p[2])
        pairs_by_q[q].append((t, sc))
        needed_t.add(t)

t_acc_to_id = {}
lookup_p = raw_db + ".lookup"
if os.path.exists(lookup_p):
    with open(lookup_p, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.split()
            if len(p) >= 2:
                tok = p[1]
                if tok in needed_t:
                    t_acc_to_id[tok] = int(p[0])
                elif tok[:31] in needed_t and tok[:31] not in t_acc_to_id:
                    t_acc_to_id[tok[:31]] = int(p[0])
                if len(t_acc_to_id) == len(needed_t): break
else:
    h_sh = open_shards(raw_db + "_h")
    with open(raw_db + "_h.index") as f:
        for line in f:
            rid, off, ln = map(int, line.split()[:3])
            hd = read_at(h_sh, off, ln).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore").lstrip(">")
            acc = hd.split()[0]
            if acc in needed_t:
                t_acc_to_id[acc] = rid
            elif acc[:31] in needed_t and acc[:31] not in t_acc_to_id:
                t_acc_to_id[acc[:31]] = rid
            if len(t_acc_to_id) == len(needed_t): break
    for _, _, fp in h_sh: fp.close()

with open(t_ids_out, "w") as f:
    for tid in sorted(set(t_acc_to_id.values())):
        f.write(f"{tid}\n")

by_q = defaultdict(list)
for q, lst in pairs_by_q.items():
    qk = q_acc_to_id.get(q)
    if qk is None: continue
    for t, sc in lst:
        tk = t_acc_to_id.get(t)
        if tk is not None:
            by_q[qk].append((tk, sc))

with open(pref_out, "wb") as fd, open(pref_out + ".index", "w") as fi:
    off = 0
    for qk in sorted(set(q_acc_to_id.values())):
        blob = "".join(f"{tk}\t{sc}\t0\n" for tk, sc in by_q.get(qk, [])).encode("ascii") + b"\x00"
        fd.write(blob)
        fi.write(f"{qk}\t{off}\t{len(blob)}\n")
        off += len(blob)
with open(pref_out + ".dbtype", "wb") as ft:
    ft.write(struct.pack("<i", 7))
print(f"[Stage 4.6] Mapped {len(t_acc_to_id)}/{len(needed_t)} unique targets across {len(by_q)} queries.")
PYEOF

    T_SUB_46="${W46}/t_subdb"
    "$FOLDSEEK_BIN" createsubdb "$T_IDS_46" "$RAW_214M" "$T_SUB_46"
    "$FOLDSEEK_BIN" createsubdb "$T_IDS_46" "${RAW_214M}_ss" "${T_SUB_46}_ss"
    "$FOLDSEEK_BIN" createsubdb "$T_IDS_46" "${RAW_214M}_h" "${T_SUB_46}_h"
    "$FOLDSEEK_BIN" createsubdb "$T_IDS_46" "${RAW_214M}_ca" "${T_SUB_46}_ca"

    V_ALN_46="${W46}/deep_aln"
    V_TSV_46="${W46}/dark_proteome_deep_verified.tsv"
    "$TIME_BIN" -v -o "${LOG_DIR}/4_6_dark_deep_align.time" \
        "$FOLDSEEK_BIN" structurealign "$DARK_Q_FSDB" "$T_SUB_46" "$PREF_46" "$V_ALN_46" \
        --alignment-type 2 -a 1 --threads "$MAX_THREADS"
    "$FOLDSEEK_BIN" convertalis "$DARK_Q_FSDB" "$T_SUB_46" "$V_ALN_46" "$V_TSV_46" \
        --threads "$MAX_THREADS" \
        --format-output "query,target,fident,alnlen,evalue,bits,alntmscore,qtmscore,ttmscore,lddt,qlen,tlen"

    DEEP_VER_GZ="${DEEP_DIR}/dark_proteome_deep_verified.tsv.gz"
    gzip -c -6 "$V_TSV_46" > "$DEEP_VER_GZ"

    # Write Stage 4.6 Top-50 (12-col with qlen/tlen) to dedicated deep_bench/ file
    # WITHOUT overwriting Stage 3's richer /data/results/dark_top50_cases.json
    DEEP_TOP50_JSON="${DEEP_DIR}/dark_top50_deep2000.json"
    python3 "$TOP50_PY" "$DEEP_VER_GZ" "$DEEP_TOP50_JSON" \
        --curated-tsv "$CURATED_DARK_TSV" --top-n 50

    # Write compact TM-score interval summary stats
    python3 - "$DEEP_TOP50_JSON" "${DEEP_DIR}/dark_proteome_deep_stats.json" "${LOG_DIR}/4_6_dark_deep_align.time" "$DEEP_VERIFY_PAIRS" <<'PYEOF'
import json, sys
top50 = json.load(open(sys.argv[1]))
stats = {
    "target_candidate_pairs_requested": int(sys.argv[4]),
    "total_alignments_scanned": top50["total_alignments_scanned"],
    "self_hits_excluded": top50["self_hits_excluded"],
    "non_self_alignments": top50["non_self_alignments"],
    "alntmscore_bins": top50.get("alntmscore_bins", {}),
    "strict_remote_homologs_count": top50["strict_remote_homologs_count"],
    "unique_dark_queries_with_strict_hit": top50["unique_dark_queries_with_strict_hit"],
    "top_cases_count": top50["top_cases_count"],
    "thresholds": top50["thresholds"],
}
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2)
print(f"[Stage 4.6] Wrote {sys.argv[2]}: {json.dumps(stats)}")
PYEOF

    rm -rf "$W46"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$DONE_46"
else
    echo "[Stage 4.6] Already completed (${DONE_46}), skipping."
fi

# ==============================================================================
# Sub-step 4.7: Merge deep_bench/ into export_bundle.tar.gz & Run QA Gate
# ==============================================================================
DONE_47="${STATE_DIR}/4_7_merge_bundle.done"
if [[ ! -f "$DONE_47" ]]; then
    echo "[Stage 4.7] Merging deep_bench/ into ${EXPORT_BUNDLE} & refreshing MANIFEST_SHA256.txt..."
    STAGE_PKG="${WORK_DIR}/bundle_merge_staging"
    rm -rf "$STAGE_PKG"
    mkdir -p "$STAGE_PKG/deep_bench" "$STAGE_PKG/sysinfo" "$STAGE_PKG/latency" "$STAGE_PKG/logs"

    if [[ -f "$EXPORT_BUNDLE" ]]; then
        tar -xzf "$EXPORT_BUNDLE" -C "$STAGE_PKG"
    else
        cp -f "${RES_DIR}"/*.csv "${RES_DIR}"/*.json "${RES_DIR}"/*.tsv.gz "${RES_DIR}"/perf_stat_*.log "$STAGE_PKG/" 2>/dev/null || true
        cp -f "${SYS_DIR}"/* "$STAGE_PKG/sysinfo/" 2>/dev/null || true
        for lf in "${LAT_DIR}"/*.tsv; do
            [[ -f "$lf" ]] || continue
            gzip -c -6 "$lf" > "${STAGE_PKG}/latency/$(basename "$lf").gz"
        done
        cp -f "${LAT_DIR}"/*.summary.json "$STAGE_PKG/latency/" 2>/dev/null || true
    fi

    # Refresh deep_bench/, dark_top50_cases.json, and Stage 4 .time logs
    cp -f "${DEEP_DIR}"/* "$STAGE_PKG/deep_bench/" 2>/dev/null || true
    cp -f "${RES_DIR}/dark_top50_cases.json" "$STAGE_PKG/" 2>/dev/null || true
    cp -f "${LOG_DIR}"/4_*.time "$STAGE_PKG/logs/" 2>/dev/null || true

    # Safety guard: strictly forbid large binary artifacts
    if find "$STAGE_PKG" -type f \( -name "*.cbin" -o -name "*.idmap" -o -name "*.benc" \) | grep -q .; then
        echo "ERROR: Forbidden large binary (.cbin/.idmap/.benc) detected in bundle staging!" >&2
        exit 1
    fi

    # Refresh MANIFEST_SHA256.txt deterministically
    rm -f "${STAGE_PKG}/MANIFEST_SHA256.txt"
    (
        cd "$STAGE_PKG"
        find . -type f ! -name "MANIFEST_SHA256.txt" -printf '%P\n' | LC_ALL=C sort | xargs -r sha256sum > MANIFEST_SHA256.txt
    )

    TMP_BUNDLE="${EXPORT_BUNDLE}.tmp.$$"
    tar -czf "$TMP_BUNDLE" -C "$STAGE_PKG" .
    mv -f "$TMP_BUNDLE" "$EXPORT_BUNDLE"

    BUNDLE_BYTES="$(stat -c %s "$EXPORT_BUNDLE")"
    BUNDLE_MB="$(awk "BEGIN {printf \"%.2f\", ${BUNDLE_BYTES}/1048576}")"
    SHA="$(sha256sum "$EXPORT_BUNDLE" | awk '{print $1}')"
    echo "[Stage 4.7] Updated ${EXPORT_BUNDLE}: ${BUNDLE_MB} MB (sha256=${SHA})"
    if (( BUNDLE_BYTES > MAX_BUNDLE_MB * 1048576 )); then
        echo "ERROR: Export bundle (${BUNDLE_MB} MB) exceeds hard limit MAX_BUNDLE_MB=${MAX_BUNDLE_MB} MB!" >&2
        exit 1
    fi

    if [[ "$SKIP_BUNDLE_VERIFY" != "1" ]]; then
        echo "[Stage 4.7] Running verify_export_bundle.py on merged bundle..."
        python3 "${SCRIPT_DIR}/verify_export_bundle.py" "$EXPORT_BUNDLE"
    fi

    rm -rf "$STAGE_PKG"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$DONE_47"
else
    echo "[Stage 4.7] Export bundle already merged & verified (${DONE_47})."
fi

echo "[Stage 4] All reviewer deep-bench experiments completed and verified!"
