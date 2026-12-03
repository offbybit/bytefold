#!/usr/bin/env bash
# Stage 3 (Dark Proteome Prefiltering & Low-Egress Export):
# Runs configurable dark-proteome Stage-1 prefiltering against AFDB50/AFDB214M and packs
# ONLY Top-K candidate hits + summary statistics into /data/results/export_bundle.tar.gz
# (keeping cloud egress traffic to tens of MB).
# Idempotent and resumable via .done markers.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

DATA_DIR="${DATA_DIR:-/data}"
RES_DIR="${DATA_DIR}/results"
WORK_DIR="${WORK_DIR:-${DATA_DIR}/dark_proteome}"
STATE_DIR="${DATA_DIR}/state"
LOG_DIR="${DATA_DIR}/logs"

# ---- Configurable Pipeline Interface ----
RUN_NAME="${RUN_NAME:-dark_proteome_v1}"
MODEL_BENC="${MODEL_BENC:-${DATA_DIR}/models/bytefold_d512.benc}"

# Provide EITHER (QUERY_AA_FA + QUERY_3DI_FA) OR QUERY_FOLDSEEK_DB:
QUERY_AA_FA="${QUERY_AA_FA:-${WORK_DIR}/queries_aa.fa}"
QUERY_3DI_FA="${QUERY_3DI_FA:-${WORK_DIR}/queries_3di.fa}"
QUERY_FOLDSEEK_DB="${QUERY_FOLDSEEK_DB:-}"

# Target ByteFold index (defaults to 214M if present, else 54M):
if [[ -z "${TARGET_CBIN:-}" ]]; then
    if [[ -f "${DATA_DIR}/index/afdb214m/afdb214m.cbin" ]]; then
        TARGET_CBIN="${DATA_DIR}/index/afdb214m/afdb214m.cbin"
        TARGET_IDMAP="${TARGET_IDMAP:-${DATA_DIR}/index/afdb214m/afdb214m.idmap}"
    else
        TARGET_CBIN="${DATA_DIR}/index/afdb50/afdb50.cbin"
        TARGET_IDMAP="${TARGET_IDMAP:-${DATA_DIR}/index/afdb50/afdb50.idmap}"
    fi
fi
TARGET_IDMAP="${TARGET_IDMAP:-}"

TOPK="${TOPK:-100}"                # Compact Top-K per dark-proteome query for low egress
CASCADE_C="${CASCADE_C:-20000}"
THREADS="${THREADS:-$(nproc)}"
LOW_MEM_FLAG="${LOW_MEM_FLAG:-}"   # Optional: "--low-mem"
EXPORT_BUNDLE="${EXPORT_BUNDLE:-${RES_DIR}/export_bundle.tar.gz}"
MAX_BUNDLE_MB="${MAX_BUNDLE_MB:-100}"

mkdir -p "$RES_DIR" "$WORK_DIR" "$STATE_DIR" "$LOG_DIR"

TIME_BIN="/usr/bin/time"
[[ -x "$TIME_BIN" ]] || { echo "ERROR: /usr/bin/time not found." >&2; exit 1; }
[[ -f "$MODEL_BENC" ]] || { echo "ERROR: Missing MODEL_BENC=${MODEL_BENC}" >&2; exit 1; }
[[ -f "$TARGET_CBIN" ]] || { echo "ERROR: Missing TARGET_CBIN=${TARGET_CBIN}" >&2; exit 1; }

make -C "$REPO_DIR" all >/dev/null
ENC_BIN="${REPO_DIR}/bin/bytefold_encode_db"
SRC_BIN="${REPO_DIR}/bin/bytefold_cascade_search"

Q_CBIN="${WORK_DIR}/${RUN_NAME}_queries_4b.cbin"
HITS_TSV="${WORK_DIR}/${RUN_NAME}_topk.tsv"
HITS_GZ="${WORK_DIR}/${RUN_NAME}_topk.tsv.gz"
SUMMARY_JSON="${WORK_DIR}/${RUN_NAME}_summary.json"
SUMMARY_CSV="${WORK_DIR}/${RUN_NAME}_top1_summary.csv"

# 1. Encode dark-proteome queries to 4-bit .cbin
ENC_DONE="${STATE_DIR}/3_encode_${RUN_NAME}.done"
if [[ ! -f "$ENC_DONE" ]]; then
    echo "[Stage 3] Encoding dark-proteome queries -> ${Q_CBIN} (threads=${THREADS})..."
    if [[ -n "$QUERY_FOLDSEEK_DB" ]]; then
        [[ -f "${QUERY_FOLDSEEK_DB}.index" ]] || { echo "ERROR: Missing ${QUERY_FOLDSEEK_DB}.index" >&2; exit 1; }
        "$TIME_BIN" -v -o "${LOG_DIR}/3_encode_${RUN_NAME}.time" \
            "$ENC_BIN" "$MODEL_BENC" --foldseek-db "$QUERY_FOLDSEEK_DB" "$Q_CBIN" 4 -t "$THREADS" \
            2>&1 | tee "${LOG_DIR}/3_encode_${RUN_NAME}.log"
    else
        [[ -f "$QUERY_AA_FA" && -f "$QUERY_3DI_FA" ]] || {
            echo "ERROR: Provide QUERY_FOLDSEEK_DB or both QUERY_AA_FA=${QUERY_AA_FA} and QUERY_3DI_FA=${QUERY_3DI_FA}" >&2
            exit 1
        }
        "$TIME_BIN" -v -o "${LOG_DIR}/3_encode_${RUN_NAME}.time" \
            "$ENC_BIN" "$MODEL_BENC" "$QUERY_AA_FA" "$QUERY_3DI_FA" "$Q_CBIN" 4 -t "$THREADS" \
            2>&1 | tee "${LOG_DIR}/3_encode_${RUN_NAME}.log"
    fi
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$ENC_DONE"
fi

# 2. Run Stage-1 Cascade prefiltering against target AFDB index
SEARCH_DONE="${STATE_DIR}/3_search_${RUN_NAME}.done"
if [[ ! -f "$SEARCH_DONE" ]]; then
    echo "[Stage 3] Searching ${Q_CBIN} vs ${TARGET_CBIN} (topk=${TOPK}, C=${CASCADE_C}, threads=${THREADS})..."
    SRC_ARGS=("$Q_CBIN" "$TARGET_CBIN" "$HITS_TSV" "$TOPK" "$CASCADE_C" -t "$THREADS")
    if [[ -n "$TARGET_IDMAP" && -f "$TARGET_IDMAP" ]]; then
        SRC_ARGS+=(--idmap "$TARGET_IDMAP")
    fi
    if [[ -n "$LOW_MEM_FLAG" ]]; then
        SRC_ARGS+=("$LOW_MEM_FLAG")
    fi
    "$TIME_BIN" -v -o "${LOG_DIR}/3_search_${RUN_NAME}.time" \
        "$SRC_BIN" "${SRC_ARGS[@]}" 2>&1 | tee "${LOG_DIR}/3_search_${RUN_NAME}.log"
    gzip -c -6 "$HITS_TSV" > "$HITS_GZ"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$SEARCH_DONE"
fi

# 3. Compute compact summary stats & pack low-egress export_bundle.tar.gz
BUNDLE_DONE="${STATE_DIR}/3_export_${RUN_NAME}.done"
if [[ ! -f "$BUNDLE_DONE" ]]; then
    echo "[Stage 3] Generating summary statistics & packing ${EXPORT_BUNDLE}..."
    python3 - "$HITS_TSV" "$SUMMARY_JSON" "$SUMMARY_CSV" "$RUN_NAME" "$TARGET_CBIN" "$TOPK" "$CASCADE_C" <<'PYEOF'
import csv, json, statistics, sys

hits_tsv, out_json, out_csv, run_name, target_cbin, topk, cascade_c = sys.argv[1:8]
top1_rows = []
top1_scores = []
all_hits = 0
seen_q = set()

with open(hits_tsv) as f:
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3:
            continue
        q, t, sc = parts[0], parts[1], int(parts[2])
        all_hits += 1
        if q not in seen_q:
            seen_q.add(q)
            top1_scores.append(sc)
            top1_rows.append({"query_id": q, "top1_target_id": t, "top1_score": sc})

with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["query_id", "top1_target_id", "top1_score"])
    w.writeheader()
    w.writerows(top1_rows)

top1_sorted = sorted(top1_scores)
def pct(arr, p):
    if not arr: return None
    idx = min(len(arr) - 1, max(0, int(round((p / 100.0) * (len(arr) - 1)))))
    return arr[idx]

summary = {
    "run_name": run_name,
    "target_cbin": target_cbin,
    "topk": int(topk),
    "cascade_C": int(cascade_c),
    "n_queries_with_hits": len(seen_q),
    "total_candidate_rows": all_hits,
    "top1_score_min": top1_sorted[0] if top1_sorted else None,
    "top1_score_p25": pct(top1_sorted, 25),
    "top1_score_median": statistics.median(top1_sorted) if top1_sorted else None,
    "top1_score_p75": pct(top1_sorted, 75),
    "top1_score_max": top1_sorted[-1] if top1_sorted else None,
}
with open(out_json, "w") as f:
    json.dump(summary, f, indent=2)
print(f"[Stage 3] Summary: {json.dumps(summary)}")
PYEOF

    # Collect ONLY compact results (Top-K gzipped hits + summaries + benchmark CSV/JSON + time logs)
    STAGE_PKG="${WORK_DIR}/bundle_staging"
    rm -rf "$STAGE_PKG"
    mkdir -p "$STAGE_PKG/logs" "$STAGE_PKG/bench"
    cp "$HITS_GZ" "$SUMMARY_JSON" "$SUMMARY_CSV" "$STAGE_PKG/"
    cp -f "${RES_DIR}"/bench_*.csv "${RES_DIR}"/bench_*.json "${RES_DIR}"/manifest_*.json "$STAGE_PKG/bench/" 2>/dev/null || true
    cp -f "${LOG_DIR}"/*.time "$STAGE_PKG/logs/" 2>/dev/null || true

    tar -czf "$EXPORT_BUNDLE" -C "$STAGE_PKG" .
    rm -rf "$STAGE_PKG"

    BUNDLE_BYTES="$(stat -c %s "$EXPORT_BUNDLE")"
    BUNDLE_MB="$(awk "BEGIN {printf \"%.2f\", ${BUNDLE_BYTES}/1048576}")"
    SHA="$(sha256sum "$EXPORT_BUNDLE" | awk '{print $1}')"
    echo "[Stage 3] Export bundle ready: ${EXPORT_BUNDLE} (${BUNDLE_MB} MB, sha256=${SHA})"
    if (( BUNDLE_BYTES > MAX_BUNDLE_MB * 1048576 )); then
        echo "[Stage 3] WARN: Export bundle (${BUNDLE_MB} MB) exceeds soft cap MAX_BUNDLE_MB=${MAX_BUNDLE_MB} MB." >&2
    fi
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$BUNDLE_DONE"
else
    echo "[Stage 3] Export bundle already packed (${BUNDLE_DONE}): ${EXPORT_BUNDLE}"
fi
