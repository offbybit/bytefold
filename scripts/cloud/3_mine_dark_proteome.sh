#!/usr/bin/env bash
# Stage 3 (Dark Proteome Prefiltering, In-Place TM-score Structural Verification & Verified Export Bundle):
# 1. Runs ByteFold Stage-1 prefiltering on dark-proteome queries against AFDB214M / AFDB50.
# 2. Performs in-place structural verification (VERIFY_TOP_N=50) against mounted /data/raw AFDB (_ca)
#    via createsubdb + foldseek structurealign + convertalis -> dark_proteome_verified_alignments.tsv.gz.
# 3. Packages ONLY compact results (CSVs, JSONs, gzipped latency logs, sysinfo, cloud_isa_audit.log,
#    perf logs, Foldseek baseline, verified alignments, MANIFEST_SHA256.txt) into
#    /data/results/export_bundle.tar.gz (< 200 MB, strictly excluding .cbin/.idmap/raw DBs).
# 4. Runs verify_export_bundle.py BEFORE finalizing; aborts non-zero on ANY FAIL.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=lib_telemetry.sh
source "${SCRIPT_DIR}/lib_telemetry.sh"

DATA_DIR="${DATA_DIR:-/data}"
RES_DIR="${DATA_DIR}/results"
LAT_DIR="${RES_DIR}/latency"
SYS_DIR="${RES_DIR}/sysinfo"
WORK_DIR="${WORK_DIR:-${DATA_DIR}/dark_proteome}"
STATE_DIR="${DATA_DIR}/state"
LOG_DIR="${DATA_DIR}/logs"
FOLDSEEK_BIN="${FOLDSEEK_BIN:-${DATA_DIR}/tools/foldseek/bin/foldseek}"

RUN_NAME="${RUN_NAME:-dark_proteome_v1}"
MODEL_BENC="${MODEL_BENC:-${DATA_DIR}/models/bytefold_d512.benc}"

# Provide EITHER:
#   - QUERY_FOLDSEEK_DB (external Foldseek DB with _ca), OR
#   - QUERY_AA_FA + QUERY_3DI_FA (external FASTA pair), OR
#   - Leave both unset (DEFAULT): zero-copy createsubdb from TARGET_RAW_DB using
#     curated_dark_queries_2000.tsv (auto-fallback to deterministic stride sampling
#     if fewer than MIN_CURATED_MATCHES entries match).
QUERY_FOLDSEEK_DB="${QUERY_FOLDSEEK_DB:-}"
QUERY_AA_FA="${QUERY_AA_FA:-}"
QUERY_3DI_FA="${QUERY_3DI_FA:-}"
CURATED_DARK_TSV="${CURATED_DARK_TSV:-${SCRIPT_DIR}/curated_dark_queries_2000.tsv}"
MIN_CURATED_MATCHES="${MIN_CURATED_MATCHES:-100}"
FALLBACK_SAMPLE_N="${FALLBACK_SAMPLE_N:-1000}"

# Target ByteFold index + matching raw Foldseek DB (with _ca) for in-place verification
if [[ -z "${TARGET_CBIN:-}" ]]; then
    if [[ -f "${DATA_DIR}/index/afdb214m/afdb214m.cbin" ]]; then
        TARGET_CBIN="${DATA_DIR}/index/afdb214m/afdb214m.cbin"
        TARGET_IDMAP="${TARGET_IDMAP:-${DATA_DIR}/index/afdb214m/afdb214m.idmap}"
        if [[ -z "${TARGET_RAW_DB:-}" ]]; then
            if [[ -f "${DATA_DIR}/raw/afdb214m/afdb214m.index" ]]; then
                TARGET_RAW_DB="${DATA_DIR}/raw/afdb214m/afdb214m"
            elif [[ -f "${DATA_DIR}/raw/afdb/afdb.index" ]]; then
                TARGET_RAW_DB="${DATA_DIR}/raw/afdb/afdb"
            fi
        fi
    elif [[ -f "${DATA_DIR}/index/afdb/afdb.cbin" ]]; then
        TARGET_CBIN="${DATA_DIR}/index/afdb/afdb.cbin"
        TARGET_IDMAP="${TARGET_IDMAP:-${DATA_DIR}/index/afdb/afdb.idmap}"
        TARGET_RAW_DB="${TARGET_RAW_DB:-${DATA_DIR}/raw/afdb/afdb}"
    else
        TARGET_CBIN="${DATA_DIR}/index/afdb50/afdb50.cbin"
        TARGET_IDMAP="${TARGET_IDMAP:-${DATA_DIR}/index/afdb50/afdb50.idmap}"
        TARGET_RAW_DB="${TARGET_RAW_DB:-${DATA_DIR}/raw/afdb50/afdb50}"
    fi
fi
TARGET_IDMAP="${TARGET_IDMAP:-}"
if [[ -z "${TARGET_RAW_DB:-}" ]]; then
    if [[ -f "${DATA_DIR}/raw/afdb214m/afdb214m.index" ]]; then
        TARGET_RAW_DB="${DATA_DIR}/raw/afdb214m/afdb214m"
    elif [[ -f "${DATA_DIR}/raw/afdb/afdb.index" ]]; then
        TARGET_RAW_DB="${DATA_DIR}/raw/afdb/afdb"
    else
        TARGET_RAW_DB="${DATA_DIR}/raw/afdb50/afdb50"
    fi
fi

TOPK="${TOPK:-100}"
VERIFY_TOP_N="${VERIFY_TOP_N:-50}"
CASCADE_C="${CASCADE_C:-40000}"
THREADS="${THREADS:-$(nproc)}"
LOW_MEM_FLAG="${LOW_MEM_FLAG:-}"
EXPORT_BUNDLE="${EXPORT_BUNDLE:-${RES_DIR}/export_bundle.tar.gz}"
MAX_BUNDLE_MB="${MAX_BUNDLE_MB:-200}"
SKIP_BUNDLE_VERIFY="${SKIP_BUNDLE_VERIFY:-0}"

mkdir -p "$RES_DIR" "$LAT_DIR" "$SYS_DIR" "$WORK_DIR" "$STATE_DIR" "$LOG_DIR"

TIME_BIN="/usr/bin/time"
[[ -x "$TIME_BIN" ]] || { echo "ERROR: /usr/bin/time not found." >&2; exit 1; }
[[ -f "$MODEL_BENC" ]] || { echo "ERROR: Missing MODEL_BENC=${MODEL_BENC}" >&2; exit 1; }
[[ -f "$TARGET_CBIN" ]] || { echo "ERROR: Missing TARGET_CBIN=${TARGET_CBIN}" >&2; exit 1; }

make -C "$REPO_DIR" all >/dev/null
ENC_BIN="${REPO_DIR}/bin/bytefold_encode_db"
SRC_BIN="${REPO_DIR}/bin/bytefold_cascade_search"

Q_CBIN="${WORK_DIR}/${RUN_NAME}_queries_4b.cbin"
HITS_TSV="${WORK_DIR}/${RUN_NAME}_topk.tsv"
HITS_GZ="${RES_DIR}/dark_proteome_topk.tsv.gz"
LAT_DARK="${LAT_DIR}/lat_dark_proteome.tsv"
VERIFIED_GZ="${RES_DIR}/dark_proteome_verified_alignments.tsv.gz"
TOP50_JSON="${RES_DIR}/dark_top50_cases.json"
SUMMARY_JSON="${RES_DIR}/dark_proteome_summary.json"
SUMMARY_CSV="${RES_DIR}/dark_proteome_top1_summary.csv"
Q_SOURCE_JSON="${WORK_DIR}/${RUN_NAME}_query_source.json"

# ------------------------------------------------------------------
# Sub-step 3.0: Default curated dark-proteome query subdb (zero-copy createsubdb)
# ------------------------------------------------------------------
if [[ -z "$QUERY_FOLDSEEK_DB" && ( -z "$QUERY_AA_FA" || ! -f "$QUERY_AA_FA" ) ]]; then
    AUTO_Q_DB="${WORK_DIR}/${RUN_NAME}_query_db"
    PREP_DONE="${STATE_DIR}/3_prep_queries_${RUN_NAME}.done"
    if [[ ! -f "$PREP_DONE" ]]; then
        echo "[Stage 3.0] Preparing dark-proteome query subdb from ${TARGET_RAW_DB} using ${CURATED_DARK_TSV}..."
        [[ -x "$FOLDSEEK_BIN" ]] || { echo "ERROR: Foldseek binary missing at ${FOLDSEEK_BIN}" >&2; exit 1; }
        [[ -f "${TARGET_RAW_DB}_h.index" ]] || { echo "ERROR: Missing ${TARGET_RAW_DB}_h.index" >&2; exit 1; }
        Q_IDS_FILE="${WORK_DIR}/${RUN_NAME}_query_ids.txt"

        python3 - "$CURATED_DARK_TSV" "$TARGET_RAW_DB" "$MIN_CURATED_MATCHES" "$FALLBACK_SAMPLE_N" "$Q_IDS_FILE" "$Q_SOURCE_JSON" <<'PYEOF'
import json, os, sys

curated_tsv, raw_db, min_matches, fallback_n, out_ids, out_meta = (
    sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
)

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
            if rem == 0:
                break
    return bytes(out)

def parse_acc(token):
    if token.startswith("AF-"):
        parts = token.split("-")
        if len(parts) >= 2:
            return parts[1], (len(parts) >= 3 and parts[2] == "F1")
    if "|" in token:
        parts = token.split("|")
        if len(parts) >= 2 and parts[1]:
            return parts[1], True
    return token, True

wanted = set()
if curated_tsv and os.path.isfile(curated_tsv):
    with open(curated_tsv, "r", encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            acc = s.split("\t")[0].strip()
            if acc:
                wanted.add(acc)

matched_best = {}   # acc -> (is_f1, rid)
matched_f1_count = 0
scan_source = "none"

if wanted:
    lookup_p = raw_db + ".lookup"
    if os.path.isfile(lookup_p) and os.path.getsize(lookup_p) > 0:
        scan_source = "lookup"
        with open(lookup_p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                p = line.split("\t", 2)
                if len(p) < 2:
                    p = line.split()
                    if len(p) < 2:
                        continue
                tok = p[1].strip().split()[0]
                acc, is_f1 = parse_acc(tok)
                if acc in wanted:
                    prev = matched_best.get(acc)
                    if prev is None:
                        matched_best[acc] = (is_f1, int(p[0]))
                        if is_f1:
                            matched_f1_count += 1
                    elif is_f1 and not prev[0]:
                        matched_best[acc] = (True, int(p[0]))
                        matched_f1_count += 1
                    if matched_f1_count == len(wanted):
                        break

    if len(matched_best) < min_matches:
        scan_source = "header_db"
        h_sh = open_shards(raw_db + "_h")
        with open(raw_db + "_h.index", "r", encoding="ascii", errors="ignore") as f:
            for line in f:
                p = line.split()
                if len(p) < 3:
                    continue
                rid, off, ln = int(p[0]), int(p[1]), int(p[2])
                hd = read_at(h_sh, off, ln).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore").lstrip(">")
                if not hd:
                    continue
                tok = hd.split()[0]
                acc, is_f1 = parse_acc(tok)
                if acc in wanted:
                    prev = matched_best.get(acc)
                    if prev is None:
                        matched_best[acc] = (is_f1, rid)
                        if is_f1:
                            matched_f1_count += 1
                    elif is_f1 and not prev[0]:
                        matched_best[acc] = (True, rid)
                        matched_f1_count += 1
                    if matched_f1_count == len(wanted):
                        break
        for _, _, fp in h_sh:
            fp.close()

used_mode = "curated_dark_queries"
if len(matched_best) >= min_matches:
    selected_ids = sorted({rid for _, rid in matched_best.values()})
else:
    used_mode = "fallback_stride_sample"
    print(
        f"[Stage 3.0] WARN: Curated dark queries matched only {len(matched_best)}/{len(wanted)} "
        f"(< MIN_CURATED_MATCHES={min_matches}); falling back to deterministic stride sampling "
        f"(N={fallback_n}) from {raw_db}.index.",
        file=sys.stderr,
    )
    all_rids = []
    with open(raw_db + ".index", "r", encoding="ascii", errors="ignore") as f:
        for line in f:
            p = line.split()
            if p:
                all_rids.append(int(p[0]))
    if not all_rids:
        raise RuntimeError(f"No entries found in {raw_db}.index")
    n_take = min(fallback_n, len(all_rids))
    step = max(1, len(all_rids) // n_take)
    selected_ids = sorted(all_rids[::step][:n_take])

with open(out_ids, "w", encoding="ascii") as f:
    for rid in selected_ids:
        f.write(f"{rid}\n")

meta = {
    "mode": used_mode,
    "scan_source": scan_source,
    "curated_tsv": os.path.basename(curated_tsv) if curated_tsv else "",
    "curated_requested": len(wanted),
    "curated_matched": len(matched_best),
    "min_curated_matches": min_matches,
    "selected_query_count": len(selected_ids),
    "target_raw_db": raw_db,
}
with open(out_meta, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print(
    f"[Stage 3.0] mode={used_mode} (scan={scan_source}): "
    f"matched={len(matched_best)}/{len(wanted)}, selected={len(selected_ids)} query IDs."
)
PYEOF

        rm -f "${AUTO_Q_DB}" "${AUTO_Q_DB}".* "${AUTO_Q_DB}"_*
        "$FOLDSEEK_BIN" createsubdb "$Q_IDS_FILE" "$TARGET_RAW_DB" "$AUTO_Q_DB"
        "$FOLDSEEK_BIN" createsubdb "$Q_IDS_FILE" "${TARGET_RAW_DB}_ss" "${AUTO_Q_DB}_ss"
        "$FOLDSEEK_BIN" createsubdb "$Q_IDS_FILE" "${TARGET_RAW_DB}_h" "${AUTO_Q_DB}_h"
        if [[ -f "${TARGET_RAW_DB}_ca.index" ]]; then
            "$FOLDSEEK_BIN" createsubdb "$Q_IDS_FILE" "${TARGET_RAW_DB}_ca" "${AUTO_Q_DB}_ca"
        fi
        date -u +"%Y-%m-%dT%H:%M:%SZ" > "$PREP_DONE"
    fi
    QUERY_FOLDSEEK_DB="$AUTO_Q_DB"
fi

# ------------------------------------------------------------------
# Sub-step 3.1: Encode dark-proteome queries
# ------------------------------------------------------------------
ENC_DONE="${STATE_DIR}/3_encode_${RUN_NAME}.done"
if [[ ! -f "$ENC_DONE" ]]; then
    echo "[Stage 3.1] Encoding dark-proteome queries -> ${Q_CBIN} (threads=${THREADS})..."
    if [[ -n "$QUERY_FOLDSEEK_DB" ]]; then
        [[ -f "${QUERY_FOLDSEEK_DB}.index" ]] || { echo "ERROR: Missing ${QUERY_FOLDSEEK_DB}.index" >&2; exit 1; }
        "$TIME_BIN" -v -o "${LOG_DIR}/3_encode_${RUN_NAME}.time" \
            "$ENC_BIN" "$MODEL_BENC" --foldseek-db "$QUERY_FOLDSEEK_DB" "$Q_CBIN" 4 -t "$THREADS" \
            2>&1 | tee "${LOG_DIR}/3_encode_${RUN_NAME}.log"
    else
        [[ -f "$QUERY_AA_FA" && -f "$QUERY_3DI_FA" ]] || {
            echo "ERROR: Provide QUERY_FOLDSEEK_DB or both QUERY_AA_FA and QUERY_3DI_FA." >&2
            exit 1
        }
        "$TIME_BIN" -v -o "${LOG_DIR}/3_encode_${RUN_NAME}.time" \
            "$ENC_BIN" "$MODEL_BENC" "$QUERY_AA_FA" "$QUERY_3DI_FA" "$Q_CBIN" 4 -t "$THREADS" \
            2>&1 | tee "${LOG_DIR}/3_encode_${RUN_NAME}.log"
    fi
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$ENC_DONE"
fi

# ------------------------------------------------------------------
# Sub-step 3.2: ByteFold Stage-1 prefiltering
# ------------------------------------------------------------------
SEARCH_DONE="${STATE_DIR}/3_search_${RUN_NAME}.done"
if [[ ! -f "$SEARCH_DONE" ]]; then
    echo "[Stage 3.2] Prefiltering dark proteome vs ${TARGET_CBIN} (K=${TOPK}, C=${CASCADE_C}, t=${THREADS})..."
    SRC_ARGS=("$Q_CBIN" "$TARGET_CBIN" "$HITS_TSV" "$TOPK" "$CASCADE_C" -t "$THREADS" --latency-log "$LAT_DARK")
    if [[ -n "$TARGET_IDMAP" && -f "$TARGET_IDMAP" ]]; then
        SRC_ARGS+=(--idmap "$TARGET_IDMAP")
    fi
    if [[ -n "$LOW_MEM_FLAG" ]]; then
        SRC_ARGS+=("$LOW_MEM_FLAG")
    fi
    "$TIME_BIN" -v -o "${LOG_DIR}/3_search_${RUN_NAME}.time" \
        "$SRC_BIN" "${SRC_ARGS[@]}" 2>&1 | tee "${LOG_DIR}/3_search_${RUN_NAME}.log"
    summarize_latency_csv "$LAT_DARK" "${LAT_DIR}/lat_dark_proteome.summary.json"
    gzip -c -6 "$HITS_TSV" > "$HITS_GZ"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$SEARCH_DONE"
fi

# ------------------------------------------------------------------
# Sub-step 3.3: In-place Foldseek structural verification (VERIFY_TOP_N=50)
# ------------------------------------------------------------------
VERIFY_DONE="${STATE_DIR}/3_verify_struct_${RUN_NAME}.done"
if [[ ! -f "$VERIFY_DONE" ]]; then
    echo "[Stage 3.3] Running in-place Foldseek structural verification (top-${VERIFY_TOP_N}/query)..."
    [[ -x "$FOLDSEEK_BIN" ]] || { echo "ERROR: Foldseek binary missing at ${FOLDSEEK_BIN}" >&2; exit 1; }
    [[ -n "$QUERY_FOLDSEEK_DB" ]] || {
        echo "ERROR: In-place TM-score verification requires QUERY_FOLDSEEK_DB (with _ca coordinates)." >&2
        exit 1
    }
    [[ -f "${TARGET_RAW_DB}_ca.index" ]] || {
        echo "ERROR: Missing target _ca coordinate DB: ${TARGET_RAW_DB}_ca.index" >&2
        exit 1
    }

    V_WORK="${WORK_DIR}/verify_struct_${RUN_NAME}"
    rm -rf "$V_WORK"
    mkdir -p "$V_WORK"

    T_IDS_FILE="${V_WORK}/unique_target_ids.txt"
    PREF_DB="${V_WORK}/dark_pref"
    python3 - "$HITS_TSV" "$VERIFY_TOP_N" "$QUERY_FOLDSEEK_DB" "$TARGET_RAW_DB" "$T_IDS_FILE" "$PREF_DB" <<'PYEOF'
import os, struct, sys
from collections import defaultdict

hits_tsv, top_n = sys.argv[1], int(sys.argv[2])
q_db, raw_db, t_ids_out, pref_out = sys.argv[3:7]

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

def parse_acc(token):
    if token.startswith("AF-"):
        parts = token.split("-")
        if len(parts) >= 2:
            return parts[1]
    if "|" in token:
        parts = token.split("|")
        if len(parts) >= 2 and parts[1]:
            return parts[1]
    return token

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
top_hits = defaultdict(list)
self_skipped = 0
with open(hits_tsv) as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) < 3: continue
        q, t, sc = p[0], p[1], int(p[2])
        if q == t or parse_acc(q) == parse_acc(t):
            self_skipped += 1
            continue
        if len(top_hits[q]) < top_n:
            top_hits[q].append((t, sc))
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
for q, lst in top_hits.items():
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
print(f"[Stage 3.3] Mapped {len(t_acc_to_id)}/{len(needed_t)} unique non-self target IDs across {len(by_q)} queries (skipped {self_skipped} self-hits).")
PYEOF

    T_SUB="${V_WORK}/t_subdb"
    "$FOLDSEEK_BIN" createsubdb "$T_IDS_FILE" "$TARGET_RAW_DB" "$T_SUB"
    "$FOLDSEEK_BIN" createsubdb "$T_IDS_FILE" "${TARGET_RAW_DB}_ss" "${T_SUB}_ss"
    "$FOLDSEEK_BIN" createsubdb "$T_IDS_FILE" "${TARGET_RAW_DB}_h" "${T_SUB}_h"
    "$FOLDSEEK_BIN" createsubdb "$T_IDS_FILE" "${TARGET_RAW_DB}_ca" "${T_SUB}_ca"

    V_ALN="${V_WORK}/verified_aln"
    V_TSV="${V_WORK}/dark_proteome_verified_alignments.tsv"
    "$TIME_BIN" -v -o "${LOG_DIR}/3_verify_align_${RUN_NAME}.time" \
        "$FOLDSEEK_BIN" structurealign "$QUERY_FOLDSEEK_DB" "$T_SUB" "$PREF_DB" "$V_ALN" \
        --alignment-type 2 -a 1 --threads "$THREADS"
    "$FOLDSEEK_BIN" convertalis "$QUERY_FOLDSEEK_DB" "$T_SUB" "$V_ALN" "$V_TSV" \
        --threads "$THREADS" \
        --format-output "query,target,fident,alnlen,evalue,bits,alntmscore,qtmscore,ttmscore,lddt"

    gzip -c -6 "$V_TSV" > "$VERIFIED_GZ"
    rm -rf "$V_WORK"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$VERIFY_DONE"
fi

# ------------------------------------------------------------------
# Sub-step 3.4: Remote homology Top-50 discovery filter, summary stats,
#               MANIFEST_SHA256.txt, export_bundle.tar.gz & QA Gate
# ------------------------------------------------------------------
BUNDLE_DONE="${STATE_DIR}/3_export_${RUN_NAME}.done"
if [[ ! -f "$BUNDLE_DONE" ]]; then
    echo "[Stage 3.4] Extracting Top-50 strict remote homologs -> ${TOP50_JSON}..."
    python3 "${SCRIPT_DIR}/extract_dark_top50.py" \
        "$VERIFIED_GZ" "$TOP50_JSON" \
        --curated-tsv "$CURATED_DARK_TSV" \
        --top-n 50

    echo "[Stage 3.4] Computing summary stats & staging low-egress export bundle..."
    python3 - "$HITS_TSV" "$VERIFIED_GZ" "$TOP50_JSON" "$Q_SOURCE_JSON" "$SUMMARY_JSON" "$SUMMARY_CSV" "$RUN_NAME" "$TARGET_CBIN" "$TOPK" "$CASCADE_C" <<'PYEOF'
import csv, gzip, json, os, statistics, sys

hits_tsv, ver_gz, top50_json, qsrc_json, out_json, out_csv, run_name, target_cbin, topk, cascade_c = sys.argv[1:11]
top1_rows, top1_scores, seen_q = [], [], set()
all_hits = 0
with open(hits_tsv) as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) < 3: continue
        q, t, sc = p[0], p[1], int(p[2])
        all_hits += 1
        if q not in seen_q:
            seen_q.add(q)
            top1_scores.append(sc)
            top1_rows.append({"query_id": q, "top1_target_id": t, "top1_score": sc})

with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["query_id", "top1_target_id", "top1_score"])
    w.writeheader()
    w.writerows(top1_rows)

n_ver, n_tm05 = 0, 0
with gzip.open(ver_gz, "rt", encoding="utf-8") as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) >= 9:
            n_ver += 1
            if float(p[6]) >= 0.5:
                n_tm05 += 1

top50_meta = {}
if os.path.isfile(top50_json):
    with open(top50_json, "r", encoding="utf-8") as f:
        top50_meta = json.load(f)

qsrc_meta = {}
if os.path.isfile(qsrc_json):
    with open(qsrc_json, "r", encoding="utf-8") as f:
        qsrc_meta = json.load(f)

top1_sorted = sorted(top1_scores)
summary = {
    "run_name": run_name,
    "target_cbin": target_cbin,
    "query_source_mode": qsrc_meta.get("mode", "external"),
    "curated_queries_matched": int(qsrc_meta.get("curated_matched", 0)),
    "topk": int(topk),
    "cascade_C": int(cascade_c),
    "n_queries_with_hits": len(seen_q),
    "total_candidate_rows": all_hits,
    "top1_score_min": top1_sorted[0] if top1_sorted else 0,
    "top1_score_median": float(statistics.median(top1_sorted)) if top1_sorted else 0.0,
    "top1_score_max": top1_sorted[-1] if top1_sorted else 0,
    "verified_alignments_total": n_ver,
    "verified_alignments_tm_ge_05": n_tm05,
    "strict_remote_homologs_total": int(top50_meta.get("strict_remote_homologs_count", 0)),
    "dark_top50_cases_count": int(top50_meta.get("top_cases_count", 0)),
}
with open(out_json, "w") as f:
    json.dump(summary, f, indent=2)
print(f"[Stage 3.4] Dark proteome summary: {json.dumps(summary)}")
PYEOF

    STAGE_PKG="${WORK_DIR}/bundle_staging"
    rm -rf "$STAGE_PKG"
    mkdir -p "$STAGE_PKG/sysinfo" "$STAGE_PKG/latency" "$STAGE_PKG/logs"

    # Copy ONLY compact result artifacts (strictly NO .cbin, .idmap, or raw DBs)
    cp -f "${RES_DIR}"/*.csv "${RES_DIR}"/*.json "${RES_DIR}"/*.tsv.gz "${RES_DIR}"/perf_stat_*.log "$STAGE_PKG/" 2>/dev/null || true
    cp -f "${SYS_DIR}"/* "$STAGE_PKG/sysinfo/" 2>/dev/null || true
    cp -f "${LOG_DIR}"/*.time "$STAGE_PKG/logs/" 2>/dev/null || true

    # Compress all per-query latency logs into bundle/latency/*.tsv.gz
    for lf in "${LAT_DIR}"/*.tsv; do
        [[ -f "$lf" ]] || continue
        gzip -c -6 "$lf" > "${STAGE_PKG}/latency/$(basename "$lf").gz"
    done
    cp -f "${LAT_DIR}"/*.summary.json "$STAGE_PKG/latency/" 2>/dev/null || true

    # Safety guard: ensure zero forbidden large binary files slipped into staging
    if find "$STAGE_PKG" -type f \( -name "*.cbin" -o -name "*.idmap" -o -name "*.benc" \) | grep -q .; then
        echo "ERROR: Forbidden large binary (.cbin/.idmap/.benc) detected in bundle staging!" >&2
        exit 1
    fi

    # Generate MANIFEST_SHA256.txt over all staged files (deterministic sorted order)
    (
        cd "$STAGE_PKG"
        find . -type f ! -name "MANIFEST_SHA256.txt" -printf '%P\n' | LC_ALL=C sort | xargs -r sha256sum > MANIFEST_SHA256.txt
    )

    # Pack tarball
    tar -czf "$EXPORT_BUNDLE" -C "$STAGE_PKG" .
    BUNDLE_BYTES="$(stat -c %s "$EXPORT_BUNDLE")"
    BUNDLE_MB="$(awk "BEGIN {printf \"%.2f\", ${BUNDLE_BYTES}/1048576}")"
    SHA="$(sha256sum "$EXPORT_BUNDLE" | awk '{print $1}')"
    echo "[Stage 3.4] Packed ${EXPORT_BUNDLE}: ${BUNDLE_MB} MB (sha256=${SHA})"
    if (( BUNDLE_BYTES > MAX_BUNDLE_MB * 1048576 )); then
        echo "ERROR: Export bundle (${BUNDLE_MB} MB) exceeds hard limit MAX_BUNDLE_MB=${MAX_BUNDLE_MB} MB!" >&2
        exit 1
    fi

    # Run strict automated export bundle verification gate BEFORE marking .done
    if [[ "$SKIP_BUNDLE_VERIFY" != "1" ]]; then
        echo "[Stage 3.4] Running verify_export_bundle.py pre-download gate..."
        python3 "${SCRIPT_DIR}/verify_export_bundle.py" "$EXPORT_BUNDLE"
    fi

    rm -rf "$STAGE_PKG"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$BUNDLE_DONE"
else
    echo "[Stage 3.4] Export bundle already packed and verified (${BUNDLE_DONE}): ${EXPORT_BUNDLE}"
fi
