#!/usr/bin/env bash
# Stage 1 (64-core / 256 GB Preemptible Instance):
# Publication-grade 54M AFDB50 build, strong scaling (t=1,4,8 on q100; t=16,32,64 on q1000),
# cold-vs-warm cache, C & K ablations, same-host Foldseek 54M baseline + Recall@K + E2E Stage-2.
# Every sub-step has an independent .done checkpoint for spot-instance resumability.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=lib_telemetry.sh
source "${SCRIPT_DIR}/lib_telemetry.sh"

DATA_DIR="${DATA_DIR:-/data}"
RAW_PREFIX="${RAW_PREFIX:-${DATA_DIR}/raw/afdb50/afdb50}"
IDX_DIR="${DATA_DIR}/index/afdb50"
RES_DIR="${DATA_DIR}/results"
LAT_DIR="${RES_DIR}/latency"
SYS_DIR="${RES_DIR}/sysinfo"
STATE_DIR="${DATA_DIR}/state"
LOG_DIR="${DATA_DIR}/logs"
FOLDSEEK_BIN="${FOLDSEEK_BIN:-${DATA_DIR}/tools/foldseek/bin/foldseek}"

MODEL_BENC="${MODEL_BENC:-${DATA_DIR}/models/bytefold_d512.benc}"
# Mandatory Anchor-CSLS default (must explicitly pass ANCHORS_CBIN=NONE to disable)
ANCHORS_CBIN="${ANCHORS_CBIN:-${DATA_DIR}/models/scope40_anc1024_4b.cbin}"

BUILD_THREADS="${BUILD_THREADS:-$(nproc)}"
MAX_THREADS="${MAX_THREADS:-$(nproc)}"
SCALING_SMALL_T="${SCALING_SMALL_T:-1 4 8}"
SCALING_LARGE_T="${SCALING_LARGE_T:-16 32 64}"
Q_LARGE="${Q_LARGE:-1000}"
Q_SMALL="${Q_SMALL:-100}"
TOPK="${TOPK:-500}"
CASCADE_C="${CASCADE_C:-40000}"
ABLATION_C_LIST="${ABLATION_C_LIST:-0 20000 40000 100000 500000}"
ABLATION_K_LIST="${ABLATION_K_LIST:-100 500 2000}"

mkdir -p "$IDX_DIR" "$RES_DIR" "$LAT_DIR" "$SYS_DIR" "$STATE_DIR" "$LOG_DIR"

TIME_BIN="/usr/bin/time"
[[ -x "$TIME_BIN" ]] || { echo "ERROR: /usr/bin/time not found." >&2; exit 1; }
[[ -f "$MODEL_BENC" ]] || { echo "ERROR: Missing frozen .benc model: MODEL_BENC=${MODEL_BENC}" >&2; exit 1; }
[[ -f "${RAW_PREFIX}.index" ]] || { echo "ERROR: Missing AFDB50 Foldseek DB: ${RAW_PREFIX}.index" >&2; exit 1; }

if [[ "$ANCHORS_CBIN" != "NONE" ]]; then
    if [[ ! -f "$ANCHORS_CBIN" ]]; then
        echo "ERROR: Missing required Anchor-CSLS file: ANCHORS_CBIN=${ANCHORS_CBIN}" >&2
        echo "       Copy scope40_anc1024_4b.cbin to ${DATA_DIR}/models/ or explicitly set ANCHORS_CBIN=NONE." >&2
        exit 1
    fi
fi

# ------------------------------------------------------------------
# Sub-step 1.0: Build optimized C99 binaries & collect cloud sysinfo + ISA audit
# ------------------------------------------------------------------
echo "[Stage 1] Building ByteFold C99 binaries..."
make -C "$REPO_DIR" all
ENC_BIN="${REPO_DIR}/bin/bytefold_encode_db"
SRC_BIN="${REPO_DIR}/bin/bytefold_cascade_search"

SYS_DONE="${STATE_DIR}/1_sysinfo.done"
if [[ ! -f "$SYS_DONE" ]]; then
    collect_sysinfo "$SYS_DIR" "$REPO_DIR" "$DATA_DIR" "$FOLDSEEK_BIN"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$SYS_DONE"
fi

# ------------------------------------------------------------------
# Sub-step 1.1: Build 54M index + db_stats_54m.json
# ------------------------------------------------------------------
CBIN_PATH="${IDX_DIR}/afdb50.cbin"
IDMAP_PATH="${IDX_DIR}/afdb50.idmap"
BUILD_DONE="${STATE_DIR}/1_build_54m.done"

if [[ ! -f "$BUILD_DONE" ]]; then
    echo "[Stage 1.1] Building 54M AFDB50 index -> ${CBIN_PATH} (threads=${BUILD_THREADS}, anchors=${ANCHORS_CBIN})..."
    ENC_ARGS=("$MODEL_BENC" --foldseek-db "$RAW_PREFIX" "$CBIN_PATH" 2)
    if [[ "$ANCHORS_CBIN" != "NONE" ]]; then
        ENC_ARGS+=("$ANCHORS_CBIN")
    fi
    ENC_ARGS+=(-t "$BUILD_THREADS" --idmap "$IDMAP_PATH")

    "$TIME_BIN" -v -o "${LOG_DIR}/1_build_54m.time" \
        "$ENC_BIN" "${ENC_ARGS[@]}" 2>&1 | tee "${LOG_DIR}/1_build_54m.log"

    read -r B_WALL B_RSS _ _ < <(parse_time_v_fields "${LOG_DIR}/1_build_54m.time")
    python3 - "${RAW_PREFIX}.index" "$CBIN_PATH" "$IDMAP_PATH" "${LOG_DIR}/1_build_54m.log" \
              "${RES_DIR}/db_stats_54m.json" "$B_WALL" "$B_RSS" <<'PYEOF'
import json, math, os, re, struct, sys

idx_path, cbin_path, idmap_path, log_path, out_json = sys.argv[1:6]
b_wall, b_rss = float(sys.argv[6]), float(sys.argv[7])

with open(cbin_path, "rb") as f:
    hdr = f.read(128)
magic, ver, dim, n_bits, has_bias, id_len = struct.unpack_from("<6I", hdr, 0)
n_items, cap_items, total_b, ids_off, bias_off, planes_off, stride_b = struct.unpack_from("<7Q", hdr, 24)

log_txt = open(log_path, "r", encoding="utf-8", errors="ignore").read()
m_done = re.search(r"encoded=(\d+)\s*\(capacity=(\d+),\s*skipped_missing=(\d+),\s*skipped_mismatch=(\d+)\)", log_txt)
skip_miss = int(m_done.group(3)) if m_done else 0
skip_mis  = int(m_done.group(4)) if m_done else 0

# Stream AA .index to count total entries and sample up to 100,000 sequence lengths for quantiles
total_idx = 0
lens = []
stride = 1
with open(idx_path, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            total_idx += 1
stride = max(1, total_idx // 100000)
with open(idx_path, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i % stride != 0:
            continue
        parts = line.split()
        if len(parts) >= 3:
            # Subtract trailing \n\0 (2 bytes)
            l = max(0, int(parts[2]) - 2)
            lens.append(l)

lens.sort()
def qtl(arr, p):
    if not arr: return 0
    pos = (p / 100.0) * (len(arr) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return round(arr[lo] * (1.0 - (pos - lo)) + arr[hi] * (pos - lo), 2)

cbin_sz = os.path.getsize(cbin_path)
idmap_sz = os.path.getsize(idmap_path) if os.path.exists(idmap_path) else 0
skip_rate = (skip_miss + skip_mis) / max(1, total_idx)

stats = {
    "dataset": "afdb50_54m",
    "total_index_entries": total_idx,
    "valid_items": int(n_items),
    "capacity_items": int(cap_items),
    "skipped_missing": skip_miss,
    "skipped_mismatch": skip_mis,
    "skip_rate": round(skip_rate, 8),
    "cbin_version": int(ver),
    "dim": int(dim),
    "n_bits": int(n_bits),
    "has_anchor_csls": bool(has_bias),
    "cbin_bytes": cbin_sz,
    "idmap_bytes": idmap_sz,
    "bytes_per_item_cbin": round(cbin_sz / max(1, n_items), 3),
    "build_wall_s": round(b_wall, 3),
    "build_peak_rss_mb": round(b_rss, 2),
    "seq_len_quantiles": {
        "count_sampled": len(lens),
        "min": lens[0] if lens else 0,
        "p10": qtl(lens, 10),
        "p25": qtl(lens, 25),
        "p50": qtl(lens, 50),
        "p75": qtl(lens, 75),
        "p90": qtl(lens, 90),
        "p99": qtl(lens, 99),
        "max": lens[-1] if lens else 0,
        "mean": round(sum(lens) / max(1, len(lens)), 2),
    },
}
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2)
print(f"[Stage 1.1] Wrote {out_json}: valid={n_items:,}, skip_rate={skip_rate:.6%}, B/item={stats['bytes_per_item_cbin']}")
PYEOF
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$BUILD_DONE"
else
    echo "[Stage 1.1] 54M index already built (${BUILD_DONE}), skipping."
fi

# ------------------------------------------------------------------
# Sub-step 1.2: Extract 1,000 + 100 deterministic queries (FASTA + Foldseek ID list)
# ------------------------------------------------------------------
Q1000_AA="${IDX_DIR}/q${Q_LARGE}_aa.fa"
Q1000_DI="${IDX_DIR}/q${Q_LARGE}_3di.fa"
Q1000_CBIN="${IDX_DIR}/q${Q_LARGE}_4b.cbin"
Q100_AA="${IDX_DIR}/q${Q_SMALL}_aa.fa"
Q100_DI="${IDX_DIR}/q${Q_SMALL}_3di.fa"
Q100_CBIN="${IDX_DIR}/q${Q_SMALL}_4b.cbin"
Q100_IDS="${IDX_DIR}/q${Q_SMALL}_fs_ids.txt"
Q_DONE="${STATE_DIR}/1_queries_54m.done"

if [[ ! -f "$Q_DONE" ]]; then
    echo "[Stage 1.2] Sampling ${Q_LARGE} uniform benchmark queries from ${RAW_PREFIX}..."
    python3 - "$RAW_PREFIX" "$Q_LARGE" "$Q_SMALL" "$Q1000_AA" "$Q1000_DI" "$Q100_AA" "$Q100_DI" "$Q100_IDS" <<'PYEOF'
import os, sys

prefix = sys.argv[1]
q_large, q_small = int(sys.argv[2]), int(sys.argv[3])
out_aa_l, out_di_l, out_aa_s, out_di_s, out_ids_s = sys.argv[4:9]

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

with open(prefix + ".index") as f:
    total = sum(1 for _ in f)
stride = max(1, total // (q_large * 2))
aa_sh, ss_sh, h_sh = open_shards(prefix), open_shards(prefix + "_ss"), open_shards(prefix + "_h")

written = 0
with open(prefix + ".index") as fa, open(prefix + "_ss.index") as fs, open(prefix + "_h.index") as fh, \
     open(out_aa_l, "w") as oal, open(out_di_l, "w") as odl, \
     open(out_aa_s, "w") as oas, open(out_di_s, "w") as ods, open(out_ids_s, "w") as oids:
    for row_i, (la, ls, lh) in enumerate(zip(fa, fs, fh)):
        if row_i % stride != 0:
            continue
        ia, oa_off, oa_len = map(int, la.split()[:3])
        is_, os_off, os_len = map(int, ls.split()[:3])
        ih, oh_off, oh_len = map(int, lh.split()[:3])
        if not (ia == is_ == ih):
            continue
        aa = read_at(aa_sh, oa_off, oa_len).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore")
        di = read_at(ss_sh, os_off, os_len).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore")
        hd = read_at(h_sh,  oh_off, oh_len).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore").lstrip(">")
        if len(aa) < 40 or len(aa) != len(di):
            continue
        acc = hd.split()[0] if hd.split() else str(ia)
        oal.write(f">{acc}\n{aa}\n")
        odl.write(f">{acc}\n{di}\n")
        if written < q_small:
            oas.write(f">{acc}\n{aa}\n")
            ods.write(f">{acc}\n{di}\n")
            oids.write(f"{ia}\n")
        written += 1
        if written >= q_large:
            break

for grp in (aa_sh, ss_sh, h_sh):
    for _, _, fp in grp:
        fp.close()
assert written == q_large, f"Only sampled {written}/{q_large} queries"
print(f"[Stage 1.2] Sampled {written} queries ({q_small} subset for small-t/ablation/Foldseek).")
PYEOF

    "$TIME_BIN" -v -o "${LOG_DIR}/1_enc_q1000_54m.time" \
        "$ENC_BIN" "$MODEL_BENC" "$Q1000_AA" "$Q1000_DI" "$Q1000_CBIN" 4 -t "$BUILD_THREADS"
    "$ENC_BIN" "$MODEL_BENC" "$Q100_AA" "$Q100_DI" "$Q100_CBIN" 4 -t "$BUILD_THREADS"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$Q_DONE"
fi

# ------------------------------------------------------------------
# Sub-step 1.3: Strong Scaling (t=1,4,8 on q100; t=16,32,64 on q1000) with --latency-log
# ------------------------------------------------------------------
HOST_CPUS="$(nproc)"
RUN_SPECS=()
for nt in $SCALING_SMALL_T; do
    (( nt <= HOST_CPUS )) && RUN_SPECS+=("${nt}:${Q_SMALL}:${Q100_CBIN}")
done
for nt in $SCALING_LARGE_T; do
    (( nt <= HOST_CPUS )) && RUN_SPECS+=("${nt}:${Q_LARGE}:${Q1000_CBIN}")
done

for spec in "${RUN_SPECS[@]}"; do
    IFS=: read -r nt nq qcbin <<< "$spec"
    S_DONE="${STATE_DIR}/1_scale_54m_t${nt}.done"
    if [[ ! -f "$S_DONE" ]]; then
        echo "[Stage 1.3] 54M scaling: t=${nt}, n_queries=${nq}, C=${CASCADE_C}, K=${TOPK}..."
        OUT_TSV="${IDX_DIR}/afdb50_scale_t${nt}.tsv"
        LAT_TSV="${LAT_DIR}/lat_54m_t${nt}.tsv"
        "$TIME_BIN" -v -o "${LOG_DIR}/1_scale_54m_t${nt}.time" \
            "$SRC_BIN" "$qcbin" "$CBIN_PATH" "$OUT_TSV" "$TOPK" "$CASCADE_C" \
            -t "$nt" --idmap "$IDMAP_PATH" --latency-log "$LAT_TSV"
        summarize_latency_csv "$LAT_TSV" "${LAT_DIR}/lat_54m_t${nt}.summary.json"
        # Save compact 100-query Top-K probe from highest thread count (or t=1) for Rank-1 self-hit gate
        if [[ "$nq" == "$Q_SMALL" && ! -f "${RES_DIR}/probe_54m_top100.tsv.gz" ]]; then
            gzip -c -6 "$OUT_TSV" > "${RES_DIR}/probe_54m_top100.tsv.gz"
        fi
        # Clean bulky 1000x500 raw TSV after probe saved
        rm -f "$OUT_TSV"
        date -u +"%Y-%m-%dT%H:%M:%SZ" > "$S_DONE"
    fi
done

# Aggregate bench_54m.{csv,json}
python3 - "$LOG_DIR" "$LAT_DIR" "$RES_DIR" "$CBIN_PATH" "$TOPK" "$CASCADE_C" "${RUN_SPECS[*]}" <<'PYEOF'
import csv, json, os, re, struct, sys

log_dir, lat_dir, res_dir, cbin_path = sys.argv[1:5]
topk, cascade_c = int(sys.argv[5]), int(sys.argv[6])
specs = sys.argv[7].split()

def parse_tv(path):
    wall_s, rss_kb, maj_f = 0.0, 0, 0
    with open(path) as f:
        for line in f:
            if "Elapsed (wall clock) time" in line:
                tok = line.strip().split()[-1]
                p = [float(x) for x in tok.split(":")]
                wall_s = (p[0]*3600+p[1]*60+p[2]) if len(p)==3 else (p[0]*60+p[1]) if len(p)==2 else p[0]
            elif "Maximum resident set size" in line:
                m = re.search(r"(\d+)\s*$", line)
                if m: rss_kb = int(m.group(1))
            elif "Major (requiring I/O) page faults" in line:
                m = re.search(r"(\d+)\s*$", line)
                if m: maj_f = int(m.group(1))
    return wall_s, rss_kb / 1024.0, maj_f

with open(cbin_path, "rb") as f:
    n_db = struct.unpack_from("<Q", f.read(128), 24)[0]

rows = []
for sp in specs:
    nt_s, nq_s, _ = sp.split(":")
    nt, nq = int(nt_s), int(nq_s)
    wall_s, rss_mb, maj_f = parse_tv(os.path.join(log_dir, f"1_scale_54m_t{nt}.time"))
    lat = json.load(open(os.path.join(lat_dir, f"lat_54m_t{nt}.summary.json")))
    rows.append({
        "dataset": "afdb50_54m",
        "n_db": int(n_db),
        "n_queries": nq,
        "topk": topk,
        "cascade_C": cascade_c,
        "search_threads": nt,
        "low_mem": 0,
        "search_wall_s": round(wall_s, 4),
        "wall_ms_per_query": round(1000.0 * wall_s / max(1, nq), 4),
        "queries_per_sec": round(nq / max(1e-9, wall_s), 3),
        "search_peak_rss_mb": round(rss_mb, 2),
        "major_page_faults": maj_f,
        "lat_count": lat["count"],
        "lat_mean_ms": lat["mean_ms"],
        "lat_std_ms": lat["std_ms"],
        "lat_min_ms": lat["min_ms"],
        "lat_p50_ms": lat["p50_ms"],
        "lat_p90_ms": lat["p90_ms"],
        "lat_p95_ms": lat["p95_ms"],
        "lat_p99_ms": lat["p99_ms"],
        "lat_max_ms": lat["max_ms"],
        "latency_log_file": f"latency/lat_54m_t{nt}.tsv.gz",
    })

csv_out = os.path.join(res_dir, "bench_54m.csv")
with open(csv_out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
with open(os.path.join(res_dir, "bench_54m.json"), "w") as f:
    json.dump({"benchmarks": rows}, f, indent=2)
print(f"[Stage 1.3] Wrote {csv_out} ({len(rows)} scaling points).")
PYEOF

# ------------------------------------------------------------------
# Sub-step 1.4: Cold-start vs Warm-cache (t=MAX_THREADS, 100 queries)
# ------------------------------------------------------------------
CW_DONE="${STATE_DIR}/1_cold_warm_54m.done"
if [[ ! -f "$CW_DONE" ]]; then
    CW_T="$MAX_THREADS"
    echo "[Stage 1.4] 54M Cold-start vs Warm-cache benchmark (t=${CW_T}, q=${Q_SMALL})..."
    drop_page_cache "${LOG_DIR}/1_drop_cache_54m.log"
    "$TIME_BIN" -v -o "${LOG_DIR}/1_cold_54m.time" \
        "$SRC_BIN" "$Q100_CBIN" "$CBIN_PATH" "${IDX_DIR}/cw_cold.tsv" "$TOPK" "$CASCADE_C" \
        -t "$CW_T" --idmap "$IDMAP_PATH" --latency-log "${LAT_DIR}/lat_54m_cold_t${CW_T}.tsv"
    summarize_latency_csv "${LAT_DIR}/lat_54m_cold_t${CW_T}.tsv" "${LAT_DIR}/lat_54m_cold_t${CW_T}.summary.json"

    "$TIME_BIN" -v -o "${LOG_DIR}/1_warm_54m.time" \
        "$SRC_BIN" "$Q100_CBIN" "$CBIN_PATH" "${IDX_DIR}/cw_warm.tsv" "$TOPK" "$CASCADE_C" \
        -t "$CW_T" --idmap "$IDMAP_PATH" --latency-log "${LAT_DIR}/lat_54m_warm_t${CW_T}.tsv"
    summarize_latency_csv "${LAT_DIR}/lat_54m_warm_t${CW_T}.tsv" "${LAT_DIR}/lat_54m_warm_t${CW_T}.summary.json"
    rm -f "${IDX_DIR}/cw_cold.tsv" "${IDX_DIR}/cw_warm.tsv"

    read -r C_WALL C_RSS C_MAJ _ < <(parse_time_v_fields "${LOG_DIR}/1_cold_54m.time")
    read -r W_WALL W_RSS W_MAJ _ < <(parse_time_v_fields "${LOG_DIR}/1_warm_54m.time")
    python3 - "${LOG_DIR}/1_drop_cache_54m.log" \
              "${LAT_DIR}/lat_54m_cold_t${CW_T}.summary.json" "${LAT_DIR}/lat_54m_warm_t${CW_T}.summary.json" \
              "${RES_DIR}/cold_vs_warm_54m.json" "$CW_T" "$Q_SMALL" \
              "$C_WALL" "$C_RSS" "$C_MAJ" "$W_WALL" "$W_RSS" "$W_MAJ" <<'PYEOF'
import json, sys
dlog, csum_p, wsum_p, out_p = sys.argv[1:5]
nt, nq = int(sys.argv[5]), int(sys.argv[6])
cw, cr, cmaj = float(sys.argv[7]), float(sys.argv[8]), int(sys.argv[9])
ww, wr, wmaj = float(sys.argv[10]), float(sys.argv[11]), int(sys.argv[12])
cs, ws = json.load(open(csum_p)), json.load(open(wsum_p))
dropped = "dropped=true" in open(dlog).read()
doc = {
    "dataset": "afdb50_54m",
    "threads": nt,
    "n_queries": nq,
    "cache_dropped": dropped,
    "cold_wall_s": round(cw, 4),
    "warm_wall_s": round(ww, 4),
    "cold_mean_ms": cs["mean_ms"],
    "warm_mean_ms": ws["mean_ms"],
    "cold_p50_ms": cs["p50_ms"],
    "warm_p50_ms": ws["p50_ms"],
    "cold_p99_ms": cs["p99_ms"],
    "warm_p99_ms": ws["p99_ms"],
    "cold_major_faults": cmaj,
    "warm_major_faults": wmaj,
    "cold_peak_rss_mb": round(cr, 2),
    "warm_peak_rss_mb": round(wr, 2),
    "cold_latency_log": f"latency/lat_54m_cold_t{nt}.tsv.gz",
    "warm_latency_log": f"latency/lat_54m_warm_t{nt}.tsv.gz",
}
with open(out_p, "w") as f:
    json.dump(doc, f, indent=2)
print(f"[Stage 1.4] Wrote {out_p}: cold_mean={cs['mean_ms']:.2f}ms (maj_flt={cmaj}) vs warm_mean={ws['mean_ms']:.2f}ms (maj_flt={wmaj})")
PYEOF
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$CW_DONE"
fi

# ------------------------------------------------------------------
# Sub-step 1.5: C & K Ablations on first 100 queries -> ablation_54m.csv
# ------------------------------------------------------------------
ABL_DONE="${STATE_DIR}/1_ablation_54m.done"
if [[ ! -f "$ABL_DONE" ]]; then
    echo "[Stage 1.5] 54M Ablations (C in {${ABLATION_C_LIST}}, K in {${ABLATION_K_LIST}})..."
    ABL_DIR="${IDX_DIR}/ablation"
    mkdir -p "$ABL_DIR"
    for cval in $ABLATION_C_LIST; do
        "$TIME_BIN" -v -o "${ABL_DIR}/c${cval}.time" \
            "$SRC_BIN" "$Q100_CBIN" "$CBIN_PATH" "${ABL_DIR}/c${cval}.tsv" "$TOPK" "$cval" \
            -t "$MAX_THREADS" --idmap "$IDMAP_PATH" --latency-log "${ABL_DIR}/c${cval}.lat.tsv"
        summarize_latency_csv "${ABL_DIR}/c${cval}.lat.tsv" "${ABL_DIR}/c${cval}.lat.json"
    done
    for kval in $ABLATION_K_LIST; do
        "$TIME_BIN" -v -o "${ABL_DIR}/k${kval}.time" \
            "$SRC_BIN" "$Q100_CBIN" "$CBIN_PATH" "${ABL_DIR}/k${kval}.tsv" "$kval" "$CASCADE_C" \
            -t "$MAX_THREADS" --idmap "$IDMAP_PATH" --latency-log "${ABL_DIR}/k${kval}.lat.tsv"
        summarize_latency_csv "${ABL_DIR}/k${kval}.lat.tsv" "${ABL_DIR}/k${kval}.lat.json"
    done

    python3 - "$ABL_DIR" "${RES_DIR}/ablation_54m.csv" "$Q_SMALL" "$MAX_THREADS" "$TOPK" "$CASCADE_C" \
              "$ABLATION_C_LIST" "$ABLATION_K_LIST" <<'PYEOF'
import csv, json, os, sys
from collections import defaultdict

abl_dir, out_csv = sys.argv[1], sys.argv[2]
nq, nt, base_k, base_c = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
c_list = [int(x) for x in sys.argv[7].split()]
k_list = [int(x) for x in sys.argv[8].split()]

def load_hits(path, limit_k=None):
    d = defaultdict(list)
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2:
                if limit_k is None or len(d[p[0]]) < limit_k:
                    d[p[0]].append(p[1])
    return {q: set(v) for q, v in d.items()}

def parse_wall(path):
    with open(path) as f:
        for line in f:
            if "Elapsed (wall clock) time" in line:
                tok = line.strip().split()[-1]
                p = [float(x) for x in tok.split(":")]
                return (p[0]*3600+p[1]*60+p[2]) if len(p)==3 else (p[0]*60+p[1]) if len(p)==2 else p[0]
    return 0.0

ref_c0 = load_hits(os.path.join(abl_dir, "c0.tsv"), base_k)
def mean_overlap(cand, ref):
    vals = []
    for q, rset in ref.items():
        if not rset: continue
        vals.append(len(cand.get(q, set()) & rset) / len(rset))
    return round(sum(vals) / max(1, len(vals)), 6)

rows = []
for cv in c_list:
    wall = parse_wall(os.path.join(abl_dir, f"c{cv}.time"))
    lat = json.load(open(os.path.join(abl_dir, f"c{cv}.lat.json")))
    cand = load_hits(os.path.join(abl_dir, f"c{cv}.tsv"), base_k)
    ov = 1.0 if cv == 0 else mean_overlap(cand, ref_c0)
    rows.append({
        "dataset": "afdb50_54m", "ablation_type": "cascade_C", "n_queries": nq, "threads": nt,
        "topk": base_k, "cascade_C": cv, "search_wall_s": round(wall, 4),
        "wall_ms_per_query": round(1000.0 * wall / max(1, nq), 4),
        "lat_mean_ms": lat["mean_ms"], "lat_p50_ms": lat["p50_ms"], "lat_p99_ms": lat["p99_ms"],
        "overlap_vs_c0": ov,
    })

for kv in k_list:
    wall = parse_wall(os.path.join(abl_dir, f"k{kv}.time"))
    lat = json.load(open(os.path.join(abl_dir, f"k{kv}.lat.json")))
    cand = load_hits(os.path.join(abl_dir, f"k{kv}.tsv"), min(kv, base_k))
    ref_k = load_hits(os.path.join(abl_dir, "c0.tsv"), min(kv, base_k))
    rows.append({
        "dataset": "afdb50_54m", "ablation_type": "topk_K", "n_queries": nq, "threads": nt,
        "topk": kv, "cascade_C": base_c, "search_wall_s": round(wall, 4),
        "wall_ms_per_query": round(1000.0 * wall / max(1, nq), 4),
        "lat_mean_ms": lat["mean_ms"], "lat_p50_ms": lat["p50_ms"], "lat_p99_ms": lat["p99_ms"],
        "overlap_vs_c0": mean_overlap(cand, ref_k),
    })

with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"[Stage 1.5] Wrote {out_csv} ({len(rows)} rows).")
PYEOF
    rm -rf "$ABL_DIR"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$ABL_DONE"
fi

# ------------------------------------------------------------------
# Sub-step 1.6: Same-host 64-core Foldseek 54M Baseline + Recall@K + E2E Stage-2
# ------------------------------------------------------------------
FS_DONE="${STATE_DIR}/1_foldseek_baseline_54m.done"
if [[ ! -f "$FS_DONE" ]]; then
    echo "[Stage 1.6] Running same-host Foldseek 54M baseline & ByteFold Recall@K / E2E (q=${Q_SMALL}, t=${MAX_THREADS})..."
    [[ -x "$FOLDSEEK_BIN" ]] || { echo "ERROR: Foldseek binary missing at ${FOLDSEEK_BIN}" >&2; exit 1; }
    FS_WORK="${IDX_DIR}/fs_baseline_54m"
    rm -rf "$FS_WORK"
    mkdir -p "$FS_WORK/tmp_fs" "$FS_WORK/tmp_bf"

    # Build query subdb directly from AFDB50 (preserves AA, _ss, _h, _ca!)
    Q_FSDB="${FS_WORK}/q100_db"
    "$FOLDSEEK_BIN" createsubdb "$Q100_IDS" "$RAW_PREFIX" "$Q_FSDB"
    "$FOLDSEEK_BIN" createsubdb "$Q100_IDS" "${RAW_PREFIX}_ss" "${Q_FSDB}_ss"
    "$FOLDSEEK_BIN" createsubdb "$Q100_IDS" "${RAW_PREFIX}_h" "${Q_FSDB}_h"
    if [[ -f "${RAW_PREFIX}_ca.index" ]]; then
        "$FOLDSEEK_BIN" createsubdb "$Q100_IDS" "${RAW_PREFIX}_ca" "${Q_FSDB}_ca"
    fi

    # 1. Native Foldseek search + convertalis
    FS_ALN="${FS_WORK}/fs_aln"
    FS_TSV="${FS_WORK}/foldseek_baseline_54m.tsv"
    "$TIME_BIN" -v -o "${LOG_DIR}/1_fs_search_54m.time" \
        "$FOLDSEEK_BIN" search "$Q_FSDB" "$RAW_PREFIX" "$FS_ALN" "${FS_WORK}/tmp_fs" \
        --threads "$MAX_THREADS" -a 1 --max-seqs 1000
    "$TIME_BIN" -v -o "${LOG_DIR}/1_fs_conv_54m.time" \
        "$FOLDSEEK_BIN" convertalis "$Q_FSDB" "$RAW_PREFIX" "$FS_ALN" "$FS_TSV" \
        --threads "$MAX_THREADS" \
        --format-output "query,target,fident,alnlen,evalue,bits,alntmscore,qtmscore,ttmscore"
    gzip -c -6 "$FS_TSV" > "${RES_DIR}/foldseek_baseline_54m.tsv.gz"

    # 2. ByteFold Top-5000 for Recall@K (K in {100, 500, 1000, 2000, 5000})
    BF_5000="${FS_WORK}/bf_top5000.tsv"
    "$SRC_BIN" "$Q100_CBIN" "$CBIN_PATH" "$BF_5000" 5000 "$CASCADE_C" -t "$MAX_THREADS" --idmap "$IDMAP_PATH"

    # 3. ByteFold Stage-1 Top-500 -> Foldseek Stage-2 align + convertalis E2E timing
    BF_500="${FS_WORK}/bf_top500.tsv"
    "$TIME_BIN" -v -o "${LOG_DIR}/1_bf_s1_500.time" \
        "$SRC_BIN" "$Q100_CBIN" "$CBIN_PATH" "$BF_500" 500 "$CASCADE_C" -t "$MAX_THREADS" --idmap "$IDMAP_PATH"

    # Convert ByteFold Top-500 TSV to native Foldseek prefDB (dbtype=7) using streaming target header scan
    BF_PREF="${FS_WORK}/bf_pref"
    python3 - "$BF_500" "$Q_FSDB" "$RAW_PREFIX" "$BF_PREF" <<'PYEOF'
import os, struct, sys
from collections import defaultdict

bf_tsv, q_db, raw_db, pref_out = sys.argv[1:5]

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

# Map query accession -> Foldseek numeric key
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

# Collect needed target accessions (<= 50,000 strings)
needed_targets = set()
raw_hits = defaultdict(list)
with open(bf_tsv) as f:
    for line in f:
        q, t, sc = line.rstrip("\n").split("\t")[:3]
        needed_targets.add(t)
        raw_hits[q].append((t, int(sc)))

# Stream target lookup/header once to resolve ONLY needed target accessions -> numeric IDs
t_acc_to_id = {}
lookup_p = raw_db + ".lookup"
if os.path.exists(lookup_p):
    with open(lookup_p, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.split()
            if len(p) >= 2 and p[1] in needed_targets:
                t_acc_to_id[p[1]] = int(p[0])
                if len(t_acc_to_id) == len(needed_targets):
                    break
else:
    h_sh = open_shards(raw_db + "_h")
    with open(raw_db + "_h.index") as f:
        for line in f:
            rid, off, ln = map(int, line.split()[:3])
            hd = read_at(h_sh, off, ln).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore").lstrip(">")
            acc = hd.split()[0]
            if acc in needed_targets:
                t_acc_to_id[acc] = rid
                if len(t_acc_to_id) == len(needed_targets):
                    break
    for _, _, fp in h_sh: fp.close()

by_q = defaultdict(list)
for q, lst in raw_hits.items():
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
print(f"[Stage 1.6] Built native prefDB: {len(by_q)} queries, {len(t_acc_to_id)}/{len(needed_targets)} targets mapped.")
PYEOF

    BF_ALN="${FS_WORK}/bf_s2_aln"
    BF_S2_TSV="${FS_WORK}/bf_s2_aln.tsv"
    "$TIME_BIN" -v -o "${LOG_DIR}/1_bf_s2_align.time" \
        "$FOLDSEEK_BIN" structurealign "$Q_FSDB" "$RAW_PREFIX" "$BF_PREF" "$BF_ALN" \
        --alignment-type 2 -a 1 --threads "$MAX_THREADS"
    "$FOLDSEEK_BIN" convertalis "$Q_FSDB" "$RAW_PREFIX" "$BF_ALN" "$BF_S2_TSV" \
        --threads "$MAX_THREADS" \
        --format-output "query,target,fident,alnlen,evalue,bits,alntmscore,qtmscore,ttmscore"

    # Compute Recall@K (K in {100, 500, 1000, 2000, 5000}) and write foldseek_baseline_54m.json + recall_54m.csv
    read -r FS_W1 FS_R1 _ _ < <(parse_time_v_fields "${LOG_DIR}/1_fs_search_54m.time")
    read -r FS_W2 FS_R2 _ _ < <(parse_time_v_fields "${LOG_DIR}/1_fs_conv_54m.time")
    read -r BF_W1 BF_R1 _ _ < <(parse_time_v_fields "${LOG_DIR}/1_bf_s1_500.time")
    read -r BF_W2 BF_R2 _ _ < <(parse_time_v_fields "${LOG_DIR}/1_bf_s2_align.time")

    python3 - "$FS_TSV" "$BF_5000" "${RES_DIR}/recall_54m.csv" "${RES_DIR}/foldseek_baseline_54m.json" \
              "$Q_SMALL" "$MAX_THREADS" "$FS_W1" "$FS_W2" "$FS_R1" "$BF_W1" "$BF_W2" "$BF_R1" "$BF_R2" <<'PYEOF'
import csv, json, sys
from collections import defaultdict

fs_tsv, bf_tsv, out_rec, out_json = sys.argv[1:5]
nq, nt = int(sys.argv[5]), int(sys.argv[6])
fs_w1, fs_w2, fs_r1 = float(sys.argv[7]), float(sys.argv[8]), float(sys.argv[9])
bf_w1, bf_w2, bf_r1, bf_r2 = float(sys.argv[10]), float(sys.argv[11]), float(sys.argv[12]), float(sys.argv[13])

gt_e3 = defaultdict(set)
gt_tm = defaultdict(set)
with open(fs_tsv) as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) < 9: continue
        q, t = p[0], p[1]
        if q == t: continue
        ev = float(p[4])
        tm = float(p[6])
        if ev <= 1e-3:
            gt_e3[q[:31]].add(t)
        if tm >= 0.5:
            gt_tm[q[:31]].add(t)

bf_hits = defaultdict(list)
with open(bf_tsv) as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) >= 2:
            q, t = p[0], p[1]
            if q != t and q != t[:31]:
                bf_hits[q].append(t)

rows = []
for K in (100, 500, 1000, 2000, 5000):
    rec_e, rec_t = [], []
    for q, gset in gt_e3.items():
        if gset:
            cset = set(bf_hits.get(q, [])[:K])
            rec_e.append(len(cset & gset) / len(gset))
    for q, gset in gt_tm.items():
        if gset:
            cset = set(bf_hits.get(q, [])[:K])
            rec_t.append(len(cset & gset) / len(gset))
    rows.append({
        "K": K,
        "n_queries_evalue": len(rec_e),
        "recall_evalue_1e3": round(sum(rec_e) / max(1, len(rec_e)), 6),
        "n_queries_tm05": len(rec_t),
        "recall_alntm_05": round(sum(rec_t) / max(1, len(rec_t)), 6),
    })

with open(out_rec, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

fs_tot = fs_w1 + fs_w2
bf_tot = bf_w1 + bf_w2
summary = {
    "dataset": "afdb50_54m",
    "n_queries": nq,
    "threads": nt,
    "foldseek_search_wall_s": round(fs_w1, 4),
    "foldseek_convertalis_wall_s": round(fs_w2, 4),
    "foldseek_total_wall_s": round(fs_tot, 4),
    "foldseek_peak_rss_mb": round(fs_r1, 2),
    "bytefold_stage1_top500_wall_s": round(bf_w1, 4),
    "bytefold_stage1_peak_rss_mb": round(bf_r1, 2),
    "bytefold_stage2_align_wall_s": round(bf_w2, 4),
    "bytefold_e2e_wall_s": round(bf_tot, 4),
    "bytefold_e2e_peak_rss_mb": round(max(bf_r1, bf_r2), 2),
    "speedup_stage1_vs_foldseek": round(fs_tot / max(1e-6, bf_w1), 2),
    "speedup_e2e_vs_foldseek": round(fs_tot / max(1e-6, bf_tot), 2),
}
with open(out_json, "w") as f:
    json.dump(summary, f, indent=2)
print(f"[Stage 1.6] Wrote {out_rec} & {out_json}: FS={fs_tot:.2f}s vs BF_E2E={bf_tot:.2f}s ({summary['speedup_e2e_vs_foldseek']}x)")
PYEOF
    rm -rf "$FS_WORK"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$FS_DONE"
fi

echo "[Stage 1] 54M AFDB50 full publication benchmark suite complete."
