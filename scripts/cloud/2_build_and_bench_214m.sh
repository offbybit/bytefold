#!/usr/bin/env bash
# Stage 2 (64-core / 256 GB Preemptible Instance):
# Publication-grade 214M full AFDB build (Anchor-CSLS mandatory by default),
# strong scaling (t=1,4,8 on q50; t=16,32,64 on q1000) with --latency-log,
# --low-mem vs default exact SHA-256 & RSS audit, Cold-vs-Warm + perf stat,
# C ablation (q50), and fault-tolerant 10-query Foldseek 214M memory-wall probe.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=lib_telemetry.sh
source "${SCRIPT_DIR}/lib_telemetry.sh"

DATA_DIR="${DATA_DIR:-/data}"
RAW_PREFIX="${RAW_PREFIX:-${DATA_DIR}/raw/afdb214m/afdb214m}"
IDX_DIR="${DATA_DIR}/index/afdb214m"
RES_DIR="${DATA_DIR}/results"
LAT_DIR="${RES_DIR}/latency"
SYS_DIR="${RES_DIR}/sysinfo"
STATE_DIR="${DATA_DIR}/state"
LOG_DIR="${DATA_DIR}/logs"
FOLDSEEK_BIN="${FOLDSEEK_BIN:-${DATA_DIR}/tools/foldseek/bin/foldseek}"

MODEL_BENC="${MODEL_BENC:-${DATA_DIR}/models/bytefold_d512.benc}"
ANCHORS_CBIN="${ANCHORS_CBIN:-${DATA_DIR}/models/scope40_anc1024_4b.cbin}"

BUILD_THREADS="${BUILD_THREADS:-$(nproc)}"
MAX_THREADS="${MAX_THREADS:-$(nproc)}"
SCALING_SMALL_T="${SCALING_SMALL_T:-1 4 8}"
SCALING_LARGE_T="${SCALING_LARGE_T:-16 32 64}"
Q_LARGE="${Q_LARGE:-1000}"
Q_CW="${Q_CW:-100}"
Q_SMALL="${Q_SMALL:-50}"
Q_WALL="${Q_WALL:-10}"
TOPK="${TOPK:-500}"
CASCADE_C="${CASCADE_C:-40000}"
ABLATION_C_LIST="${ABLATION_C_LIST:-0 20000 40000 100000 500000}"
WALL_TIMEOUT_S="${WALL_TIMEOUT_S:-1800}"

mkdir -p "$IDX_DIR" "$RES_DIR" "$LAT_DIR" "$SYS_DIR" "$STATE_DIR" "$LOG_DIR"

TIME_BIN="/usr/bin/time"
[[ -x "$TIME_BIN" ]] || { echo "ERROR: /usr/bin/time not found." >&2; exit 1; }
[[ -f "$MODEL_BENC" ]] || { echo "ERROR: Missing frozen .benc model: MODEL_BENC=${MODEL_BENC}" >&2; exit 1; }
[[ -f "${RAW_PREFIX}.index" ]] || { echo "ERROR: Missing 214M AFDB Foldseek DB: ${RAW_PREFIX}.index" >&2; exit 1; }

if [[ "$ANCHORS_CBIN" != "NONE" ]]; then
    if [[ ! -f "$ANCHORS_CBIN" ]]; then
        echo "ERROR: Missing required Anchor-CSLS file: ANCHORS_CBIN=${ANCHORS_CBIN}" >&2
        echo "       Copy scope40_anc1024_4b.cbin to ${DATA_DIR}/models/ or explicitly set ANCHORS_CBIN=NONE." >&2
        exit 1
    fi
fi

echo "[Stage 2] Building ByteFold C99 binaries..."
make -C "$REPO_DIR" all
ENC_BIN="${REPO_DIR}/bin/bytefold_encode_db"
SRC_BIN="${REPO_DIR}/bin/bytefold_cascade_search"

if [[ ! -f "${SYS_DIR}/sysinfo.json" ]]; then
    collect_sysinfo "$SYS_DIR" "$REPO_DIR" "$DATA_DIR" "$FOLDSEEK_BIN"
fi

# ------------------------------------------------------------------
# Sub-step 2.1: Build 214M full index + db_stats_214m.json
# ------------------------------------------------------------------
CBIN_PATH="${IDX_DIR}/afdb214m.cbin"
IDMAP_PATH="${IDX_DIR}/afdb214m.idmap"
BUILD_DONE="${STATE_DIR}/2_build_214m.done"

if [[ ! -f "$BUILD_DONE" ]]; then
    echo "[Stage 2.1] Building 214M AFDB index -> ${CBIN_PATH} (threads=${BUILD_THREADS}, anchors=${ANCHORS_CBIN})..."
    ENC_ARGS=("$MODEL_BENC" --foldseek-db "$RAW_PREFIX" "$CBIN_PATH" 2)
    if [[ "$ANCHORS_CBIN" != "NONE" ]]; then
        ENC_ARGS+=("$ANCHORS_CBIN")
    fi
    ENC_ARGS+=(-t "$BUILD_THREADS" --idmap "$IDMAP_PATH")

    "$TIME_BIN" -v -o "${LOG_DIR}/2_build_214m.time" \
        "$ENC_BIN" "${ENC_ARGS[@]}" 2>&1 | tee "${LOG_DIR}/2_build_214m.log"

    read -r B_WALL B_RSS _ _ < <(parse_time_v_fields "${LOG_DIR}/2_build_214m.time")
    python3 - "${RAW_PREFIX}.index" "$CBIN_PATH" "$IDMAP_PATH" "${LOG_DIR}/2_build_214m.log" \
              "${RES_DIR}/db_stats_214m.json" "$B_WALL" "$B_RSS" <<'PYEOF'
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

total_idx = 0
with open(idx_path, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            total_idx += 1
stride = max(1, total_idx // 100000)
lens = []
with open(idx_path, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i % stride != 0:
            continue
        parts = line.split()
        if len(parts) >= 3:
            lens.append(max(0, int(parts[2]) - 2))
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
    "dataset": "afdb_214m",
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
print(f"[Stage 2.1] Wrote {out_json}: valid={n_items:,}, skip_rate={skip_rate:.6%}, B/item={stats['bytes_per_item_cbin']}")
PYEOF
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$BUILD_DONE"
else
    echo "[Stage 2.1] 214M index already built (${BUILD_DONE}), skipping."
fi

# ------------------------------------------------------------------
# Sub-step 2.2: Sample 1,000 / 100 / 50 / 10 queries from 214M DB
# ------------------------------------------------------------------
Q1000_AA="${IDX_DIR}/q${Q_LARGE}_aa.fa"; Q1000_DI="${IDX_DIR}/q${Q_LARGE}_3di.fa"; Q1000_CBIN="${IDX_DIR}/q${Q_LARGE}_4b.cbin"
Q100_AA="${IDX_DIR}/q${Q_CW}_aa.fa";     Q100_DI="${IDX_DIR}/q${Q_CW}_3di.fa";     Q100_CBIN="${IDX_DIR}/q${Q_CW}_4b.cbin"
Q50_AA="${IDX_DIR}/q${Q_SMALL}_aa.fa";   Q50_DI="${IDX_DIR}/q${Q_SMALL}_3di.fa";   Q50_CBIN="${IDX_DIR}/q${Q_SMALL}_4b.cbin"
Q10_IDS="${IDX_DIR}/q${Q_WALL}_fs_ids.txt"
Q_DONE="${STATE_DIR}/2_queries_214m.done"

if [[ ! -f "$Q_DONE" ]]; then
    echo "[Stage 2.2] Sampling ${Q_LARGE} uniform benchmark queries directly from ${RAW_PREFIX}..."
    python3 - "$RAW_PREFIX" "$Q_LARGE" "$Q_CW" "$Q_SMALL" "$Q_WALL" \
              "$Q1000_AA" "$Q1000_DI" "$Q100_AA" "$Q100_DI" "$Q50_AA" "$Q50_DI" "$Q10_IDS" <<'PYEOF'
import os, sys

prefix = sys.argv[1]
q_l, q_cw, q_s, q_w = map(int, sys.argv[2:6])
oa_l, od_l, oa_cw, od_cw, oa_s, od_s, o_ids = sys.argv[6:13]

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
stride = max(1, total // (q_l * 2))
aa_sh, ss_sh, h_sh = open_shards(prefix), open_shards(prefix + "_ss"), open_shards(prefix + "_h")

written = 0
with open(prefix + ".index") as fa, open(prefix + "_ss.index") as fs, open(prefix + "_h.index") as fh, \
     open(oa_l, "w") as fal, open(od_l, "w") as fdl, \
     open(oa_cw, "w") as facw, open(od_cw, "w") as fdcw, \
     open(oa_s, "w") as fas, open(od_s, "w") as fds, open(o_ids, "w") as fids:
    for row_i, (la, ls, lh) in enumerate(zip(fa, fs, fh)):
        if row_i % stride != 0:
            continue
        ia, oa_off, oa_len = map(int, la.split()[:3])
        is_, os_off, os_len = map(int, ls.split()[:3])
        ih, oh_off, oh_len = map(int, lh.split()[:3])
        if not (ia == is_ == ih): continue
        aa = read_at(aa_sh, oa_off, oa_len).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore")
        di = read_at(ss_sh, os_off, os_len).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore")
        hd = read_at(h_sh,  oh_off, oh_len).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore").lstrip(">")
        if len(aa) < 40 or len(aa) != len(di): continue
        acc = hd.split()[0] if hd.split() else str(ia)
        fal.write(f">{acc}\n{aa}\n"); fdl.write(f">{acc}\n{di}\n")
        if written < q_cw:
            facw.write(f">{acc}\n{aa}\n"); fdcw.write(f">{acc}\n{di}\n")
        if written < q_s:
            fas.write(f">{acc}\n{aa}\n"); fds.write(f">{acc}\n{di}\n")
        if written < q_w:
            fids.write(f"{ia}\n")
        written += 1
        if written >= q_l: break

for grp in (aa_sh, ss_sh, h_sh):
    for _, _, fp in grp: fp.close()
assert written == q_l, f"Only sampled {written}/{q_l} queries"
print(f"[Stage 2.2] Sampled {written} queries from 214M DB.")
PYEOF

    "$ENC_BIN" "$MODEL_BENC" "$Q1000_AA" "$Q1000_DI" "$Q1000_CBIN" 4 -t "$BUILD_THREADS"
    "$ENC_BIN" "$MODEL_BENC" "$Q100_AA"  "$Q100_DI"  "$Q100_CBIN"  4 -t "$BUILD_THREADS"
    "$ENC_BIN" "$MODEL_BENC" "$Q50_AA"   "$Q50_DI"   "$Q50_CBIN"   4 -t "$BUILD_THREADS"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$Q_DONE"
fi

# ------------------------------------------------------------------
# Sub-step 2.3: Strong Scaling (t=1,4,8 on q50; t=16,32,64 on q1000) + --low-mem comparison
# ------------------------------------------------------------------
HOST_CPUS="$(nproc)"
RUN_SPECS=()
for nt in $SCALING_SMALL_T; do
    (( nt <= HOST_CPUS )) && RUN_SPECS+=("${nt}:${Q_SMALL}:${Q50_CBIN}")
done
for nt in $SCALING_LARGE_T; do
    (( nt <= HOST_CPUS )) && RUN_SPECS+=("${nt}:${Q_LARGE}:${Q1000_CBIN}")
done

MAX_LARGE_T=0
for spec in "${RUN_SPECS[@]}"; do
    IFS=: read -r nt nq qcbin <<< "$spec"
    (( nt > MAX_LARGE_T )) && MAX_LARGE_T="$nt"
    S_DONE="${STATE_DIR}/2_scale_214m_t${nt}.done"
    if [[ ! -f "$S_DONE" ]]; then
        echo "[Stage 2.3] 214M scaling: t=${nt}, n_queries=${nq}, C=${CASCADE_C}, K=${TOPK}..."
        OUT_TSV="${IDX_DIR}/afdb214m_scale_t${nt}.tsv"
        LAT_TSV="${LAT_DIR}/lat_214m_t${nt}.tsv"
        "$TIME_BIN" -v -o "${LOG_DIR}/2_scale_214m_t${nt}.time" \
            "$SRC_BIN" "$qcbin" "$CBIN_PATH" "$OUT_TSV" "$TOPK" "$CASCADE_C" \
            -t "$nt" --idmap "$IDMAP_PATH" --latency-log "$LAT_TSV"
        summarize_latency_csv "$LAT_TSV" "${LAT_DIR}/lat_214m_t${nt}.summary.json"
        if [[ "$nq" == "$Q_LARGE" ]]; then
            # Keep sha256 for --low-mem parity check AND extract first 100 queries as probe
            sha256sum "$OUT_TSV" | awk '{print $1}' > "${LOG_DIR}/2_scale_214m_t${nt}.sha256"
            if [[ ! -f "${RES_DIR}/probe_214m_top100.tsv.gz" ]]; then
                head -n $((100 * TOPK)) "$OUT_TSV" | gzip -c -6 > "${RES_DIR}/probe_214m_top100.tsv.gz"
            fi
        fi
        rm -f "$OUT_TSV"
        date -u +"%Y-%m-%dT%H:%M:%SZ" > "$S_DONE"
    fi
done

# --low-mem vs default parity & RSS check at highest thread count (e.g. t=64, 1,000 queries)
LM_DONE="${STATE_DIR}/2_lowmem_214m.done"
if [[ ! -f "$LM_DONE" && "$MAX_LARGE_T" -gt 0 ]]; then
    echo "[Stage 2.3b] 214M --low-mem vs default parity & RSS check (t=${MAX_LARGE_T}, q=${Q_LARGE})..."
    LM_TSV="${IDX_DIR}/afdb214m_t${MAX_LARGE_T}_lowmem.tsv"
    LM_LAT="${LAT_DIR}/lat_214m_t${MAX_LARGE_T}_lowmem.tsv"
    "$TIME_BIN" -v -o "${LOG_DIR}/2_lowmem_214m_t${MAX_LARGE_T}.time" \
        "$SRC_BIN" "$Q1000_CBIN" "$CBIN_PATH" "$LM_TSV" "$TOPK" "$CASCADE_C" \
        -t "$MAX_LARGE_T" --low-mem --idmap "$IDMAP_PATH" --latency-log "$LM_LAT"
    summarize_latency_csv "$LM_LAT" "${LAT_DIR}/lat_214m_t${MAX_LARGE_T}_lowmem.summary.json"
    LM_SHA="$(sha256sum "$LM_TSV" | awk '{print $1}')"
    DEF_SHA="$(cat "${LOG_DIR}/2_scale_214m_t${MAX_LARGE_T}.sha256")"
    rm -f "$LM_TSV"

    read -r DW DR _ _ < <(parse_time_v_fields "${LOG_DIR}/2_scale_214m_t${MAX_LARGE_T}.time")
    read -r LW LR _ _ < <(parse_time_v_fields "${LOG_DIR}/2_lowmem_214m_t${MAX_LARGE_T}.time")
    python3 - "$DEF_SHA" "$LM_SHA" "$DW" "$DR" "$LW" "$LR" \
              "${LAT_DIR}/lat_214m_t${MAX_LARGE_T}.summary.json" \
              "${LAT_DIR}/lat_214m_t${MAX_LARGE_T}_lowmem.summary.json" \
              "${RES_DIR}/lowmem_vs_default_214m.json" "$MAX_LARGE_T" "$Q_LARGE" "$TOPK" "$CASCADE_C" <<'PYEOF'
import json, sys
dsha, lsha = sys.argv[1], sys.argv[2]
dw, dr, lw, lr = map(float, sys.argv[3:7])
ds, ls = json.load(open(sys.argv[7])), json.load(open(sys.argv[8]))
out_p = sys.argv[9]
nt, nq, topk, cc = map(int, sys.argv[10:14])
doc = {
    "dataset": "afdb_214m",
    "threads": nt,
    "n_queries": nq,
    "topk": topk,
    "cascade_C": cc,
    "default_sha256": dsha,
    "lowmem_sha256": lsha,
    "sha256_match": (dsha == lsha),
    "default_wall_s": round(dw, 4),
    "lowmem_wall_s": round(lw, 4),
    "default_peak_rss_mb": round(dr, 2),
    "lowmem_peak_rss_mb": round(lr, 2),
    "default_lat_mean_ms": ds["mean_ms"],
    "lowmem_lat_mean_ms": ls["mean_ms"],
    "default_lat_p99_ms": ds["p99_ms"],
    "lowmem_lat_p99_ms": ls["p99_ms"],
    "lowmem_latency_log": f"latency/lat_214m_t{nt}_lowmem.tsv.gz",
}
with open(out_p, "w") as f:
    json.dump(doc, f, indent=2)
print(f"[Stage 2.3b] --low-mem parity: sha256_match={doc['sha256_match']}, RSS {dr:.1f} MB -> {lr:.1f} MB")
if not doc["sha256_match"]:
    sys.exit(1)
PYEOF
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$LM_DONE"
fi

# Aggregate bench_214m.{csv,json}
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
    wall_s, rss_mb, maj_f = parse_tv(os.path.join(log_dir, f"2_scale_214m_t{nt}.time"))
    lat = json.load(open(os.path.join(lat_dir, f"lat_214m_t{nt}.summary.json")))
    rows.append({
        "dataset": "afdb_214m",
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
        "latency_log_file": f"latency/lat_214m_t{nt}.tsv.gz",
    })

csv_out = os.path.join(res_dir, "bench_214m.csv")
with open(csv_out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
with open(os.path.join(res_dir, "bench_214m.json"), "w") as f:
    json.dump({"benchmarks": rows}, f, indent=2)
print(f"[Stage 2.3] Wrote {csv_out} ({len(rows)} scaling points).")
PYEOF

# ------------------------------------------------------------------
# Sub-step 2.4: Cold-start vs Warm-cache (t=MAX_THREADS, 100 queries) + perf stat
# ------------------------------------------------------------------
CW_DONE="${STATE_DIR}/2_cold_warm_perf_214m.done"
if [[ ! -f "$CW_DONE" ]]; then
    CW_T="$MAX_THREADS"
    echo "[Stage 2.4] 214M Cold-start vs Warm-cache + perf stat (t=${CW_T}, q=${Q_CW})..."
    drop_page_cache "${LOG_DIR}/2_drop_cache_214m.log"
    "$TIME_BIN" -v -o "${LOG_DIR}/2_cold_214m.time" \
        "$SRC_BIN" "$Q100_CBIN" "$CBIN_PATH" "${IDX_DIR}/cw_cold.tsv" "$TOPK" "$CASCADE_C" \
        -t "$CW_T" --idmap "$IDMAP_PATH" --latency-log "${LAT_DIR}/lat_214m_cold_t${CW_T}.tsv"
    summarize_latency_csv "${LAT_DIR}/lat_214m_cold_t${CW_T}.tsv" "${LAT_DIR}/lat_214m_cold_t${CW_T}.summary.json"

    "$TIME_BIN" -v -o "${LOG_DIR}/2_warm_214m.time" \
        "$SRC_BIN" "$Q100_CBIN" "$CBIN_PATH" "${IDX_DIR}/cw_warm.tsv" "$TOPK" "$CASCADE_C" \
        -t "$CW_T" --idmap "$IDMAP_PATH" --latency-log "${LAT_DIR}/lat_214m_warm_t${CW_T}.tsv"
    summarize_latency_csv "${LAT_DIR}/lat_214m_warm_t${CW_T}.tsv" "${LAT_DIR}/lat_214m_warm_t${CW_T}.summary.json"

    try_perf_stat "${RES_DIR}/perf_stat_214m.log" \
        "$SRC_BIN" "$Q100_CBIN" "$CBIN_PATH" "${IDX_DIR}/cw_perf.tsv" "$TOPK" "$CASCADE_C" \
        -t "$CW_T" --idmap "$IDMAP_PATH"
    rm -f "${IDX_DIR}/cw_cold.tsv" "${IDX_DIR}/cw_warm.tsv" "${IDX_DIR}/cw_perf.tsv"

    read -r C_WALL C_RSS C_MAJ _ < <(parse_time_v_fields "${LOG_DIR}/2_cold_214m.time")
    read -r W_WALL W_RSS W_MAJ _ < <(parse_time_v_fields "${LOG_DIR}/2_warm_214m.time")
    python3 - "${LOG_DIR}/2_drop_cache_214m.log" \
              "${LAT_DIR}/lat_214m_cold_t${CW_T}.summary.json" "${LAT_DIR}/lat_214m_warm_t${CW_T}.summary.json" \
              "${RES_DIR}/cold_vs_warm_214m.json" "$CW_T" "$Q_CW" \
              "$C_WALL" "$C_RSS" "$C_MAJ" "$W_WALL" "$W_RSS" "$W_MAJ" <<'PYEOF'
import json, sys
dlog, csum_p, wsum_p, out_p = sys.argv[1:5]
nt, nq = int(sys.argv[5]), int(sys.argv[6])
cw, cr, cmaj = float(sys.argv[7]), float(sys.argv[8]), int(sys.argv[9])
ww, wr, wmaj = float(sys.argv[10]), float(sys.argv[11]), int(sys.argv[12])
cs, ws = json.load(open(csum_p)), json.load(open(wsum_p))
dropped = "dropped=true" in open(dlog).read()
doc = {
    "dataset": "afdb_214m",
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
    "cold_latency_log": f"latency/lat_214m_cold_t{nt}.tsv.gz",
    "warm_latency_log": f"latency/lat_214m_warm_t{nt}.tsv.gz",
}
with open(out_p, "w") as f:
    json.dump(doc, f, indent=2)
print(f"[Stage 2.4] Wrote {out_p}: cold={cs['mean_ms']:.2f}ms vs warm={ws['mean_ms']:.2f}ms")
PYEOF
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$CW_DONE"
fi

# ------------------------------------------------------------------
# Sub-step 2.5: C Ablation on first 50 queries -> ablation_214m.csv
# ------------------------------------------------------------------
ABL_DONE="${STATE_DIR}/2_ablation_214m.done"
if [[ ! -f "$ABL_DONE" ]]; then
    echo "[Stage 2.5] 214M C ablation (q=${Q_SMALL}, C in {${ABLATION_C_LIST}})..."
    ABL_DIR="${IDX_DIR}/ablation"
    mkdir -p "$ABL_DIR"
    for cval in $ABLATION_C_LIST; do
        "$TIME_BIN" -v -o "${ABL_DIR}/c${cval}.time" \
            "$SRC_BIN" "$Q50_CBIN" "$CBIN_PATH" "${ABL_DIR}/c${cval}.tsv" "$TOPK" "$cval" \
            -t "$MAX_THREADS" --idmap "$IDMAP_PATH" --latency-log "${ABL_DIR}/c${cval}.lat.tsv"
        summarize_latency_csv "${ABL_DIR}/c${cval}.lat.tsv" "${ABL_DIR}/c${cval}.lat.json"
    done
    python3 - "$ABL_DIR" "${RES_DIR}/ablation_214m.csv" "$Q_SMALL" "$MAX_THREADS" "$TOPK" "$ABLATION_C_LIST" <<'PYEOF'
import csv, json, os, sys
from collections import defaultdict

abl_dir, out_csv = sys.argv[1], sys.argv[2]
nq, nt, topk = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
c_list = [int(x) for x in sys.argv[6].split()]

def load_hits(path, limit_k):
    d = defaultdict(list)
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2 and len(d[p[0]]) < limit_k:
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

ref_c0 = load_hits(os.path.join(abl_dir, "c0.tsv"), topk)
rows = []
for cv in c_list:
    wall = parse_wall(os.path.join(abl_dir, f"c{cv}.time"))
    lat = json.load(open(os.path.join(abl_dir, f"c{cv}.lat.json")))
    if cv == 0:
        ov = 1.0
    else:
        cand = load_hits(os.path.join(abl_dir, f"c{cv}.tsv"), topk)
        vals = [len(cand.get(q, set()) & rset) / len(rset) for q, rset in ref_c0.items() if rset]
        ov = round(sum(vals) / max(1, len(vals)), 6)
    rows.append({
        "dataset": "afdb_214m", "ablation_type": "cascade_C", "n_queries": nq, "threads": nt,
        "topk": topk, "cascade_C": cv, "search_wall_s": round(wall, 4),
        "wall_ms_per_query": round(1000.0 * wall / max(1, nq), 4),
        "lat_mean_ms": lat["mean_ms"], "lat_p50_ms": lat["p50_ms"], "lat_p99_ms": lat["p99_ms"],
        "overlap_vs_c0": ov,
    })

with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"[Stage 2.5] Wrote {out_csv} ({len(rows)} rows).")
PYEOF
    rm -rf "$ABL_DIR"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$ABL_DONE"
fi

# ------------------------------------------------------------------
# Sub-step 2.6: Fault-tolerant 10-query Foldseek 214M Memory-Wall Probe
# ------------------------------------------------------------------
WALL_DONE="${STATE_DIR}/2_foldseek_wall_214m.done"
if [[ ! -f "$WALL_DONE" ]]; then
    echo "[Stage 2.6] Running fault-tolerant 10-query Foldseek 214M memory-wall probe (timeout=${WALL_TIMEOUT_S}s)..."
    W_DIR="${IDX_DIR}/fs_wall_214m"
    rm -rf "$W_DIR"
    mkdir -p "$W_DIR/tmp"
    W_RC=0
    if [[ -x "$FOLDSEEK_BIN" ]]; then
        Q_FSDB="${W_DIR}/q10_db"
        "$FOLDSEEK_BIN" createsubdb "$Q10_IDS" "$RAW_PREFIX" "$Q_FSDB"
        "$FOLDSEEK_BIN" createsubdb "$Q10_IDS" "${RAW_PREFIX}_ss" "${Q_FSDB}_ss"
        "$FOLDSEEK_BIN" createsubdb "$Q10_IDS" "${RAW_PREFIX}_h" "${Q_FSDB}_h"
        if [[ -f "${RAW_PREFIX}_ca.index" ]]; then
            "$FOLDSEEK_BIN" createsubdb "$Q10_IDS" "${RAW_PREFIX}_ca" "${Q_FSDB}_ca"
        fi
        set +e
        "$TIME_BIN" -v -o "${LOG_DIR}/2_fs_wall_214m.time" \
            timeout --signal=TERM --kill-after=30 "$WALL_TIMEOUT_S" \
            "$FOLDSEEK_BIN" search "$Q_FSDB" "$RAW_PREFIX" "${W_DIR}/aln" "${W_DIR}/tmp" \
            --threads "$MAX_THREADS" > "${LOG_DIR}/2_fs_wall_214m.log" 2>&1
        W_RC=$?
        set -e
    else
        echo "foldseek_not_installed" > "${LOG_DIR}/2_fs_wall_214m.log"
        W_RC=127
    fi

    W_WALL="0.0"; W_RSS="0.0"
    if [[ -f "${LOG_DIR}/2_fs_wall_214m.time" ]]; then
        read -r W_WALL W_RSS _ _ < <(parse_time_v_fields "${LOG_DIR}/2_fs_wall_214m.time")
    fi
    python3 - "${RES_DIR}/foldseek_wall_214m.json" "$Q_WALL" "$MAX_THREADS" "$WALL_TIMEOUT_S" \
              "$W_RC" "$W_WALL" "$W_RSS" <<'PYEOF'
import json, sys
out_p = sys.argv[1]
nq, nt, tout, rc = map(int, sys.argv[2:6])
wall_s, rss_mb = float(sys.argv[6]), float(sys.argv[7])
status = "ok" if rc == 0 else "timeout" if rc == 124 else "oom_or_killed" if rc in (137, 143) else "error"
doc = {
    "dataset": "afdb_214m",
    "n_queries": nq,
    "threads": nt,
    "timeout_s": tout,
    "exit_code": rc,
    "status": status,
    "wall_s": round(wall_s, 3),
    "peak_rss_mb": round(rss_mb, 2),
}
with open(out_p, "w") as f:
    json.dump(doc, f, indent=2)
print(f"[Stage 2.6] Foldseek 214M wall probe recorded: status={status} rc={rc} wall={wall_s:.1f}s peak_rss={rss_mb:.1f}MB")
PYEOF
    rm -rf "$W_DIR"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$WALL_DONE"
fi

date -u +"%Y-%m-%dT%H:%M:%SZ" > "${STATE_DIR}/2_build_and_bench_214m.done"
echo "[Stage 2] 214M full publication benchmark suite complete."
