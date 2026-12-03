#!/usr/bin/env bash
# Stage 2 (64-core / 256 GB Preemptible Instance):
# Build full 214M AFDB index directly from Foldseek DB into /data/index/afdb214m/
# and execute multi-core scaling benchmarks (16 / 32 / 64 threads) -> /data/results/bench_214m.{csv,json}.
# Idempotent and resumable via .done markers.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

DATA_DIR="${DATA_DIR:-/data}"
RAW_PREFIX="${RAW_PREFIX:-${DATA_DIR}/raw/afdb214m/afdb214m}"
IDX_DIR="${DATA_DIR}/index/afdb214m"
RES_DIR="${DATA_DIR}/results"
STATE_DIR="${DATA_DIR}/state"
LOG_DIR="${DATA_DIR}/logs"

MODEL_BENC="${MODEL_BENC:-${DATA_DIR}/models/bytefold_d512.benc}"
ANCHORS_CBIN="${ANCHORS_CBIN:-}"
BUILD_THREADS="${BUILD_THREADS:-$(nproc)}"
SCALING_THREADS="${SCALING_THREADS:-16 32 64}"
Q_COUNT="${Q_COUNT:-1000}"
TOPK="${TOPK:-500}"
CASCADE_C="${CASCADE_C:-20000}"
LOW_MEM_FLAG="${LOW_MEM_FLAG:-}"   # Optional: set "--low-mem" to benchmark 4 KB/thread scratch mode

mkdir -p "$IDX_DIR" "$RES_DIR" "$STATE_DIR" "$LOG_DIR"

TIME_BIN="/usr/bin/time"
[[ -x "$TIME_BIN" ]] || { echo "ERROR: /usr/bin/time not found." >&2; exit 1; }
[[ -f "$MODEL_BENC" ]] || { echo "ERROR: Missing frozen .benc model at MODEL_BENC=${MODEL_BENC}" >&2; exit 1; }
[[ -f "${RAW_PREFIX}.index" ]] || { echo "ERROR: Missing 214M AFDB Foldseek DB at ${RAW_PREFIX}.index (run 0_download_afdb.sh first)" >&2; exit 1; }

echo "[Stage 2] Compiling ByteFold C99 binaries..."
make -C "$REPO_DIR" all
make -C "$REPO_DIR" audit > "${LOG_DIR}/2_audit_214m.log"
ENC_BIN="${REPO_DIR}/bin/bytefold_encode_db"
SRC_BIN="${REPO_DIR}/bin/bytefold_cascade_search"

CBIN_PATH="${IDX_DIR}/afdb214m.cbin"
IDMAP_PATH="${IDX_DIR}/afdb214m.idmap"
BUILD_DONE="${STATE_DIR}/2_build_214m.done"

# 1. Build 214M index directly from Foldseek DB (bounded RSS < 1 GB, zero temp files)
if [[ ! -f "$BUILD_DONE" ]]; then
    echo "[Stage 2] Building 214M AFDB index -> ${CBIN_PATH} (threads=${BUILD_THREADS})..."
    ENC_ARGS=("$MODEL_BENC" --foldseek-db "$RAW_PREFIX" "$CBIN_PATH" 2)
    if [[ -n "$ANCHORS_CBIN" ]]; then
        ENC_ARGS+=("$ANCHORS_CBIN")
    fi
    ENC_ARGS+=(-t "$BUILD_THREADS" --idmap "$IDMAP_PATH")

    "$TIME_BIN" -v -o "${LOG_DIR}/2_build_214m.time" \
        "$ENC_BIN" "${ENC_ARGS[@]}" 2>&1 | tee "${LOG_DIR}/2_build_214m.log"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$BUILD_DONE"
else
    echo "[Stage 2] 214M index already built (${BUILD_DONE}), skipping build."
fi

# 2. Reuse 54M benchmark queries if available, otherwise sample Q_COUNT=1,000 from 214M
Q_CBIN="${IDX_DIR}/bench_q${Q_COUNT}_4b.cbin"
Q_DONE="${STATE_DIR}/2_queries_214m.done"
if [[ ! -f "$Q_DONE" ]]; then
    if [[ -f "${DATA_DIR}/index/afdb50/bench_q${Q_COUNT}_4b.cbin" ]]; then
        cp "${DATA_DIR}/index/afdb50/bench_q${Q_COUNT}_4b.cbin" "$Q_CBIN"
        echo "[Stage 2] Reused ${Q_COUNT} encoded queries from AFDB50 benchmark."
    else
        Q_AA="${IDX_DIR}/bench_q${Q_COUNT}_aa.fa"
        Q_DI="${IDX_DIR}/bench_q${Q_COUNT}_3di.fa"
        echo "[Stage 2] Sampling ${Q_COUNT} uniform queries from ${RAW_PREFIX}..."
        python3 - "$RAW_PREFIX" "$Q_COUNT" "$Q_AA" "$Q_DI" <<'PYEOF'
import os, sys
prefix, q_count, out_aa, out_di = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]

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
stride = max(1, total // q_count)
aa_sh, ss_sh, h_sh = open_shards(prefix), open_shards(prefix + "_ss"), open_shards(prefix + "_h")
written = 0
with open(prefix + ".index") as fa, open(prefix + "_ss.index") as fs, open(prefix + "_h.index") as fh, \
     open(out_aa, "w") as oa, open(out_di, "w") as od:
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
        if len(aa) < 30 or len(aa) != len(di): continue
        acc = hd.split()[0] if hd.split() else str(ia)
        oa.write(f">{acc}\n{aa}\n"); od.write(f">{acc}\n{di}\n")
        written += 1
        if written >= q_count: break
for grp in (aa_sh, ss_sh, h_sh):
    for _, _, fp in grp: fp.close()
if written == 0: sys.exit(1)
PYEOF
        "$TIME_BIN" -v -o "${LOG_DIR}/2_enc_queries_214m.time" \
            "$ENC_BIN" "$MODEL_BENC" "$Q_AA" "$Q_DI" "$Q_CBIN" 4 -t "$BUILD_THREADS"
    fi
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$Q_DONE"
fi

# 3. Multi-core scaling benchmark (16 / 32 / 64 threads) with individual resumable markers
HOST_CPUS="$(nproc)"
RUN_LIST=()
for nt in $SCALING_THREADS; do
    if (( nt > HOST_CPUS )); then
        echo "[Stage 2] Skipping threads=${nt} (exceeds host nproc=${HOST_CPUS})."
        continue
    fi
    RUN_LIST+=("$nt")
    T_DONE="${STATE_DIR}/2_bench_214m_t${nt}.done"
    if [[ ! -f "$T_DONE" ]]; then
        echo "[Stage 2] Running 214M scaling benchmark (threads=${nt}, C=${CASCADE_C}, topk=${TOPK} ${LOW_MEM_FLAG})..."
        SRC_ARGS=("$Q_CBIN" "$CBIN_PATH" "${RES_DIR}/afdb214m_bench_t${nt}.tsv" "$TOPK" "$CASCADE_C" -t "$nt" --idmap "$IDMAP_PATH")
        if [[ -n "$LOW_MEM_FLAG" ]]; then
            SRC_ARGS+=("$LOW_MEM_FLAG")
        fi
        "$TIME_BIN" -v -o "${LOG_DIR}/2_search_214m_t${nt}.time" "$SRC_BIN" "${SRC_ARGS[@]}"
        date -u +"%Y-%m-%dT%H:%M:%SZ" > "$T_DONE"
    else
        echo "[Stage 2] Scaling point threads=${nt} already complete (${T_DONE}), skipping."
    fi
done

# 4. Aggregate machine-readable CSV & JSON summary
python3 - "$LOG_DIR" "$RES_DIR" "$CBIN_PATH" "$IDMAP_PATH" "$Q_COUNT" "$TOPK" "$CASCADE_C" "${RUN_LIST[*]}" <<'PYEOF'
import csv, json, os, re, struct, sys

log_dir, res_dir, cbin_path, idmap_path = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
q_count, topk, cascade_c = int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
threads_list = [int(x) for x in sys.argv[8].split() if x]

def parse_time_v(path):
    wall_s, max_rss_kb = 0.0, 0
    if not os.path.exists(path):
        return wall_s, 0.0
    with open(path) as f:
        for line in f:
            if "Elapsed (wall clock) time" in line:
                tok = line.strip().split()[-1]
                parts = [float(p) for p in tok.split(":")]
                wall_s = (parts[0]*3600 + parts[1]*60 + parts[2]) if len(parts) == 3 else \
                         (parts[0]*60 + parts[1]) if len(parts) == 2 else parts[0]
            elif "Maximum resident set size" in line:
                m = re.search(r"(\d+)\s*$", line)
                if m: max_rss_kb = int(m.group(1))
    return wall_s, max_rss_kb / 1024.0

with open(cbin_path, "rb") as f:
    hdr = f.read(128)
n_items = struct.unpack_from("<Q", hdr, 24)[0]
cbin_bytes = os.path.getsize(cbin_path)
idmap_bytes = os.path.getsize(idmap_path) if os.path.exists(idmap_path) else 0
b_wall, b_rss_mb = parse_time_v(os.path.join(log_dir, "2_build_214m.time"))

rows = []
for nt in threads_list:
    s_wall, s_rss_mb = parse_time_v(os.path.join(log_dir, f"2_search_214m_t{nt}.time"))
    rows.append({
        "dataset": "afdb_214m",
        "n_db": n_items,
        "cbin_bytes": cbin_bytes,
        "cbin_gb": round(cbin_bytes / (1024**3), 3),
        "idmap_bytes": idmap_bytes,
        "bytes_per_protein_cbin": round(cbin_bytes / max(1, n_items), 2),
        "build_wall_s": round(b_wall, 3),
        "build_peak_rss_mb": round(b_rss_mb, 2),
        "n_queries": q_count,
        "topk": topk,
        "cascade_C": cascade_c,
        "search_threads": nt,
        "search_wall_s": round(s_wall, 4),
        "ms_per_query": round(1000.0 * s_wall / max(1, q_count), 3),
        "queries_per_sec": round(q_count / max(1e-9, s_wall), 2),
        "search_peak_rss_mb": round(s_rss_mb, 2),
    })

if rows:
    csv_out = os.path.join(res_dir, "bench_214m.csv")
    with open(csv_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json_out = os.path.join(res_dir, "bench_214m.json")
    with open(json_out, "w") as f:
        json.dump({"benchmarks": rows}, f, indent=2)
    print(f"[Stage 2] Wrote {csv_out} and {json_out}")
    for r in rows:
        print(f"  t={r['search_threads']:2d}: wall={r['search_wall_s']}s ({r['ms_per_query']} ms/q, {r['queries_per_sec']} q/s), RSS={r['search_peak_rss_mb']} MB")
PYEOF

date -u +"%Y-%m-%dT%H:%M:%SZ" > "${STATE_DIR}/2_build_and_bench_214m.done"
echo "[Stage 2] 214M build & multi-core scaling benchmark complete."
