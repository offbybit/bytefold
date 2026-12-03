#!/usr/bin/env bash
# Stage 1 (64-core / 256 GB Preemptible Instance):
# Build ByteFold 54M AFDB50 index directly from Foldseek DB into /data/index/afdb50/
# and execute 1,000-query latency / throughput / RSS benchmarks -> /data/results/bench_54m.{csv,json}.
# Idempotent and resumable via .done markers.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

DATA_DIR="${DATA_DIR:-/data}"
RAW_PREFIX="${RAW_PREFIX:-${DATA_DIR}/raw/afdb50/afdb50}"
IDX_DIR="${DATA_DIR}/index/afdb50"
RES_DIR="${DATA_DIR}/results"
STATE_DIR="${DATA_DIR}/state"
LOG_DIR="${DATA_DIR}/logs"

MODEL_BENC="${MODEL_BENC:-${DATA_DIR}/models/bytefold_d512.benc}"
ANCHORS_CBIN="${ANCHORS_CBIN:-}"   # Optional 4-bit anchor .cbin for Anchor-CSLS db_bias
BUILD_THREADS="${BUILD_THREADS:-$(nproc)}"
BENCH_THREADS_LIST="${BENCH_THREADS_LIST:-1 $(nproc)}"
Q_COUNT="${Q_COUNT:-1000}"
TOPK="${TOPK:-500}"
CASCADE_C="${CASCADE_C:-20000}"

mkdir -p "$IDX_DIR" "$RES_DIR" "$STATE_DIR" "$LOG_DIR"

TIME_BIN="/usr/bin/time"
[[ -x "$TIME_BIN" ]] || { echo "ERROR: /usr/bin/time not found." >&2; exit 1; }
[[ -f "$MODEL_BENC" ]] || { echo "ERROR: Missing frozen .benc model at MODEL_BENC=${MODEL_BENC}" >&2; exit 1; }
[[ -f "${RAW_PREFIX}.index" ]] || { echo "ERROR: Missing AFDB50 Foldseek DB at ${RAW_PREFIX}.index (run 0_download_afdb.sh first)" >&2; exit 1; }

# 1. Build optimized C99 binaries & verify ISA audit
echo "[Stage 1] Compiling ByteFold C99 binaries..."
make -C "$REPO_DIR" all
make -C "$REPO_DIR" audit > "${LOG_DIR}/1_audit_54m.log"
ENC_BIN="${REPO_DIR}/bin/bytefold_encode_db"
SRC_BIN="${REPO_DIR}/bin/bytefold_cascade_search"

CBIN_PATH="${IDX_DIR}/afdb50.cbin"
IDMAP_PATH="${IDX_DIR}/afdb50.idmap"
BUILD_DONE="${STATE_DIR}/1_build_54m.done"

# 2. Build 54M index directly from Foldseek DB (zero intermediate FASTA)
if [[ ! -f "$BUILD_DONE" ]]; then
    echo "[Stage 1] Building 54M AFDB50 index -> ${CBIN_PATH} (threads=${BUILD_THREADS})..."
    ENC_ARGS=("$MODEL_BENC" --foldseek-db "$RAW_PREFIX" "$CBIN_PATH" 2)
    if [[ -n "$ANCHORS_CBIN" ]]; then
        ENC_ARGS+=("$ANCHORS_CBIN")
    fi
    ENC_ARGS+=(-t "$BUILD_THREADS" --idmap "$IDMAP_PATH")

    "$TIME_BIN" -v -o "${LOG_DIR}/1_build_54m.time" \
        "$ENC_BIN" "${ENC_ARGS[@]}" 2>&1 | tee "${LOG_DIR}/1_build_54m.log"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$BUILD_DONE"
else
    echo "[Stage 1] 54M index already built (${BUILD_DONE}), skipping build."
fi

# 3. Sample Q_COUNT=1,000 deterministic benchmark queries directly from Foldseek DB
Q_AA="${IDX_DIR}/bench_q${Q_COUNT}_aa.fa"
Q_DI="${IDX_DIR}/bench_q${Q_COUNT}_3di.fa"
Q_CBIN="${IDX_DIR}/bench_q${Q_COUNT}_4b.cbin"
Q_DONE="${STATE_DIR}/1_queries_54m.done"

if [[ ! -f "$Q_DONE" ]]; then
    echo "[Stage 1] Extracting ${Q_COUNT} uniform benchmark queries directly from ${RAW_PREFIX}..."
    python3 - "$RAW_PREFIX" "$Q_COUNT" "$Q_AA" "$Q_DI" <<'PYEOF'
import os, sys

prefix, q_count, out_aa, out_di = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]

def open_shards(base):
    shards = []
    if os.path.exists(f"{base}.0") and (not os.path.exists(base) or os.path.getsize(base) == 0):
        k = 0
        cum = 0
        while os.path.exists(f"{base}.{k}"):
            sz = os.path.getsize(f"{base}.{k}")
            shards.append((cum, sz, open(f"{base}.{k}", "rb")))
            cum += sz
            k += 1
    else:
        shards.append((0, os.path.getsize(base), open(base, "rb")))
    return shards

def read_at(shards, off, length):
    rem, cur = length, off
    out = bytearray()
    for start, sz, fp in shards:
        if cur < start + sz:
            l_off = cur - start
            take = min(rem, sz - l_off)
            fp.seek(l_off)
            out.extend(fp.read(take))
            cur += take
            rem -= take
            if rem == 0:
                break
    return bytes(out)

# Count lines in AA index
with open(prefix + ".index", "r") as f:
    total = sum(1 for _ in f)
stride = max(1, total // q_count)
target_rows = set(range(0, total, stride))

aa_sh = open_shards(prefix)
ss_sh = open_shards(prefix + "_ss")
h_sh  = open_shards(prefix + "_h")

written = 0
with open(prefix + ".index") as fa, open(prefix + "_ss.index") as fs, open(prefix + "_h.index") as fh, \
     open(out_aa, "w") as oa, open(out_di, "w") as od:
    for row_i, (la, ls, lh) in enumerate(zip(fa, fs, fh)):
        if row_i not in target_rows:
            continue
        ia, oa_off, oa_len = map(int, la.split()[:3])
        is_, os_off, os_len = map(int, ls.split()[:3])
        ih, oh_off, oh_len = map(int, lh.split()[:3])
        if not (ia == is_ == ih):
            continue
        aa = read_at(aa_sh, oa_off, oa_len).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore")
        di = read_at(ss_sh, os_off, os_len).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore")
        hd = read_at(h_sh,  oh_off, oh_len).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore").lstrip(">")
        if len(aa) < 30 or len(aa) != len(di):
            continue
        acc = hd.split()[0] if hd.split() else str(ia)
        oa.write(f">{acc}\n{aa}\n")
        od.write(f">{acc}\n{di}\n")
        written += 1
        if written >= q_count:
            break

for grp in (aa_sh, ss_sh, h_sh):
    for _, _, fp in grp:
        fp.close()
print(f"[Stage 1] Extracted {written} benchmark queries.")
if written == 0:
    sys.exit(1)
PYEOF

    "$TIME_BIN" -v -o "${LOG_DIR}/1_enc_queries_54m.time" \
        "$ENC_BIN" "$MODEL_BENC" "$Q_AA" "$Q_DI" "$Q_CBIN" 4 -t "$BUILD_THREADS" \
        2>&1 | tee "${LOG_DIR}/1_enc_queries_54m.log"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$Q_DONE"
fi

# 4. Run 1,000-query latency / throughput / RSS benchmarks & emit CSV + JSON
BENCH_DONE="${STATE_DIR}/1_bench_54m.done"
if [[ ! -f "$BENCH_DONE" ]]; then
    for nt in $BENCH_THREADS_LIST; do
        echo "[Stage 1] Running 54M cascade search benchmark (threads=${nt}, C=${CASCADE_C}, topk=${TOPK})..."
        "$TIME_BIN" -v -o "${LOG_DIR}/1_search_54m_t${nt}.time" \
            "$SRC_BIN" "$Q_CBIN" "$CBIN_PATH" "${RES_DIR}/afdb50_bench_t${nt}.tsv" \
            "$TOPK" "$CASCADE_C" -t "$nt" --idmap "$IDMAP_PATH"
    done

    python3 - "$LOG_DIR" "$RES_DIR" "$CBIN_PATH" "$IDMAP_PATH" "$Q_COUNT" "$TOPK" "$CASCADE_C" "$BENCH_THREADS_LIST" <<'PYEOF'
import csv, json, os, re, struct, sys

log_dir, res_dir, cbin_path, idmap_path = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
q_count, topk, cascade_c = int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
threads_list = [int(x) for x in sys.argv[8].split()]

def parse_time_v(path):
    wall_s, max_rss_kb = 0.0, 0
    with open(path) as f:
        for line in f:
            if "Elapsed (wall clock) time" in line:
                tok = line.strip().split()[-1]
                parts = [float(p) for p in tok.split(":")]
                if len(parts) == 3:
                    wall_s = parts[0]*3600 + parts[1]*60 + parts[2]
                elif len(parts) == 2:
                    wall_s = parts[0]*60 + parts[1]
                else:
                    wall_s = parts[0]
            elif "Maximum resident set size" in line:
                m = re.search(r"(\d+)\s*$", line)
                if m:
                    max_rss_kb = int(m.group(1))
    return wall_s, max_rss_kb / 1024.0

with open(cbin_path, "rb") as f:
    hdr = f.read(128)
n_items = struct.unpack_from("<Q", hdr, 24)[0]
cbin_bytes = os.path.getsize(cbin_path)
idmap_bytes = os.path.getsize(idmap_path) if os.path.exists(idmap_path) else 0

b_wall, b_rss_mb = parse_time_v(os.path.join(log_dir, "1_build_54m.time"))
q_wall, q_rss_mb = parse_time_v(os.path.join(log_dir, "1_enc_queries_54m.time"))

rows = []
for nt in threads_list:
    s_wall, s_rss_mb = parse_time_v(os.path.join(log_dir, f"1_search_54m_t{nt}.time"))
    rows.append({
        "dataset": "afdb50_54m",
        "n_db": n_items,
        "cbin_bytes": cbin_bytes,
        "idmap_bytes": idmap_bytes,
        "bytes_per_protein_cbin": round(cbin_bytes / max(1, n_items), 2),
        "build_wall_s": round(b_wall, 3),
        "build_peak_rss_mb": round(b_rss_mb, 2),
        "q_enc_wall_s": round(q_wall, 3),
        "n_queries": q_count,
        "topk": topk,
        "cascade_C": cascade_c,
        "search_threads": nt,
        "search_wall_s": round(s_wall, 4),
        "ms_per_query": round(1000.0 * s_wall / max(1, q_count), 3),
        "queries_per_sec": round(q_count / max(1e-9, s_wall), 2),
        "search_peak_rss_mb": round(s_rss_mb, 2),
    })

csv_out = os.path.join(res_dir, "bench_54m.csv")
with open(csv_out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

json_out = os.path.join(res_dir, "bench_54m.json")
with open(json_out, "w") as f:
    json.dump({"benchmarks": rows}, f, indent=2)

print(f"[Stage 1] Wrote {csv_out} and {json_out}")
for r in rows:
    print(f"  t={r['search_threads']:2d}: wall={r['search_wall_s']}s ({r['ms_per_query']} ms/q, {r['queries_per_sec']} q/s), RSS={r['search_peak_rss_mb']} MB")
PYEOF

    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$BENCH_DONE"
else
    echo "[Stage 1] 54M benchmark already completed (${BENCH_DONE}), skipping."
fi
