#!/usr/bin/env bash
# Stage 0 (Small/Cheap Preemptible Instance):
# Download & verify Foldseek AFDB50 (54M) and full AFDB (214M) directly onto /data/raw/.
# Idempotent and resumable via .done markers; records /usr/bin/time -v telemetry.

set -euo pipefail

DATA_DIR="${DATA_DIR:-/data}"
RAW_DIR="${DATA_DIR}/raw"
TOOLS_DIR="${DATA_DIR}/tools"
RES_DIR="${DATA_DIR}/results"
STATE_DIR="${DATA_DIR}/state"
LOG_DIR="${DATA_DIR}/logs"

THREADS="${THREADS:-$(nproc)}"
DOWNLOAD_54M="${DOWNLOAD_54M:-1}"
DOWNLOAD_214M="${DOWNLOAD_214M:-1}"
AUTO_DECOMPRESS="${AUTO_DECOMPRESS:-1}"

mkdir -p "$RAW_DIR" "$TOOLS_DIR" "$RES_DIR" "$STATE_DIR" "$LOG_DIR"

TIME_BIN="/usr/bin/time"
if [[ ! -x "$TIME_BIN" ]]; then
    echo "ERROR: /usr/bin/time not found. Install GNU time (apt-get install -y time)." >&2
    exit 1
fi

# 1. Install Foldseek static AVX2 binary if missing
FOLDSEEK_BIN="${FOLDSEEK_BIN:-${TOOLS_DIR}/foldseek/bin/foldseek}"
if [[ ! -x "$FOLDSEEK_BIN" ]]; then
    echo "[Stage 0] Downloading Foldseek Linux AVX2 static binary..."
    mkdir -p "${TOOLS_DIR}"
    curl -fsSL "https://mmseqs.com/foldseek/foldseek-linux-avx2.tar.gz" -o "${TOOLS_DIR}/foldseek-linux-avx2.tar.gz"
    tar -xzf "${TOOLS_DIR}/foldseek-linux-avx2.tar.gz" -C "${TOOLS_DIR}"
    rm -f "${TOOLS_DIR}/foldseek-linux-avx2.tar.gz"
fi
echo "[Stage 0] Using foldseek: $(${FOLDSEEK_BIN} version 2>/dev/null || echo "${FOLDSEEK_BIN}")"

check_and_prepare_db() {
    local name="$1"
    local remote_db="$2"
    local db_dir="${RAW_DIR}/${name}"
    local prefix="${db_dir}/${name}"
    local done_flag="${STATE_DIR}/0_download_${name}.done"

    if [[ -f "$done_flag" ]]; then
        echo "[Stage 0] ${name} already verified (${done_flag}), skipping."
        return 0
    fi

    mkdir -p "$db_dir"
    local tmp_dir="${db_dir}/tmp"
    mkdir -p "$tmp_dir"

    if [[ ! -f "${prefix}.index" ]]; then
        echo "[Stage 0] Downloading ${remote_db} -> ${prefix} (threads=${THREADS})..."
        "$TIME_BIN" -v -o "${LOG_DIR}/0_download_${name}.time" \
            "$FOLDSEEK_BIN" databases "$remote_db" "$prefix" "$tmp_dir" \
            --threads "$THREADS" --remove-tmp-files 1 \
            2>&1 | tee "${LOG_DIR}/0_download_${name}.log"
    fi
    rm -rf "$tmp_dir"

    # Check required index files
    for idx in "${prefix}.index" "${prefix}_ss.index" "${prefix}_h.index"; do
        if [[ ! -f "$idx" ]]; then
            echo "ERROR: Missing expected Foldseek index file: ${idx}" >&2
            exit 1
        fi
    done

    # Check .dbtype compression bits and decompress if AUTO_DECOMPRESS=1
    python3 - "$prefix" "$AUTO_DECOMPRESS" "$FOLDSEEK_BIN" "$THREADS" <<'PYEOF'
import os, struct, subprocess, sys
prefix, auto_dec, fs_bin, threads = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]

def is_compressed(base):
    dt = base + ".dbtype"
    if not os.path.exists(dt) or os.path.getsize(dt) < 4:
        return False, 0
    with open(dt, "rb") as f:
        raw = struct.unpack("<I", f.read(4))[0]
    return ((raw & 0x80000000) != 0) or (((raw >> 16) & 1) != 0), raw

for suffix in ("", "_ss", "_h"):
    base = prefix + suffix
    comp, raw = is_compressed(base)
    if comp:
        print(f"[Stage 0] Detected compressed Foldseek stream: {base} (dbtype=0x{raw:08x})")
        if not auto_dec:
            print(f"ERROR: Set AUTO_DECOMPRESS=1 or run '{fs_bin} decompressdb' manually.", file=sys.stderr)
            sys.exit(1)
        out_tmp = base + ".uncomp_tmp"
        subprocess.run([fs_bin, "decompressdb", base, out_tmp, "--threads", threads], check=True)
        # If decompressed output is sharded (no plain out_tmp), remove stale single-file base
        if os.path.exists(f"{out_tmp}.0") and not os.path.exists(out_tmp) and os.path.exists(base):
            os.remove(base)
        # Atomically swap decompressed files into place
        for ext in ("", ".index", ".dbtype"):
            if os.path.exists(out_tmp + ext):
                os.replace(out_tmp + ext, base + ext)
        # Swap all new shards and remove any excess old shards
        k = 0
        while os.path.exists(f"{base}.{k}") or os.path.exists(f"{out_tmp}.{k}"):
            if os.path.exists(f"{out_tmp}.{k}"):
                os.replace(f"{out_tmp}.{k}", f"{base}.{k}")
            else:
                os.remove(f"{base}.{k}")
            k += 1

        print(f"[Stage 0] Decompressed {base} cleanly.")
PYEOF

    # Verify shard discovery & strict numeric monotonic ordering of .index files
    python3 - "$prefix" "${RES_DIR}/manifest_${name}.json" <<'PYEOF'
import json, os, sys, time
prefix, out_json = sys.argv[1], sys.argv[2]

info = {"prefix": prefix, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "streams": {}}
for suffix, key in (("", "aa"), ("_ss", "3di"), ("_h", "header")):
    base = prefix + suffix
    idx_path = base + ".index"
    # Detect shards numerically (.0, .1, ..., .10, ...)
    shards = []
    if os.path.exists(f"{base}.0") and (not os.path.exists(base) or os.path.getsize(base) == 0):
        k = 0
        while os.path.exists(f"{base}.{k}"):
            shards.append((f"{base}.{k}", os.path.getsize(f"{base}.{k}")))
            k += 1
    elif os.path.exists(base):
        shards.append((base, os.path.getsize(base)))
    else:
        raise RuntimeError(f"Missing data file for {base}")

    n_lines = 0
    prev_id = -1
    max_end = 0
    with open(idx_path, "r") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.split()
            rid, off, ln = int(parts[0]), int(parts[1]), int(parts[2])
            if rid <= prev_id:
                raise RuntimeError(f"Index {idx_path} not strictly monotonic at line {n_lines+1}: {prev_id} -> {rid}")
            prev_id = rid
            if off + ln > max_end:
                max_end = off + ln
            n_lines += 1

    total_bytes = sum(sz for _, sz in shards)
    if max_end > total_bytes:
        raise RuntimeError(f"Index {idx_path} max_end ({max_end}) exceeds shard total ({total_bytes})")

    info["streams"][key] = {
        "n_entries": n_lines,
        "n_shards": len(shards),
        "total_bytes": total_bytes,
        "max_end_offset": max_end,
    }
    print(f"  [OK] {key:6s}: entries={n_lines:,} shards={len(shards)} size={total_bytes/1e9:.2f} GB")

with open(out_json, "w") as f:
    json.dump(info, f, indent=2)
PYEOF

    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$done_flag"
    echo "[Stage 0] Completed and verified ${name} -> ${done_flag}"
}

if [[ "$DOWNLOAD_54M" == "1" ]]; then
    check_and_prepare_db "afdb50" "Alphafold/UniProt50-minimal"
fi

if [[ "$DOWNLOAD_214M" == "1" ]]; then
    check_and_prepare_db "afdb214m" "Alphafold/UniProt"
fi

# Run strict automated Stage-0 raw DB verification gate (fails non-zero on any hard error)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERIFY_TARGET="all"
if [[ "$DOWNLOAD_54M" == "1" && "$DOWNLOAD_214M" != "1" ]]; then
    VERIFY_TARGET="afdb50"
elif [[ "$DOWNLOAD_54M" != "1" && "$DOWNLOAD_214M" == "1" ]]; then
    VERIFY_TARGET="afdb214m"
fi
echo "[Stage 0] Running strict Stage-0 raw DB verification gate (target=${VERIFY_TARGET})..."
python3 "${SCRIPT_DIR}/verify_stage0_raw.py" --data-dir "$DATA_DIR" --db "$VERIFY_TARGET"

echo "[Stage 0] All requested AFDB downloads verified on ${DATA_DIR}."
