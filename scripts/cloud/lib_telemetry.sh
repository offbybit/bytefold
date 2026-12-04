#!/usr/bin/env bash
# Shared publication-grade telemetry helpers for ByteFold cloud benchmarks.
# Sourced by 0_download_afdb.sh .. 3_mine_dark_proteome.sh.

set -euo pipefail

# Parse GNU /usr/bin/time -v output -> prints "wall_s rss_mb major_faults minor_faults"
parse_time_v_fields() {
    local time_log="$1"
    python3 - "$time_log" <<'PYEOF'
import re, sys
path = sys.argv[1]
wall_s, rss_kb, maj_flt, min_flt = 0.0, 0, 0, 0
with open(path, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        if "Elapsed (wall clock) time" in line:
            tok = line.strip().split()[-1]
            parts = [float(p) for p in tok.split(":")]
            if len(parts) == 3:
                wall_s = parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
            elif len(parts) == 2:
                wall_s = parts[0] * 60.0 + parts[1]
            else:
                wall_s = parts[0]
        elif "Maximum resident set size" in line:
            m = re.search(r"(\d+)\s*$", line)
            if m:
                rss_kb = int(m.group(1))
        elif "Major (requiring I/O) page faults" in line:
            m = re.search(r"(\d+)\s*$", line)
            if m:
                maj_flt = int(m.group(1))
        elif "Minor (reclaiming a frame) page faults" in line:
            m = re.search(r"(\d+)\s*$", line)
            if m:
                min_flt = int(m.group(1))
print(f"{wall_s:.6f} {rss_kb / 1024.0:.4f} {maj_flt} {min_flt}")
PYEOF
}

# Collect hardware, OS, compiler, /data sequential read throughput, git & cloud ISA audit
collect_sysinfo() {
    local out_dir="$1"
    local repo_dir="$2"
    local data_dir="${3:-/data}"
    local foldseek_bin="${4:-${data_dir}/tools/foldseek/bin/foldseek}"

    mkdir -p "$out_dir"
    echo "[Telemetry] Collecting system telemetry into ${out_dir}..."

    lscpu > "${out_dir}/lscpu.txt" 2>&1 || true
    free -h > "${out_dir}/free.txt" 2>&1 || true
    uname -a > "${out_dir}/uname.txt" 2>&1 || true
    gcc --version > "${out_dir}/gcc.txt" 2>&1 || true
    df -h "$data_dir" > "${out_dir}/df_data.txt" 2>&1 || df -h . > "${out_dir}/df_data.txt" 2>&1 || true

    {
        echo "commit=$(git -C "$repo_dir" rev-parse HEAD 2>/dev/null || echo unknown)"
        echo "tag=$(git -C "$repo_dir" describe --tags --always 2>/dev/null || echo unknown)"
        echo "branch=$(git -C "$repo_dir" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
        echo "dirty=$(git -C "$repo_dir" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
    } > "${out_dir}/git_info.txt"

    if [[ -x "$foldseek_bin" ]]; then
        "$foldseek_bin" version > "${out_dir}/foldseek_version.txt" 2>&1 || echo "unknown" > "${out_dir}/foldseek_version.txt"
    elif command -v foldseek >/dev/null 2>&1; then
        foldseek version > "${out_dir}/foldseek_version.txt" 2>&1 || echo "unknown" > "${out_dir}/foldseek_version.txt"
    else
        echo "not_installed" > "${out_dir}/foldseek_version.txt"
    fi

    # 1 GB sequential read benchmark on $data_dir (configurable via DISK_BENCH_MB, default 1024)
    local bench_mb="${DISK_BENCH_MB:-1024}"
    local probe_file="${data_dir}/.bytefold_disk_bench_${$}.bin"
    local seq_read_mbs="0.0"
    if [[ -w "$data_dir" ]]; then
        if dd if=/dev/zero of="$probe_file" bs=4M count=$((bench_mb / 4 > 0 ? bench_mb / 4 : 1)) status=none 2>/dev/null; then
            sync || true
            # Drop cache if possible for honest disk read measurement
            drop_page_cache "${out_dir}/disk_drop_cache.log" >/dev/null 2>&1 || true
            seq_read_mbs="$(python3 - "$probe_file" <<'PYEOF'
import os, sys, time
p = sys.argv[1]
sz = os.path.getsize(p)
t0 = time.monotonic()
with open(p, "rb", buffering=0) as f:
    while f.read(4 * 1024 * 1024):
        pass
dt = max(1e-6, time.monotonic() - t0)
print(f"{(sz / (1024*1024)) / dt:.2f}")
PYEOF
)"
            rm -f "$probe_file"
        fi
    fi
    echo "seq_read_mb_s=${seq_read_mbs} (size_mb=${bench_mb})" > "${out_dir}/disk_seq_read.txt"

    # Re-run ISA zero-multiply audit on the cloud host itself
    echo "[Telemetry] Running cloud-host make audit -> ${out_dir}/cloud_isa_audit.log"
    make -C "$repo_dir" audit 2>&1 | tee "${out_dir}/cloud_isa_audit.log"

    # Emit structured sysinfo.json
    python3 - "$out_dir" "$seq_read_mbs" "$bench_mb" <<'PYEOF'
import json, os, re, sys, time
out_dir, seq_mbs, bench_mb = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])

def rd(name):
    p = os.path.join(out_dir, name)
    return open(p, "r", encoding="utf-8", errors="ignore").read().strip() if os.path.exists(p) else ""

lscpu_txt = rd("lscpu.txt")
m_model = re.search(r"Model name:\s*(.+)", lscpu_txt)
m_cpus  = re.search(r"^CPU\(s\):\s*(\d+)", lscpu_txt, re.M)
git_kv = {}
for line in rd("git_info.txt").splitlines():
    if "=" in line:
        k, v = line.split("=", 1)
        git_kv[k.strip()] = v.strip()

isa_txt = rd("cloud_isa_audit.log")
isa_pass = "[ALL ISA AUDITS PASSED: 0 MULTIPLY INSTRUCTIONS]" in isa_txt

info = {
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "cpu_model": m_model.group(1).strip() if m_model else "unknown",
    "cpu_count": int(m_cpus.group(1)) if m_cpus else 0,
    "has_popcnt": ("popcnt" in lscpu_txt.lower()),
    "uname": rd("uname.txt"),
    "gcc_first_line": rd("gcc.txt").splitlines()[0] if rd("gcc.txt") else "unknown",
    "foldseek_version": rd("foldseek_version.txt"),
    "disk_seq_read_mb_s": seq_mbs,
    "disk_bench_mb": bench_mb,
    "git": git_kv,
    "cloud_isa_audit_passed": isa_pass,
}
with open(os.path.join(out_dir, "sysinfo.json"), "w", encoding="utf-8") as f:
    json.dump(info, f, indent=2)
PYEOF
}

# Attempt to drop Linux OS page cache; never aborts if unprivileged
drop_page_cache() {
    local status_log="${1:-/dev/null}"
    sync || true
    if [[ "$(id -u)" -eq 0 ]]; then
        if echo 3 > /proc/sys/vm/drop_caches 2>/dev/null; then
            echo "dropped=true method=root" | tee "$status_log"
            return 0
        fi
    elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
        if sudo -n sh -c 'sync && echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null; then
            echo "dropped=true method=sudo" | tee "$status_log"
            return 0
        fi
    fi
    echo "dropped=false method=no_privilege" | tee "$status_log"
    return 0
}

# Summarize --latency-log TSV (query_idx\tquery_id\tlatency_ms) -> JSON (and optional CSV)
summarize_latency_csv() {
    local lat_tsv="$1"
    local out_json="$2"
    local out_csv="${3:-}"
    python3 - "$lat_tsv" "$out_json" "$out_csv" <<'PYEOF'
import csv, gzip, json, math, os, sys

lat_path, out_json, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
opener = gzip.open if lat_path.endswith(".gz") else open
vals = []
with opener(lat_path, "rt", encoding="utf-8") as f:
    for line in f:
        s = line.strip()
        if not s:
            continue
        parts = s.split("\t")
        if len(parts) < 3:
            continue
        v = float(parts[2])
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"Invalid latency value in {lat_path}: {line!r}")
        vals.append(v)

if not vals:
    raise RuntimeError(f"Empty latency log: {lat_path}")

vals.sort()
n = len(vals)
mean = sum(vals) / n
var = sum((x - mean) ** 2 for x in vals) / n
std = math.sqrt(var)

def pct(p):
    if n == 1:
        return vals[0]
    pos = (p / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac

summary = {
    "source_file": os.path.basename(lat_path),
    "count": n,
    "mean_ms": round(mean, 6),
    "std_ms": round(std, 6),
    "min_ms": round(vals[0], 6),
    "p50_ms": round(pct(50.0), 6),
    "p90_ms": round(pct(90.0), 6),
    "p95_ms": round(pct(95.0), 6),
    "p99_ms": round(pct(99.0), 6),
    "max_ms": round(vals[-1], 6),
}
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

if out_csv:
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)
PYEOF
}

# Fault-tolerant hardware counter capture via perf stat
try_perf_stat() {
    local perf_log="$1"
    shift
    local events="cycles,instructions,cache-references,cache-misses,LLC-loads,LLC-load-misses,page-faults"
    if command -v perf >/dev/null 2>&1; then
        echo "[Telemetry] Attempting perf stat (${events}) -> ${perf_log}"
        if perf stat -e "$events" -o "$perf_log" -- "$@" 2>/dev/null; then
            if grep -qE "cycles|instructions|page-faults" "$perf_log" 2>/dev/null; then
                return 0
            fi
        fi
        {
            echo "# perf stat unavailable or restricted by cloud hypervisor/vPMU; ran command directly."
            echo "# command: $*"
        } > "$perf_log"
    else
        {
            echo "# perf binary not installed in PATH; skipped hardware PMU capture."
            echo "# command: $*"
        } > "$perf_log"
    fi
    "$@"
}
