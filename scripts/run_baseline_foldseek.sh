#!/usr/bin/env bash
# Phase 2: Fair same-machine single-core Foldseek Stage-1 prefilter baseline.
# Runs 5 consecutive iterations (--threads 1, --max-seqs 500) of:
#   1. Foldseek --prefilter-mode 0 (k-mer/ungapped prefilter: `foldseek prefilter`)
#   2. Foldseek --prefilter-mode 1 (memory-saving ungapped prefilter: `foldseek ungappedprefilter`)
# Collects Wall-clock time (s) and Max RSS (MB) via `/usr/bin/time -v`,
# computes Median & IQR, evaluates Top-500 candidates with frozen `eval_prefilter.py`,
# and writes `exp01_3di/results/baseline_foldseek.csv` and `baseline_foldseek_runs.tsv`.

set -euo pipefail

DRIVE_EXP="${DRIVE_EXP:-/content/drive/MyDrive/biobit/exp01_3di}"
WORK_EXP="${WORK_EXP:-/content/work/biobit/exp01_3di}"
FS="${WORK_EXP}/bin/foldseek_bin"
DB="${WORK_EXP}/db/scope40"
EVAL_PY="${DRIVE_EXP}/src/eval_prefilter.py"
META_TSV="${DRIVE_EXP}/data/scope40_meta.tsv"
RUNS_TSV="${DRIVE_EXP}/results/baseline_foldseek_runs.tsv"
OUT_CSV="${DRIVE_EXP}/results/baseline_foldseek.csv"
N_RUNS="${N_RUNS:-5}"

mkdir -p "${WORK_EXP}/bench" "${DRIVE_EXP}/results"
rm -f "${RUNS_TSV}" "${OUT_CSV}"
printf "method\trun_idx\twall_s\tuser_s\tsys_s\tmax_rss_kb\tmax_rss_mb\n" > "${RUNS_TSV}"

parse_and_record() {
    local method="$1"
    local run_idx="$2"
    local time_log="$3"
    python3 - "$method" "$run_idx" "$time_log" "$RUNS_TSV" <<'PYEOF'
import re, sys

method, run_idx, log_path, out_tsv = sys.argv[1:5]
txt = open(log_path, "r", encoding="utf-8", errors="ignore").read()

def grab(pattern):
    m = re.search(pattern, txt)
    if not m:
        raise RuntimeError(f"Could not parse {pattern} from {log_path}\n{txt}")
    return m.group(1).strip()

wall_str = grab(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*([0-9:.]+)")
parts = wall_str.split(":")
if len(parts) == 2:
    wall_s = int(parts[0]) * 60 + float(parts[1])
elif len(parts) == 3:
    wall_s = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
else:
    wall_s = float(wall_str)

user_s = float(grab(r"User time \(seconds\):\s*([0-9.]+)"))
sys_s = float(grab(r"System time \(seconds\):\s*([0-9.]+)"))
rss_kb = int(grab(r"Maximum resident set size \(kbytes\):\s*([0-9]+)"))
rss_mb = rss_kb / 1024.0

with open(out_tsv, "a", encoding="utf-8") as f:
    f.write(f"{method}\t{run_idx}\t{wall_s:.4f}\t{user_s:.4f}\t{sys_s:.4f}\t{rss_kb}\t{rss_mb:.2f}\n")
print(f"[{method} run {run_idx}] wall={wall_s:.2f}s user={user_s:.2f}s sys={sys_s:.2f}s max_rss={rss_mb:.2f}MB", flush=True)
PYEOF
}

eval_method() {
    local method="$1"
    local pref_db="$2"
    local append_flag="$3"
    local cand_tsv="${WORK_EXP}/bench/${method}_top500.tsv"

    echo "Converting ${method} prefilter DB to TSV..."
    "${FS}" createtsv "${DB}" "${DB}" "${pref_db}" "${cand_tsv}" -v 0

    read -r w_med w_iqr r_med r_iqr < <(python3 - "$method" "$RUNS_TSV" <<'PYEOF'
import csv, sys, numpy as np
method, path = sys.argv[1], sys.argv[2]
walls, rsss = [], []
with open(path, "r", encoding="utf-8") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        if row["method"] == method:
            walls.append(float(row["wall_s"]))
            rsss.append(float(row["max_rss_mb"]))
w_med = float(np.median(walls))
w_iqr = float(np.percentile(walls, 75) - np.percentile(walls, 25))
r_med = float(np.median(rsss))
r_iqr = float(np.percentile(rsss, 75) - np.percentile(rsss, 25))
print(f"{w_med:.6f} {w_iqr:.6f} {r_med:.4f} {r_iqr:.4f}")
PYEOF
    )

    echo "Evaluating ${method} (wall_median=${w_med}s IQR=${w_iqr}s, rss_median=${r_med}MB IQR=${r_iqr}MB)..."
    if [[ "$append_flag" == "append" ]]; then
        python3 "${EVAL_PY}" \
            --meta "${META_TSV}" \
            --candidates "${cand_tsv}" \
            --method "${method}" \
            --max-k 500 \
            --wall-median-s "${w_med}" \
            --wall-iqr-s "${w_iqr}" \
            --max-rss-mb-median "${r_med}" \
            --max-rss-mb-iqr "${r_iqr}" \
            --out-csv "${OUT_CSV}" \
            --append
    else
        python3 "${EVAL_PY}" \
            --meta "${META_TSV}" \
            --candidates "${cand_tsv}" \
            --method "${method}" \
            --max-k 500 \
            --wall-median-s "${w_med}" \
            --wall-iqr-s "${w_iqr}" \
            --max-rss-mb-median "${r_med}" \
            --max-rss-mb-iqr "${r_iqr}" \
            --out-csv "${OUT_CSV}"
    fi
}

echo "=========================================="
echo " Phase 2: Foldseek --prefilter-mode 1 (x${N_RUNS})"
echo "=========================================="
for i in $(seq 1 "${N_RUNS}"); do
    PREF_OUT="${WORK_EXP}/bench/pref_mode1_run${i}"
    TIME_LOG="${WORK_EXP}/bench/time_mode1_run${i}.log"
    rm -f "${PREF_OUT}"* "${TIME_LOG}"
    /usr/bin/time -v -o "${TIME_LOG}" \
        "${FS}" ungappedprefilter "${DB}_ss" "${DB}_ss" "${PREF_OUT}" \
        -c 0 -e 1.79769e+308 --cov-mode 0 \
        --comp-bias-corr 1 --comp-bias-corr-scale 0.15 \
        --min-ungapped-score 30 --mask-n-repeat 6 \
        --max-seqs 500 --db-load-mode 0 --gpu 0 \
        --prefilter-mode 1 --threads 1 --compressed 0 -v 1
    parse_and_record "foldseek_prefilter_mode1" "${i}" "${TIME_LOG}"
    if [[ "${i}" -lt "${N_RUNS}" ]]; then
        rm -f "${PREF_OUT}"*
    fi
done
eval_method "foldseek_prefilter_mode1" "${WORK_EXP}/bench/pref_mode1_run${N_RUNS}" "new"

echo "=========================================="
echo " Phase 2: Foldseek --prefilter-mode 0 (x${N_RUNS})"
echo "=========================================="
for i in $(seq 1 "${N_RUNS}"); do
    PREF_OUT="${WORK_EXP}/bench/pref_mode0_run${i}"
    TIME_LOG="${WORK_EXP}/bench/time_mode0_run${i}.log"
    rm -f "${PREF_OUT}"* "${TIME_LOG}"
    /usr/bin/time -v -o "${TIME_LOG}" \
        "${FS}" prefilter "${DB}_ss" "${DB}_ss" "${PREF_OUT}" \
        -s 9.5 -k 0 --target-search-mode 0 \
        --max-seq-len 65535 --max-seqs 500 \
        --split 0 --split-mode 2 --split-memory-limit 0 \
        -c 0 --cov-mode 0 \
        --comp-bias-corr 1 --comp-bias-corr-scale 0.15 \
        --diag-score 1 --exact-kmer-matching 0 \
        --mask 0 --mask-prob 0.999995 --mask-lower-case 1 --mask-n-repeat 6 \
        --min-ungapped-score 30 --add-self-matches 0 \
        --spaced-kmer-mode 1 --db-load-mode 0 \
        --threads 1 --compressed 0 -v 1
    parse_and_record "foldseek_prefilter_mode0" "${i}" "${TIME_LOG}"
    if [[ "${i}" -lt "${N_RUNS}" ]]; then
        rm -f "${PREF_OUT}"*
    fi
done
eval_method "foldseek_prefilter_mode0" "${WORK_EXP}/bench/pref_mode0_run${N_RUNS}" "append"

echo "=========================================="
echo " ALL PHASE 2 BENCHMARKS COMPLETE!"
echo "=========================================="
cat "${OUT_CSV}"
