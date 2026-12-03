#!/usr/bin/env python3
"""
Phase 3 Full Ablation Runner (v0 -> v1 -> v2 -> v3) on Colab pure-CPU instance.

Executes:
  1. C99 compilation (-O3 -march=native -mpopcnt -std=c99 -Wall -Wextra -Werror),
     500,000-case ASan+UBSan differential test, and objdump -d ISA zero-multiply audit.
  2. Strictly unsupervised feature extraction (NEVER reads scope40_meta.tsv).
  3. v0 (AA-only, 3Di-only, Multi-view; 64B & 128B 2-bit + FP32 upper bounds).
  4. v1 (Official 3Di + BLOSUM62 PSD substitution kernel; 64B & 128B 2-bit + FP32).
  5. v2 (Unsupervised centering + CSLS integer db_bias[j]; 64B & 128B 2-bit + FP32).
  6. v3 (Fixed-byte 64B & 128B bit-width ablation: 1-bit, 2-bit sym, 4x2 asym, 4-bit sym).

Every C99 binary config is timed 5 consecutive times with /usr/bin/time -v (single-core),
computing Wall-clock Median/IQR and Max RSS Median/IQR, and evaluated by frozen eval_prefilter.py.
"""

import os
import re
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

# Add src/ to import build_features and eval_prefilter
DRIVE_ROOT = os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/biobit")
WORK_ROOT = os.environ.get("WORK_ROOT", "/content/work/biobit")
DRIVE_EXP = os.path.join(DRIVE_ROOT, "exp01_3di")
WORK_EXP = os.path.join(WORK_ROOT, "exp01_3di")

sys.path.insert(0, os.path.join(DRIVE_EXP, "src"))
import build_features as bf  # noqa: E402
import eval_prefilter as ep  # noqa: E402


def run_cmd(cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=True, executable="/bin/bash", text=True, capture_output=True, check=check)


def compile_and_audit() -> str:
    """Compile C99 search binary + ASan/UBSan diff test, run tests & ISA audit."""
    os.makedirs(os.path.join(WORK_EXP, "bin"), exist_ok=True)
    os.makedirs(os.path.join(DRIVE_EXP, "results"), exist_ok=True)

    src_dir = os.path.join(DRIVE_EXP, "src")
    bin_path = os.path.join(WORK_EXP, "bin", "biobit_search")
    test_path = os.path.join(WORK_EXP, "bin", "test_biobit_diff")
    audit_sh = os.path.join(DRIVE_ROOT, "common", "audit_isa.sh")

    print("=== [Step 1] Compiling C99 engine & ASan/UBSan differential test ===", flush=True)
    r1 = run_cmd(
        f"gcc -O3 -march=native -mpopcnt -std=c99 -Wall -Wextra -Werror "
        f"-o {bin_path} {src_dir}/biobit_search.c"
    )
    if r1.stderr:
        print("GCC stderr:", r1.stderr, flush=True)
    run_cmd(f"cp {bin_path} {DRIVE_EXP}/bin/biobit_search")

    run_cmd(
        f"gcc -O2 -march=native -mpopcnt -std=c99 -Wall -Wextra -Werror "
        f"-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer "
        f"-o {test_path} {src_dir}/test_biobit_diff.c"
    )

    r_diff = run_cmd(test_path)
    diff_log = os.path.join(DRIVE_EXP, "results", "diff_test_asan.log")
    with open(diff_log, "w", encoding="utf-8") as f:
        f.write(r_diff.stdout)
        if r_diff.stderr:
            f.write("\nSTDERR:\n" + r_diff.stderr)
    print(r_diff.stdout.strip(), flush=True)

    isa_log = os.path.join(DRIVE_EXP, "results", "isa_audit.log")
    syms = [
        "biobit_score_1x1",
        "biobit_score_2x2",
        "biobit_score_4x2",
        "biobit_score_general",
        "biobit_search_all_vs_all",
    ]
    isa_outputs = []
    for sym in syms:
        r_isa = run_cmd(f"bash {audit_sh} {bin_path} {sym}")
        isa_outputs.append(r_isa.stdout)
        print(f"[ISA PASS] {sym}", flush=True)
    with open(isa_log, "w", encoding="utf-8") as f:
        f.write("\n".join(isa_outputs))

    return bin_path


def parse_time_v(log_path: str) -> Tuple[float, float]:
    txt = open(log_path, "r", encoding="utf-8", errors="ignore").read()
    m_wall = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*([0-9:.]+)", txt)
    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*([0-9]+)", txt)
    if not m_wall or not m_rss:
        raise RuntimeError(f"Failed parsing time -v output:\n{txt}")
    parts = m_wall.group(1).split(":")
    if len(parts) == 2:
        wall_s = int(parts[0]) * 60 + float(parts[1])
    elif len(parts) == 3:
        wall_s = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    else:
        wall_s = float(parts[0])
    rss_mb = int(m_rss.group(1)) / 1024.0
    return wall_s, rss_mb


def bench_c99_5x(
    bin_path: str, bbin_path: str, out_tsv: str, n_runs: int = 5
) -> Tuple[float, float, float, float]:
    walls, rsss = [], []
    time_log = os.path.join(WORK_EXP, "tmp", "c99_time.log")
    os.makedirs(os.path.dirname(time_log), exist_ok=True)
    for i in range(n_runs):
        run_cmd(f"/usr/bin/time -v -o {time_log} {bin_path} {bbin_path} {out_tsv} 500")
        w, r = parse_time_v(time_log)
        walls.append(w)
        rsss.append(r)
    w_med = float(np.median(walls))
    w_iqr = float(np.percentile(walls, 75) - np.percentile(walls, 25))
    r_med = float(np.median(rsss))
    r_iqr = float(np.percentile(rsss, 75) - np.percentile(rsss, 25))
    return w_med, w_iqr, r_med, r_iqr


def rotate_matrix(Z_raw: np.ndarray, dim: int, center: bool, seed: int = 42) -> np.ndarray:
    Z = Z_raw[:, :dim].copy()
    if center:
        Z -= Z.mean(axis=0, keepdims=True)
    nrm = np.linalg.norm(Z, axis=1, keepdims=True)
    nrm[nrm < 1e-12] = 1.0
    Z /= nrm
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((dim, dim)).astype(np.float32)
    Q, R = np.linalg.qr(G)
    Q *= np.sign(np.diag(R))[None, :]
    return (Z @ Q).astype(np.float32)


def main() -> None:
    bin_path = compile_and_audit()

    aa_fa = os.path.join(WORK_EXP, "data", "scope40_aa.fasta")
    di_fa = os.path.join(WORK_EXP, "data", "scope40_3di.fasta")
    mat3di_path = os.path.join(WORK_EXP, "data", "mat3di.out")
    blosum_path = os.path.join(WORK_EXP, "data", "blosum62.out")
    meta_path = os.path.join(DRIVE_EXP, "data", "scope40_meta.tsv")
    out_csv = os.path.join(DRIVE_EXP, "results", "phase3_ablation.csv")
    if os.path.exists(out_csv):
        os.remove(out_csv)

    # Load metadata ONLY for frozen evaluation (NEVER passed into feature extraction!)
    meta = ep.load_metadata(meta_path)
    valid_domains = set(meta.keys())

    print("=== [Step 2] Unsupervised feature extraction & SVD basis ===", flush=True)
    t0 = time.time()
    ids_aa, seqs_aa = bf.read_fasta(aa_fa)
    ids_di, seqs_di = bf.read_fasta(di_fa)
    assert ids_aa == ids_di
    aa_idx = [bf.seq_to_indices(s) for s in seqs_aa]
    di_idx = [bf.seq_to_indices(s) for s in seqs_di]

    v1_aa = bf.build_view1_aa(aa_idx)
    v2_3di = bf.build_view2_3di(di_idx)
    v3_joint = bf.build_view3_joint(aa_idx, di_idx)
    feat_v0_multi = sparse.hstack([v1_aa * 0.35, v2_3di * 1.00, v3_joint * 0.55], format="csr")

    mat_di, bg_di = bf.load_sub_matrix(mat3di_path)
    mat_aa, bg_aa = bf.load_sub_matrix(blosum_path)
    e_di = bf.psd_kernel_embedding(mat_di)
    e_aa = bf.psd_kernel_embedding(mat_aa)
    psd_dense = bf.build_psd_kernel_views(aa_idx, di_idx, e_aa, bg_aa, e_di, bg_di)
    feat_v1_psd = sparse.hstack(
        [v1_aa * 0.35, v2_3di * 1.00, v3_joint * 0.55, sparse.csr_matrix(psd_dense * 0.90)],
        format="csr",
    )
    print(
        f"Features built in {time.time() - t0:.1f}s "
        f"(v0_multi={feat_v0_multi.shape}, v1_psd={feat_v1_psd.shape})",
        flush=True,
    )

    # Compute TruncatedSVD bases once per feature family (strictly unsupervised!)
    bases: Dict[str, np.ndarray] = {}
    for name, fmat, max_d in [
        ("v0_aa", v1_aa, 512),
        ("v0_3di", v2_3di, 512),
        ("v0_multi", feat_v0_multi, 512),
        ("v1_psd", feat_v1_psd, 1024),
    ]:
        ts = time.time()
        svd = TruncatedSVD(n_components=max_d, n_iter=7, random_state=42)
        bases[name] = svd.fit_transform(fmat).astype(np.float32)
        print(f"SVD({max_d}) for {name} done in {time.time() - ts:.1f}s", flush=True)

    # Helper to evaluate one config (C99 5x + optional FP32 upper bound)
    first_write = True
    work_bbin = os.path.join(WORK_EXP, "tmp", "cur.bbin")
    work_tsv = os.path.join(WORK_EXP, "tmp", "cur_top500.tsv")
    fp32_tsv = os.path.join(WORK_EXP, "tmp", "cur_fp32_top500.tsv")

    def run_config(
        method: str,
        base_name: str,
        budget_bytes: int,
        q_bits: int,
        db_bits: int,
        use_hub: bool,
        eval_fp32: bool = False,
        fp32_method: str = "",
    ) -> None:
        nonlocal first_write
        dim = (budget_bytes * 8) // db_bits
        Z = rotate_matrix(bases[base_name], dim=dim, center=use_hub, seed=42)
        q_int, q_planes = bf.quantize_to_planes(Z, q_bits)
        if db_bits == q_bits:
            db_int, db_planes = q_int, q_planes
        else:
            db_int, db_planes = bf.quantize_to_planes(Z, db_bits)
        db_bias = bf.compute_csls_bias_int(q_int, db_int, k_hub=20, alpha=0.5) if use_hub else None

        bf.write_bbin(work_bbin, ids_aa, dim, q_bits, db_bits, q_planes, db_planes, db_bias)
        w_med, w_iqr, r_med, r_iqr = bench_c99_5x(bin_path, work_bbin, work_tsv, n_runs=5)

        cands = ep.load_candidates(work_tsv, valid_domains=valid_domains, max_k=500)
        rows = ep.evaluate_predictions(meta, cands, rare_sf_max_size=5)
        ep.write_results_csv(
            out_csv,
            rows,
            method=method,
            wall_median_s=w_med,
            wall_iqr_s=w_iqr,
            max_rss_mb_median=r_med,
            max_rss_mb_iqr=r_iqr,
            append=not first_write,
        )
        first_write = False
        sf_row = [r for r in rows if r["subset"] == "all" and r["level"] == "Superfamily (remote)"][0]
        rare_row = [r for r in rows if r["subset"] == "rare_sf_le5" and r["level"] == "Superfamily (remote)"][0]
        print(
            f"[C99] {method:<24} D={dim:<4} {q_bits}x{db_bits}b | "
            f"wall={w_med:6.2f}s (IQR {w_iqr:.2f}) RSS={r_med:5.2f}MB | "
            f"SF R@500={sf_row['recall_at_500']:.4f} 1stFP={sf_row['sens_at_1st_fp']:.4f} | "
            f"Rare R@500={rare_row['recall_at_500']:.4f} 1stFP={rare_row['sens_at_1st_fp']:.4f}",
            flush=True,
        )

        if eval_fp32:
            bf.export_fp32_upper_bound(Z, ids_aa, fp32_tsv, topk=500, use_csls=use_hub, k_hub=20, alpha=0.5)
            cands_fp = ep.load_candidates(fp32_tsv, valid_domains=valid_domains, max_k=500)
            rows_fp = ep.evaluate_predictions(meta, cands_fp, rare_sf_max_size=5)
            ep.write_results_csv(
                out_csv,
                rows_fp,
                method=fp32_method,
                append=True,
            )
            sf_fp = [r for r in rows_fp if r["subset"] == "all" and r["level"] == "Superfamily (remote)"][0]
            rare_fp = [r for r in rows_fp if r["subset"] == "rare_sf_le5" and r["level"] == "Superfamily (remote)"][0]
            print(
                f"[FP32] {fp32_method:<23} D={dim:<4}       | "
                f"(diagnostic upper bound)       | "
                f"SF R@500={sf_fp['recall_at_500']:.4f} 1stFP={sf_fp['sens_at_1st_fp']:.4f} | "
                f"Rare R@500={rare_fp['recall_at_500']:.4f} 1stFP={rare_fp['sens_at_1st_fp']:.4f}",
                flush=True,
            )

    print("\n=== [v0] Multi-view discrete features + IDF + 2-bit ===", flush=True)
    for base_name in ("v0_aa", "v0_3di", "v0_multi"):
        for b in (64, 128):
            d = (b * 8) // 2
            run_config(
                method=f"{base_name}_{b}B_2bit",
                base_name=base_name,
                budget_bytes=b,
                q_bits=2,
                db_bits=2,
                use_hub=False,
                eval_fp32=True,
                fp32_method=f"{base_name}_fp32_D{d}",
            )

    print("\n=== [v1] Non-orthogonal PSD substitution kernel encoding ===", flush=True)
    for b in (64, 128):
        d = (b * 8) // 2
        run_config(
            method=f"v1_psd_{b}B_2bit",
            base_name="v1_psd",
            budget_bytes=b,
            q_bits=2,
            db_bits=2,
            use_hub=False,
            eval_fp32=True,
            fp32_method=f"v1_psd_fp32_D{d}",
        )

    print("\n=== [v2] Unsupervised Hubness calibration (centering + CSLS bias) ===", flush=True)
    for b in (64, 128):
        d = (b * 8) // 2
        run_config(
            method=f"v2_hub_{b}B_2bit",
            base_name="v1_psd",
            budget_bytes=b,
            q_bits=2,
            db_bits=2,
            use_hub=True,
            eval_fp32=True,
            fp32_method=f"v2_hub_fp32_D{d}",
        )

    print("\n=== [v3] Fixed-byte budget bit-width inflection ablation ===", flush=True)
    for b in (64, 128):
        run_config(f"v3_{b}B_1bit", "v1_psd", b, q_bits=1, db_bits=1, use_hub=True)
        run_config(f"v3_{b}B_2bit_sym", "v1_psd", b, q_bits=2, db_bits=2, use_hub=True)
        run_config(f"v3_{b}B_2bit_asym4x2", "v1_psd", b, q_bits=4, db_bits=2, use_hub=True)
        run_config(f"v3_{b}B_4bit_sym", "v1_psd", b, q_bits=4, db_bits=4, use_hub=True)

    print(f"\nALL PHASE 3 ABLATIONS COMPLETE! Saved -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
