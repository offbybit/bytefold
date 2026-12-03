#!/usr/bin/env python3
"""
Phase 4 Comprehensive Audit, End-to-End Stage-2 Relay, Streaming RSS Stress Test,
and 4D Error Attribution for biobit/exp01_3di.

Runs on Colab pure-CPU instance:
  1. Re-compile streaming biobit_search & re-audit ISA (isa_audit_phase4.log).
  2. Audit A: O(N) Anchor-CSLS (M=512, 1024, 2048) vs O(N^2) Full CSLS (64B & 128B 4x2).
  3. Audit B: Strict 50/50 Fold-disjoint Inductive Generalization (64B & 128B 4x2).
  4. Task 2: v3_128B_2bit_asym4x2 View Ablation (Pure AA PSD, Pure 3Di PSD, Multi-view).
  5. Task 4: Streaming mode 5x /usr/bin/time -v Max RSS & wall-clock stress test.
  6. Task 5: 4D Error Attribution + Top-50 FN / Top-50 1st-FP export.
  7. Task 3: End-to-End Stage-1 + Foldseek Stage-2 (`structurealign`, --threads 1) relay.
"""

import csv
import os
import re
import struct
import subprocess
import sys
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

DRIVE_ROOT = os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/biobit")
WORK_ROOT = os.environ.get("WORK_ROOT", "/content/work/biobit")
DRIVE_EXP = os.path.join(DRIVE_ROOT, "exp01_3di")
WORK_EXP = os.path.join(WORK_ROOT, "exp01_3di")

sys.path.insert(0, os.path.join(DRIVE_EXP, "src"))
import build_features as bf  # noqa: E402
import eval_prefilter as ep  # noqa: E402

FS = os.path.join(WORK_EXP, "bin", "foldseek_bin")
DB = os.path.join(WORK_EXP, "db", "scope40")


def run_cmd(cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=True, executable="/bin/bash", text=True, capture_output=True, check=check)


def parse_time_v(log_path: str) -> Tuple[float, float]:
    txt = open(log_path, "r", encoding="utf-8", errors="ignore").read()
    m_wall = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*([0-9:.]+)", txt)
    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*([0-9]+)", txt)
    if not m_wall or not m_rss:
        raise RuntimeError(f"Failed parsing time -v:\n{txt}")
    parts = m_wall.group(1).split(":")
    if len(parts) == 2:
        wall_s = int(parts[0]) * 60 + float(parts[1])
    elif len(parts) == 3:
        wall_s = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    else:
        wall_s = float(parts[0])
    return wall_s, int(m_rss.group(1)) / 1024.0


def rotate_with_seed(Z: np.ndarray, seed: int = 42) -> np.ndarray:
    dim = Z.shape[1]
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((dim, dim)).astype(np.float32)
    Q, R = np.linalg.qr(G)
    Q *= np.sign(np.diag(R))[None, :]
    return (Z @ Q).astype(np.float32)


def compute_anchor_csls_bias_int(
    q_int: np.ndarray,
    db_int: np.ndarray,
    anchor_idx: np.ndarray,
    k_eff: int = 10,
    alpha: float = 0.5,
) -> np.ndarray:
    """Strictly O(N * M * D) Anchor-CSLS bias in quantized integer score space."""
    qf = q_int[anchor_idx].astype(np.float32)  # (M, D)
    df = db_int.astype(np.float32)             # (N, D)
    M = qf.shape[0]
    N = df.shape[0]
    anchor_pos = {int(idx): pos for pos, idx in enumerate(anchor_idx)}
    bias = np.zeros(N, dtype=np.int32)
    chunk = 2048
    k_use = min(k_eff, M - 1)
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        sims = qf @ df[start:end].T  # (M, chunk)
        for j in range(start, end):
            if j in anchor_pos:
                sims[anchor_pos[j], j - start] = -1e30
        topk_vals = np.partition(sims, M - k_use, axis=0)[M - k_use :, :]
        bias[start:end] = np.rint(alpha * topk_vals.mean(axis=0)).astype(np.int32)
    return bias


def compute_inductive_anchor_bias_int(
    fit_anchors_q_int: np.ndarray,
    test_db_int: np.ndarray,
    k_eff: int = 10,
    alpha: float = 0.5,
) -> np.ndarray:
    """Inductive O(N_test * M * D) Anchor-CSLS using frozen Fit anchors (no self-overlap)."""
    qf = fit_anchors_q_int.astype(np.float32)
    df = test_db_int.astype(np.float32)
    M = qf.shape[0]
    N = df.shape[0]
    k_use = min(k_eff, M)
    bias = np.zeros(N, dtype=np.int32)
    chunk = 2048
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        sims = qf @ df[start:end].T
        topk_vals = np.partition(sims, M - k_use, axis=0)[M - k_use :, :]
        bias[start:end] = np.rint(alpha * topk_vals.mean(axis=0)).astype(np.int32)
    return bias


def tfidf_fit_transform(
    rows: List[int], cols: List[int], n_items: int, n_cols: int, fit_mask: np.ndarray
) -> sparse.csr_matrix:
    """Fit IDF strictly on fit_mask rows, then transform all rows with L2 norm."""
    data = np.ones(len(rows), dtype=np.float32)
    mat = sparse.csr_matrix((data, (rows, cols)), shape=(n_items, n_cols), dtype=np.float32)
    mat.sum_duplicates()
    mat.data = 1.0 + np.log(mat.data)
    fit_sub = mat[fit_mask]
    n_fit = int(fit_mask.sum())
    df = np.bincount(fit_sub.indices, minlength=n_cols).astype(np.float32)
    idf = np.log((n_fit + 1.0) / (df + 1.0)) + 1.0
    mat = mat @ sparse.diags(idf, format="csr")
    norms = np.sqrt(np.asarray(mat.power(2).sum(axis=1)).ravel())
    norms[norms < 1e-12] = 1.0
    return (sparse.diags(1.0 / norms, format="csr") @ mat).tocsr()


def build_raw_view_triplets(aa_idx_list, di_idx_list):
    """Return raw (rows, cols, n_cols) for View 1, View 2, View 3 so IDF can be fit on any subset."""
    n_items = len(aa_idx_list)
    H3 = 4096

    # View 1 AA
    r1, c1 = [], []
    for i, s in enumerate(aa_idx_list):
        L = len(s)
        if L >= 2:
            a, b = s[:-1], s[1:]
            m = (a >= 0) & (b >= 0)
            c = a[m].astype(np.int32) * 20 + b[m].astype(np.int32)
            r1.extend([i] * len(c)); c1.extend(c.tolist())
        if L >= 3:
            a, b = s[:-2], s[2:]
            m = (a >= 0) & (b >= 0)
            c = 400 + a[m].astype(np.int32) * 20 + b[m].astype(np.int32)
            r1.extend([i] * len(c)); c1.extend(c.tolist())
        if L >= 4:
            a, b, c3, d = s[:-3], s[1:-2], s[2:-1], s[3:]
            m1 = (a >= 0) & (b >= 0) & (d >= 0)
            k1 = a[m1].astype(np.uint64) * 400 + b[m1].astype(np.uint64) * 20 + d[m1].astype(np.uint64)
            h1 = (800 + ((k1 * np.uint64(2654435761)) & np.uint64(H3 - 1))).astype(np.int32)
            r1.extend([i] * len(h1)); c1.extend(h1.tolist())
            m2 = (a >= 0) & (c3 >= 0) & (d >= 0)
            k2 = a[m2].astype(np.uint64) * 400 + c3[m2].astype(np.uint64) * 20 + d[m2].astype(np.uint64)
            h2 = (800 + H3 + ((k2 * np.uint64(2246822519)) & np.uint64(H3 - 1))).astype(np.int32)
            r1.extend([i] * len(h2)); c1.extend(h2.tolist())
    nc1 = 800 + 2 * H3

    # View 2 3Di
    off_rot, off_2m = 0, 3 * 64
    off_3m = off_2m + 3 * 400
    off_sp1 = off_3m + 8000
    off_sp2 = off_sp1 + H3
    nc2 = off_sp2 + H3
    r2, c2 = [], []
    for i, s in enumerate(di_idx_list):
        L = len(s)
        for lag_idx, lag in enumerate((1, 2, 3)):
            if L > lag:
                a, b = s[:-lag], s[lag:]
                m = (a >= 0) & (b >= 0)
                av, bv = a[m].astype(np.int32), b[m].astype(np.int32)
                rot_a = ((av << lag) | (av >> (5 - lag))) & 31
                bound = (rot_a ^ bv) & 63
                c_rot = off_rot + lag_idx * 64 + bound
                r2.extend([i] * len(c_rot)); c2.extend(c_rot.tolist())
                c_2m = off_2m + lag_idx * 400 + (av * 20 + bv)
                r2.extend([i] * len(c_2m)); c2.extend(c_2m.tolist())
        if L >= 3:
            a, b, c3 = s[:-2], s[1:-1], s[2:]
            m = (a >= 0) & (b >= 0) & (c3 >= 0)
            c = off_3m + a[m].astype(np.int32) * 400 + b[m].astype(np.int32) * 20 + c3[m].astype(np.int32)
            r2.extend([i] * len(c)); c2.extend(c.tolist())
        if L >= 4:
            a, b, c3, d = s[:-3], s[1:-2], s[2:-1], s[3:]
            m1 = (a >= 0) & (b >= 0) & (d >= 0)
            k1 = a[m1].astype(np.uint64) * 400 + b[m1].astype(np.uint64) * 20 + d[m1].astype(np.uint64)
            h1 = (off_sp1 + ((k1 * np.uint64(2654435761)) & np.uint64(H3 - 1))).astype(np.int32)
            r2.extend([i] * len(h1)); c2.extend(h1.tolist())
            m2 = (a >= 0) & (c3 >= 0) & (d >= 0)
            k2 = a[m2].astype(np.uint64) * 400 + c3[m2].astype(np.uint64) * 20 + d[m2].astype(np.uint64)
            h2 = (off_sp2 + ((k2 * np.uint64(2246822519)) & np.uint64(H3 - 1))).astype(np.int32)
            r2.extend([i] * len(h2)); c2.extend(h2.tolist())

    # View 3 Joint
    nc3 = 400 + H3
    r3, c3 = [], []
    for i, (sa, sd) in enumerate(zip(aa_idx_list, di_idx_list)):
        L = min(len(sa), len(sd))
        if L >= 1:
            a, d = sa[:L], sd[:L]
            m = (a >= 0) & (d >= 0)
            c = a[m].astype(np.int32) * 20 + d[m].astype(np.int32)
            r3.extend([i] * len(c)); c3.extend(c.tolist())
        if L >= 2:
            a0, d0, d1 = sa[: L - 1], sd[: L - 1], sd[1:L]
            m = (a0 >= 0) & (d0 >= 0) & (d1 >= 0)
            k = a0[m].astype(np.uint64) * 400 + d0[m].astype(np.uint64) * 20 + d1[m].astype(np.uint64)
            h = (400 + ((k * np.uint64(2654435761)) & np.uint64(H3 - 1))).astype(np.int32)
            r3.extend([i] * len(h)); c3.extend(h.tolist())

    return (r1, c1, nc1), (r2, c2, nc2), (r3, c3, nc3)


def build_psd_single_view(
    idx_list: List[np.ndarray], emb: np.ndarray, bg: np.ndarray, lags: Tuple[int, ...]
) -> np.ndarray:
    """Build pure AA-PSD or pure 3Di-PSD dense feature block."""
    N = len(idx_list)
    r = emb.shape[1]
    w = (1.0 / np.sqrt(np.maximum(bg, 1e-4))).astype(np.float32)
    ew = emb * w[:, None]
    u = np.zeros((N, r), dtype=np.float32)
    lag_mats = [np.zeros((N, r * r), dtype=np.float32) for _ in lags]
    for i, s in enumerate(idx_list):
        m = s >= 0
        if np.any(m):
            E = ew[s[m]]
            u[i] = E.mean(axis=0)
            L = len(E)
            for li, lag in enumerate(lags):
                if L > lag:
                    lag_mats[li][i] = ((E[:-lag].T @ E[lag:]) / float(L - lag)).ravel()

    def nb(X, wt):
        X = np.sign(X) * np.sqrt(np.abs(X) + 1e-12)
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        nrm[nrm < 1e-12] = 1.0
        return (X / nrm) * wt

    blks = [nb(u, 0.5)] + [nb(lm, 0.7) for lm in lag_mats]
    dense = np.hstack(blks).astype(np.float32)
    nrm = np.linalg.norm(dense, axis=1, keepdims=True)
    nrm[nrm < 1e-12] = 1.0
    return dense / nrm


def top500_tsv_to_foldseek_prefdb(tsv_path: str, lookup_path: str, out_prefix: str) -> None:
    """Convert biobit Top-500 TSV (query_id, target_id, score) to native Foldseek prefDB (dbtype=7)."""
    id_to_key: Dict[str, int] = {}
    with open(lookup_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                id_to_key[parts[1]] = int(parts[0])
    n_keys = len(id_to_key)
    by_q: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    with open(tsv_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qk = id_to_key.get(parts[0])
            tk = id_to_key.get(parts[1])
            if qk is None or tk is None:
                continue
            by_q[qk].append((tk, int(parts[2])))

    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    with open(out_prefix, "wb") as fdata, open(out_prefix + ".index", "w", encoding="utf-8") as fidx:
        offset = 0
        for qk in range(n_keys):
            lines = [f"{tk}\t{sc}\t0\n" for tk, sc in by_q.get(qk, [])]
            blob = "".join(lines).encode("ascii") + b"\x00"
            fdata.write(blob)
            fidx.write(f"{qk}\t{offset}\t{len(blob)}\n")
            offset += len(blob)
    with open(out_prefix + ".dbtype", "wb") as ftype:
        ftype.write(struct.pack("<i", 7))


def run_foldseek_stage2(pref_db: str, tag: str) -> Tuple[float, float, str]:
    """Run native Foldseek Stage-2 `structurealign` (--threads 1) with exact search params."""
    aln_db = os.path.join(WORK_EXP, "bench", f"stage2_{tag}_aln")
    aln_tsv = os.path.join(WORK_EXP, "bench", f"stage2_{tag}_aln.tsv")
    time_log = os.path.join(WORK_EXP, "bench", f"stage2_{tag}_time.log")
    run_cmd(f"rm -f {aln_db}* {aln_tsv} {time_log}")
    cmd = (
        f"/usr/bin/time -v -o {time_log} {FS} structurealign {DB} {DB} {pref_db} {aln_db} "
        f"--tmscore-threshold 0 --tmscore-threshold-mode 0 --lddt-threshold 0 "
        f"--sort-by-structure-bits 1 --alignment-type 2 --exact-tmscore 0 "
        f"-a 0 --alignment-mode 3 --alignment-output-mode 0 --wrapped-scoring 0 "
        f"-e 10 --min-seq-id 0 --min-aln-len 0 --seq-id-mode 0 --alt-ali 0 "
        f"-c 0 --cov-mode 0 --max-seq-len 65535 "
        f"--comp-bias-corr 1 --comp-bias-corr-scale 0.5 "
        f"--max-rejected 2147483647 --max-accept 2147483647 "
        f"--add-self-matches 0 --db-load-mode 0 "
        f"--pca substitution:1.100,context:1.400 --pcb substitution:4.100,context:5.800 "
        f"--score-bias 0 --realign 0 --gap-open aa:10,nucl:10 --gap-extend aa:1,nucl:1 "
        f"--zdrop 40 --threads 1 --compressed 0 -v 1"
    )
    run_cmd(cmd)
    wall_s, rss_mb = parse_time_v(time_log)
    run_cmd(
        f"{FS} convertalis {DB} {DB} {aln_db} {aln_tsv} "
        f"--format-output query,target,bits,evalue --threads 1 -v 0"
    )
    return wall_s, rss_mb, aln_tsv


def eval_to_dict(meta: Dict, tsv_path: str, max_k: int = 500) -> Dict[Tuple[str, str], Dict]:
    cands = ep.load_candidates(tsv_path, valid_domains=set(meta.keys()), max_k=max_k)
    rows = ep.evaluate_predictions(meta, cands, rare_sf_max_size=5)
    return {(str(r["subset"]), str(r["level"])): r for r in rows}


def main() -> None:
    os.makedirs(os.path.join(WORK_EXP, "tmp"), exist_ok=True)
    os.makedirs(os.path.join(WORK_EXP, "bench"), exist_ok=True)
    os.makedirs(os.path.join(DRIVE_EXP, "results"), exist_ok=True)

    # ------------------------------------------------------------------
    # 0. Re-compile streaming biobit_search & re-audit ISA
    # ------------------------------------------------------------------
    print("=== [0] Compiling streaming biobit_search & re-auditing ISA ===", flush=True)
    bin_path = os.path.join(WORK_EXP, "bin", "biobit_search")
    src_dir = os.path.join(DRIVE_EXP, "src")
    audit_sh = os.path.join(DRIVE_ROOT, "common", "audit_isa.sh")
    run_cmd(
        f"gcc -O3 -march=native -mpopcnt -std=c99 -Wall -Wextra -Werror "
        f"-o {bin_path} {src_dir}/biobit_search.c"
    )
    run_cmd(f"cp {bin_path} {DRIVE_EXP}/bin/biobit_search")

    isa_logs = []
    for sym in [
        "biobit_score_1x1",
        "biobit_score_2x2",
        "biobit_score_4x2",
        "biobit_score_general",
        "biobit_search_one_query",
        "biobit_search_all_vs_all",
    ]:
        r = run_cmd(f"bash {audit_sh} {bin_path} {sym}")
        isa_logs.append(r.stdout)
        print(f"[ISA PASS] {sym}", flush=True)
    with open(os.path.join(DRIVE_EXP, "results", "isa_audit_phase4.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(isa_logs))

    # Load sequences & metadata (meta ONLY for evaluation + Fold-split partitioning!)
    aa_fa = os.path.join(WORK_EXP, "data", "scope40_aa.fasta")
    di_fa = os.path.join(WORK_EXP, "data", "scope40_3di.fasta")
    mat3di_path = os.path.join(WORK_EXP, "data", "mat3di.out")
    blosum_path = os.path.join(WORK_EXP, "data", "blosum62.out")
    meta_path = os.path.join(DRIVE_EXP, "data", "scope40_meta.tsv")

    ids, seqs_aa = bf.read_fasta(aa_fa)
    ids_di, seqs_di = bf.read_fasta(di_fa)
    assert ids == ids_di
    N = len(ids)
    meta = ep.load_metadata(meta_path)

    aa_idx = [bf.seq_to_indices(s) for s in seqs_aa]
    di_idx = [bf.seq_to_indices(s) for s in seqs_di]
    mat_di, bg_di = bf.load_sub_matrix(mat3di_path)
    mat_aa, bg_aa = bf.load_sub_matrix(blosum_path)
    e_di = bf.psd_kernel_embedding(mat_di)
    e_aa = bf.psd_kernel_embedding(mat_aa)

    print("=== [Prep] Building full-corpus unsupervised v1_psd features & SVD(512) ===", flush=True)
    t0 = time.time()
    trip1, trip2, trip3 = build_raw_view_triplets(aa_idx, di_idx)
    all_mask = np.ones(N, dtype=bool)
    v1_aa_full = tfidf_fit_transform(trip1[0], trip1[1], N, trip1[2], all_mask)
    v2_3di_full = tfidf_fit_transform(trip2[0], trip2[1], N, trip2[2], all_mask)
    v3_j_full = tfidf_fit_transform(trip3[0], trip3[1], N, trip3[2], all_mask)
    psd_full = bf.build_psd_kernel_views(aa_idx, di_idx, e_aa, bg_aa, e_di, bg_di)
    feat_full = sparse.hstack(
        [v1_aa_full * 0.35, v2_3di_full * 1.00, v3_j_full * 0.55, sparse.csr_matrix(psd_full * 0.90)],
        format="csr",
    )
    svd_full = TruncatedSVD(n_components=512, n_iter=7, random_state=42)
    Z_full_512 = svd_full.fit_transform(feat_full).astype(np.float32)
    print(f"Full SVD(512) done in {time.time() - t0:.1f}s", flush=True)

    # Save audit summary CSV
    audit_csv = os.path.join(DRIVE_EXP, "results", "phase4_audits.csv")
    audit_rows: List[Dict] = []

    def record_audit(section: str, name: str, m: Dict, extra: Dict) -> None:
        fam = m[("all", "Family")]
        sf = m[("all", "Superfamily (remote)")]
        fd = m[("all", "Fold")]
        rsf = m[("rare_sf_le5", "Superfamily (remote)")]
        row = {
            "section": section,
            "method": name,
            "fam_r500": f"{fam['recall_at_500']:.4f}",
            "fam_1fp": f"{fam['sens_at_1st_fp']:.4f}",
            "sf_r100": f"{sf['recall_at_100']:.4f}",
            "sf_r500": f"{sf['recall_at_500']:.4f}",
            "sf_1fp": f"{sf['sens_at_1st_fp']:.4f}",
            "fold_r500": f"{fd['recall_at_500']:.4f}",
            "fold_1fp": f"{fd['sens_at_1st_fp']:.4f}",
            "rare_sf_r500": f"{rsf['recall_at_500']:.4f}",
            "rare_sf_1fp": f"{rsf['sens_at_1st_fp']:.4f}",
            "prep_s": extra.get("prep_s", ""),
            "wall_s": extra.get("wall_s", ""),
            "wall_iqr_s": extra.get("wall_iqr_s", ""),
            "rss_mb": extra.get("rss_mb", ""),
            "rss_iqr_mb": extra.get("rss_iqr_mb", ""),
        }
        audit_rows.append(row)
        print(
            f"[{section}] {name:<32} | SF R@500={row['sf_r500']} 1stFP={row['sf_1fp']} | "
            f"Fold R@500={row['fold_r500']} | Rare R@500={row['rare_sf_r500']} 1stFP={row['rare_sf_1fp']} | "
            f"prep={row['prep_s']} wall={row['wall_s']} rss={row['rss_mb']}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 1. Audit A: O(N) Anchor-CSLS (M=512, 1024, 2048) vs O(N^2) Full CSLS
    # ------------------------------------------------------------------
    print("\n=== [Task 1A] Audit A: O(N) Anchor-CSLS vs O(N^2) Full CSLS ===", flush=True)
    saved_bbins = {}
    saved_tsvs = {}
    for budget in (64, 128):
        dim = (budget * 8) // 2
        Z = Z_full_512[:, :dim].copy()
        Z -= Z.mean(axis=0, keepdims=True)
        Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        Z_rot = rotate_with_seed(Z, seed=42)
        q_int, q_planes = bf.quantize_to_planes(Z_rot, 4)
        db_int, db_planes = bf.quantize_to_planes(Z_rot, 2)

        # Full O(N^2) CSLS
        t_b = time.time()
        bias_full = bf.compute_csls_bias_int(q_int, db_int, k_hub=20, alpha=0.5)
        prep_full = time.time() - t_b
        bbin_full = os.path.join(WORK_EXP, "tmp", f"v3_{budget}B_4x2_full.bbin")
        tsv_full = os.path.join(WORK_EXP, "tmp", f"v3_{budget}B_4x2_full.tsv")
        bf.write_bbin(bbin_full, ids, dim, 4, 2, q_planes, db_planes, bias_full)
        run_cmd(f"{bin_path} {bbin_full} {tsv_full} 500 --stream")
        m_full = eval_to_dict(meta, tsv_full)
        record_audit("audit_a_csls", f"v3_{budget}B_4x2_full_csls", m_full, {"prep_s": f"{prep_full:.2f}"})
        saved_bbins[(budget, "full")] = bbin_full
        saved_tsvs[(budget, "full")] = tsv_full

        # Also save 2bit_sym for streaming stress test
        q2_int, q2_planes = db_int, db_planes
        bias_2s = bf.compute_csls_bias_int(q2_int, db_int, k_hub=20, alpha=0.5)
        bbin_2s = os.path.join(WORK_EXP, "tmp", f"v3_{budget}B_2x2_full.bbin")
        bf.write_bbin(bbin_2s, ids, dim, 2, 2, q2_planes, db_planes, bias_2s)
        saved_bbins[(budget, "2bit_sym")] = bbin_2s

        # Anchor-CSLS M in {512, 1024, 2048}
        rng_a = np.random.default_rng(42)
        perm_all = rng_a.permutation(N)
        for M in (512, 1024, 2048):
            anchors = perm_all[:M]
            t_a = time.time()
            bias_a = compute_anchor_csls_bias_int(q_int, db_int, anchors, k_eff=10, alpha=0.5)
            prep_a = time.time() - t_a
            bbin_a = os.path.join(WORK_EXP, "tmp", f"v3_{budget}B_4x2_anchor{M}.bbin")
            tsv_a = os.path.join(WORK_EXP, "tmp", f"v3_{budget}B_4x2_anchor{M}.tsv")
            bf.write_bbin(bbin_a, ids, dim, 4, 2, q_planes, db_planes, bias_a)
            run_cmd(f"{bin_path} {bbin_a} {tsv_a} 500 --stream")
            m_a = eval_to_dict(meta, tsv_a)
            record_audit("audit_a_csls", f"v3_{budget}B_4x2_anchor_M{M}", m_a, {"prep_s": f"{prep_a:.2f}"})
            if M == 1024:
                saved_tsvs[(budget, "anchor1024")] = tsv_a

    # ------------------------------------------------------------------
    # 2. Audit B: Strict 50/50 Fold-Disjoint Inductive Generalization
    # ------------------------------------------------------------------
    print("\n=== [Task 1B] Audit B: 50/50 Fold-Disjoint Inductive Generalization ===", flush=True)
    all_folds = sorted(set(meta[did]["fold"] for did in ids))
    rng_f = np.random.default_rng(42)
    shuffled_folds = list(all_folds)
    rng_f.shuffle(shuffled_folds)
    mid = len(shuffled_folds) // 2
    fit_folds = set(shuffled_folds[:mid])
    test_folds = set(shuffled_folds[mid:])
    assert fit_folds.isdisjoint(test_folds)

    fit_mask = np.array([meta[did]["fold"] in fit_folds for did in ids], dtype=bool)
    test_mask = ~fit_mask
    fit_indices = np.where(fit_mask)[0]
    test_indices = np.where(test_mask)[0]
    test_ids = [ids[i] for i in test_indices]
    test_meta = {did: meta[did] for did in test_ids}
    print(
        f"Fold split: fit_folds={len(fit_folds)} ({len(fit_indices)} domains), "
        f"test_folds={len(test_folds)} ({len(test_indices)} domains), overlap=0",
        flush=True,
    )

    # Fit IDF strictly on fit_mask!
    v1_ind = tfidf_fit_transform(trip1[0], trip1[1], N, trip1[2], fit_mask)
    v2_ind = tfidf_fit_transform(trip2[0], trip2[1], N, trip2[2], fit_mask)
    v3_ind = tfidf_fit_transform(trip3[0], trip3[1], N, trip3[2], fit_mask)
    feat_ind_all = sparse.hstack(
        [v1_ind * 0.35, v2_ind * 1.00, v3_ind * 0.55, sparse.csr_matrix(psd_full * 0.90)],
        format="csr",
    )
    # Fit SVD strictly on fit_mask!
    svd_ind = TruncatedSVD(n_components=512, n_iter=7, random_state=42)
    Z_fit_512 = svd_ind.fit_transform(feat_ind_all[fit_mask]).astype(np.float32)
    Z_test_ind_512 = svd_ind.transform(feat_ind_all[test_mask]).astype(np.float32)

    for budget in (64, 128):
        dim = (budget * 8) // 2
        # Inductive: center using ONLY fit mean, anchors ONLY from fit set!
        mu_fit = Z_fit_512[:, :dim].mean(axis=0, keepdims=True)
        Zf = Z_fit_512[:, :dim] - mu_fit
        Zf /= np.maximum(np.linalg.norm(Zf, axis=1, keepdims=True), 1e-12)
        Zt = Z_test_ind_512[:, :dim] - mu_fit
        Zt /= np.maximum(np.linalg.norm(Zt, axis=1, keepdims=True), 1e-12)

        rng_q = np.random.default_rng(42)
        G = rng_q.standard_normal((dim, dim)).astype(np.float32)
        Q, R = np.linalg.qr(G)
        Q *= np.sign(np.diag(R))[None, :]
        Zf_rot = (Zf @ Q).astype(np.float32)
        Zt_rot = (Zt @ Q).astype(np.float32)

        fit_q_int, _ = bf.quantize_to_planes(Zf_rot, 4)
        test_q_int, test_q_planes = bf.quantize_to_planes(Zt_rot, 4)
        test_db_int, test_db_planes = bf.quantize_to_planes(Zt_rot, 2)

        # Sample M=1024 anchors strictly from Fit set
        anc_fit = np.random.default_rng(42).permutation(len(fit_indices))[:1024]
        bias_ind = compute_inductive_anchor_bias_int(fit_q_int[anc_fit], test_db_int, k_eff=10, alpha=0.5)

        bbin_ind = os.path.join(WORK_EXP, "tmp", f"inductive_{budget}B_4x2.bbin")
        tsv_ind = os.path.join(WORK_EXP, "tmp", f"inductive_{budget}B_4x2.tsv")
        bf.write_bbin(bbin_ind, test_ids, dim, 4, 2, test_q_planes, test_db_planes, bias_ind)
        run_cmd(f"{bin_path} {bbin_ind} {tsv_ind} 500 --stream")
        m_ind = eval_to_dict(test_meta, tsv_ind)
        record_audit("audit_b_inductive", f"test_only_inductive_{budget}B_4x2", m_ind, {})

        # Transductive (Full-corpus fit) evaluated on EXACT SAME test_meta subset for apples-to-apples!
        Zt_trans = Z_full_512[test_mask, :dim].copy()
        Zt_trans -= Z_full_512[:, :dim].mean(axis=0, keepdims=True)
        Zt_trans /= np.maximum(np.linalg.norm(Zt_trans, axis=1, keepdims=True), 1e-12)
        Zt_trans_rot = (Zt_trans @ Q).astype(np.float32)
        tq_tr, tqp_tr = bf.quantize_to_planes(Zt_trans_rot, 4)
        tdb_tr, tdbp_tr = bf.quantize_to_planes(Zt_trans_rot, 2)
        anc_tr = np.random.default_rng(42).permutation(len(test_indices))[:1024]
        bias_tr = compute_anchor_csls_bias_int(tq_tr, tdb_tr, anc_tr, k_eff=10, alpha=0.5)
        bbin_tr = os.path.join(WORK_EXP, "tmp", f"transductive_{budget}B_4x2.bbin")
        tsv_tr = os.path.join(WORK_EXP, "tmp", f"transductive_{budget}B_4x2.tsv")
        bf.write_bbin(bbin_tr, test_ids, dim, 4, 2, tqp_tr, tdbp_tr, bias_tr)
        run_cmd(f"{bin_path} {bbin_tr} {tsv_tr} 500 --stream")
        m_tr = eval_to_dict(test_meta, tsv_tr)
        record_audit("audit_b_inductive", f"test_only_fullfit_{budget}B_4x2", m_tr, {})

    # ------------------------------------------------------------------
    # 3. Task 2: View Ablation under v3_128B_2bit_asym4x2
    # ------------------------------------------------------------------
    print("\n=== [Task 2] v3_128B_2bit_asym4x2 View Ablation (AA PSD vs 3Di PSD vs Multi) ===", flush=True)
    psd_aa_only = build_psd_single_view(aa_idx, e_aa, bg_aa, lags=(1, 2, 3))
    psd_3di_only = build_psd_single_view(di_idx, e_di, bg_di, lags=(1, 2, 3, 4, 5))
    feat_aa_psd = sparse.hstack([v1_aa_full, sparse.csr_matrix(psd_aa_only * 0.90)], format="csr")
    feat_3di_psd = sparse.hstack([v2_3di_full, sparse.csr_matrix(psd_3di_only * 0.90)], format="csr")

    for vname, fmat in [
        ("v3_128B_aa_psd_only", feat_aa_psd),
        ("v3_128B_3di_psd_only", feat_3di_psd),
    ]:
        svd_v = TruncatedSVD(n_components=512, n_iter=7, random_state=42)
        Zv = svd_v.fit_transform(fmat).astype(np.float32)
        Zv -= Zv.mean(axis=0, keepdims=True)
        Zv /= np.maximum(np.linalg.norm(Zv, axis=1, keepdims=True), 1e-12)
        Zv_rot = rotate_with_seed(Zv, seed=42)
        qv_int, qv_p = bf.quantize_to_planes(Zv_rot, 4)
        dv_int, dv_p = bf.quantize_to_planes(Zv_rot, 2)
        bias_v = bf.compute_csls_bias_int(qv_int, dv_int, k_hub=20, alpha=0.5)
        bbin_v = os.path.join(WORK_EXP, "tmp", f"{vname}.bbin")
        tsv_v = os.path.join(WORK_EXP, "tmp", f"{vname}.tsv")
        bf.write_bbin(bbin_v, ids, 512, 4, 2, qv_p, dv_p, bias_v)
        run_cmd(f"{bin_path} {bbin_v} {tsv_v} 500 --stream")
        record_audit("task2_view_ablation", vname, eval_to_dict(meta, tsv_v), {})

    # Reference full multi-view (already computed)
    record_audit("task2_view_ablation", "v3_128B_multiview_full", eval_to_dict(meta, saved_tsvs[(128, "full")]), {})

    # ------------------------------------------------------------------
    # 4. Task 4: Streaming Mode Real Max RSS Stress Test (5x /usr/bin/time -v)
    # ------------------------------------------------------------------
    print("\n=== [Task 4] Streaming Mode Real Max RSS 5x Stress Test ===", flush=True)
    stream_csv = os.path.join(DRIVE_EXP, "results", "streaming_rss_bench.csv")
    with open(stream_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["method", "mode", "wall_median_s", "wall_iqr_s", "max_rss_mb_median", "max_rss_mb_iqr"],
        )
        w.writeheader()
        for label, key in [
            ("v3_64B_2bit_sym", (64, "2bit_sym")),
            ("v3_64B_2bit_asym4x2", (64, "full")),
            ("v3_128B_2bit_sym", (128, "2bit_sym")),
            ("v3_128B_2bit_asym4x2", (128, "full")),
        ]:
            bb = saved_bbins[key]
            out_s = os.path.join(WORK_EXP, "tmp", f"stream_{label}.tsv")
            tlog = os.path.join(WORK_EXP, "tmp", "stream_time.log")
            walls, rsss = [], []
            for _ in range(5):
                run_cmd(f"/usr/bin/time -v -o {tlog} {bin_path} {bb} {out_s} 500 --stream")
                ws, rm = parse_time_v(tlog)
                walls.append(ws); rsss.append(rm)
            wm = float(np.median(walls))
            wi = float(np.percentile(walls, 75) - np.percentile(walls, 25))
            rmed = float(np.median(rsss))
            riqr = float(np.percentile(rsss, 75) - np.percentile(rsss, 25))
            w.writerow(
                {
                    "method": label,
                    "mode": "streaming",
                    "wall_median_s": f"{wm:.4f}",
                    "wall_iqr_s": f"{wi:.4f}",
                    "max_rss_mb_median": f"{rmed:.2f}",
                    "max_rss_mb_iqr": f"{riqr:.2f}",
                }
            )
            print(
                f"[STREAM 5x] {label:<22} | wall={wm:.2f}s (IQR {wi:.2f}s) | Max RSS={rmed:.2f} MB (IQR {riqr:.2f} MB)",
                flush=True,
            )

    # Verify streaming vs batch bit-for-bit identical output on 128B 4x2
    batch_chk = os.path.join(WORK_EXP, "tmp", "batch_check.tsv")
    stream_chk = os.path.join(WORK_EXP, "tmp", "stream_v3_128B_2bit_asym4x2.tsv")
    run_cmd(f"{bin_path} {saved_bbins[(128, 'full')]} {batch_chk} 500")
    r_cmp = run_cmd(f"cmp -s {batch_chk} {stream_chk}", check=False)
    print(f"[STREAM EQUIVALENCE] cmp batch vs stream RC={r_cmp.returncode} (0 = bit-for-bit identical)", flush=True)

    # ------------------------------------------------------------------
    # 5. Task 5: 4D Error Attribution (Top-50 FN & Top-50 1st-FP)
    # ------------------------------------------------------------------
    print("\n=== [Task 5] 4D Error Attribution (v3_128B_2bit_asym4x2) ===", flush=True)
    v3_cands = ep.load_candidates(saved_tsvs[(128, "full")], valid_domains=set(meta.keys()), max_k=500)
    fs_m1_tsv = os.path.join(WORK_EXP, "bench", "foldseek_prefilter_mode1_top500.tsv")
    fs_cands = ep.load_candidates(fs_m1_tsv, valid_domains=set(meta.keys()), max_k=500)

    sf_members: Dict[str, List[str]] = defaultdict(list)
    for did, m in meta.items():
        sf_members[m["superfamily"]].append(did)
    sf_counts = {sf: len(v) for sf, v in sf_members.items()}

    all_fns = []
    all_1fps = []
    for qid, qm in meta.items():
        q_sf, q_fam, q_fold = qm["superfamily"], qm["family"], qm["fold"]
        q_len = int(qm["length"])
        v3_hits = v3_cands.get(qid, [])
        v3_set = set(v3_hits)
        fs_rank = {t: idx for idx, t in enumerate(fs_cands.get(qid, []))}

        # Collect remote SF FNs
        for tid in sf_members[q_sf]:
            if tid == qid or meta[tid]["family"] == q_fam:
                continue
            if tid not in v3_set:
                t_len = int(meta[tid]["length"])
                lr = max(q_len, t_len) / max(1, min(q_len, t_len))
                cov = min(q_len, t_len) / max(1, max(q_len, t_len))
                all_fns.append(
                    {
                        "query": qid,
                        "target": tid,
                        "class": qm["class"],
                        "superfamily": q_sf,
                        "sf_size": sf_counts[q_sf],
                        "q_len": q_len,
                        "t_len": t_len,
                        "len_ratio": lr,
                        "cov_ratio": cov,
                        "fs_mode1_rank": fs_rank.get(tid, -1),
                    }
                )

        # Collect 1st different-Fold FP (only for queries that have remote SF positives)
        has_remote_sf = any(meta[t]["family"] != q_fam for t in sf_members[q_sf])
        if has_remote_sf:
            for r_idx, tid in enumerate(v3_hits):
                if meta[tid]["fold"] != q_fold:
                    t_len = int(meta[tid]["length"])
                    lr = max(q_len, t_len) / max(1, min(q_len, t_len))
                    cov = min(q_len, t_len) / max(1, max(q_len, t_len))
                    all_1fps.append(
                        {
                            "query": qid,
                            "fp_target": tid,
                            "fp_rank": r_idx + 1,
                            "q_class": qm["class"],
                            "t_class": meta[tid]["class"],
                            "q_fold": q_fold,
                            "t_fold": meta[tid]["fold"],
                            "q_sf": q_sf,
                            "sf_size": sf_counts[q_sf],
                            "q_len": q_len,
                            "t_len": t_len,
                            "len_ratio": lr,
                            "cov_ratio": cov,
                        }
                    )
                    break

    # Prioritize Top-50 FNs that Foldseek mode1 caught cleanly (lowest fs_mode1_rank >= 0)
    fns_caught_by_fs = [x for x in all_fns if x["fs_mode1_rank"] >= 0]
    fns_caught_by_fs.sort(key=lambda x: (x["fs_mode1_rank"], -x["len_ratio"]))
    top50_fn = fns_caught_by_fs[:50]
    with open(os.path.join(DRIVE_EXP, "results", "error_top50_fn.tsv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(top50_fn[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(top50_fn)

    # Top-50 stubborn 1st-FP pairs (rank == 1, sorted by same-class / large sf_size)
    all_1fps_sorted = sorted(all_1fps, key=lambda x: (x["fp_rank"], -x["sf_size"], x["query"]))
    top50_fp = all_1fps_sorted[:50]
    with open(os.path.join(DRIVE_EXP, "results", "error_top50_fp.tsv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(top50_fp[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(top50_fp)

    def summarize_4d(name: str, items: List[Dict], cls_key: str) -> str:
        tot = len(items)
        lr_bins = Counter()
        cov_bins = Counter()
        cls_bins = Counter()
        sf_bins = Counter()
        for it in items:
            lr = it["len_ratio"]
            lr_bins["1.0-1.2x" if lr < 1.2 else "1.2-1.5x" if lr < 1.5 else "1.5-2.0x" if lr < 2.0 else ">2.0x"] += 1
            cv = it["cov_ratio"]
            cov_bins["<0.50 (severe trunc)" if cv < 0.5 else "0.50-0.75 (mod)" if cv < 0.75 else ">=0.75 (matched)"] += 1
            cls_bins[it[cls_key]] += 1
            sz = it["sf_size"]
            sf_bins["<=5" if sz <= 5 else "6-20" if sz <= 20 else "21-100" if sz <= 100 else ">100"] += 1
        lines = [f"=== 4D Attribution: {name} (N={tot}) ==="]
        lines.append("  Length ratio: " + ", ".join(f"{k}={v} ({100*v/tot:.1f}%)" for k, v in sorted(lr_bins.items())))
        lines.append("  Coverage    : " + ", ".join(f"{k}={v} ({100*v/tot:.1f}%)" for k, v in sorted(cov_bins.items())))
        lines.append("  SCOP Class  : " + ", ".join(f"{k}={v} ({100*v/tot:.1f}%)" for k, v in cls_bins.most_common()))
        lines.append("  SF Size     : " + ", ".join(f"{k}={v} ({100*v/tot:.1f}%)" for k, v in sorted(sf_bins.items())))
        return "\n".join(lines)

    attr_txt = "\n\n".join(
        [
            summarize_4d("All Remote SF FNs (v3_128B_4x2)", all_fns, "class"),
            summarize_4d("Top-50 FNs caught by Foldseek mode1", top50_fn, "class"),
            summarize_4d("All 1st-FP events (v3_128B_4x2)", all_1fps, "q_class"),
            f"1st-FP same-class rate: {sum(1 for x in all_1fps if x['q_class'] == x['t_class'])}/{len(all_1fps)} "
            f"({100.0 * sum(1 for x in all_1fps if x['q_class'] == x['t_class']) / max(1, len(all_1fps)):.1f}%)",
            f"1st-FP at rank 1: {sum(1 for x in all_1fps if x['fp_rank'] == 1)}/{len(all_1fps)} "
            f"({100.0 * sum(1 for x in all_1fps if x['fp_rank'] == 1) / max(1, len(all_1fps)):.1f}%)",
        ]
    )
    print(attr_txt, flush=True)
    with open(os.path.join(DRIVE_EXP, "results", "error_attribution_4d.txt"), "w", encoding="utf-8") as f:
        f.write(attr_txt + "\n")

    # ------------------------------------------------------------------
    # 6. Task 3: End-to-End Stage-1 + Foldseek Stage-2 (`structurealign`, --threads 1)
    # ------------------------------------------------------------------
    print("\n=== [Task 3] End-to-End Stage-1 + Stage-2 (`foldseek structurealign`, --threads 1) ===", flush=True)
    lookup_path = f"{DB}.lookup"
    biobit_full_pref = os.path.join(WORK_EXP, "bench", "pref_biobit_128B_4x2_full")
    biobit_anc_pref = os.path.join(WORK_EXP, "bench", "pref_biobit_128B_4x2_anchor1024")
    top500_tsv_to_foldseek_prefdb(saved_tsvs[(128, "full")], lookup_path, biobit_full_pref)
    top500_tsv_to_foldseek_prefdb(saved_tsvs[(128, "anchor1024")], lookup_path, biobit_anc_pref)

    for tag, pref_db, s1_wall in [
        ("foldseek_mode1_to_s2", os.path.join(WORK_EXP, "bench", "pref_mode1_run5"), 188.08),
        ("biobit_128B_4x2_full_to_s2", biobit_full_pref, 8.52),
        ("biobit_128B_4x2_anchor1024_to_s2", biobit_anc_pref, 8.52),
    ]:
        print(f"Running Stage-2 structurealign for {tag}...", flush=True)
        s2_wall, s2_rss, aln_tsv = run_foldseek_stage2(pref_db, tag)
        m_s2 = eval_to_dict(meta, aln_tsv, max_k=500)
        record_audit(
            "task3_e2e_stage2",
            tag,
            m_s2,
            {
                "prep_s": f"{s1_wall:.2f}",
                "wall_s": f"{s2_wall:.2f}",
                "wall_iqr_s": f"{s1_wall + s2_wall:.2f}",
                "rss_mb": f"{s2_rss:.2f}",
            },
        )

    # Write phase4_audits.csv
    with open(audit_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)

    print(f"\nALL PHASE 4 AUDITS & STAGE-2 RELAY COMPLETE! Saved -> {audit_csv}", flush=True)


if __name__ == "__main__":
    main()
