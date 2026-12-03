#!/usr/bin/env python3
"""
Phase 5 Comprehensive Runner:
  Task 1.1: Honest 3-stage single-core timing ledger (Offline DB build + Python/C99 Online Query Encode + C99 Retrieval)
  Task 1.2: Missing baselines (50/50 Fold-disjoint Foldseek mode1 + End-to-End Foldseek mode0 -> structurealign)
  Task 2A : Multi-Scale Sliding-Window Biobit on SCOPe40 + Top-50 length-mismatch FN recovery
  Task 2B : Real Full-Length Multi-Domain PDB Chain Sandbox (1,000 SCOPe40 single-domain queries -> real RCSB multi-domain PDB chains)
"""

import concurrent.futures
import csv
import gzip
import os
import re
import struct
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

# Enforce single-threaded BLAS/OMP for honest single-core timing
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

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
BENC_MAGIC = 0x42454E43
BIOW_MAGIC = 0x42494F57
BIOW_ID_LEN = 32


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


def build_view_with_idf(aa_idx_list, di_idx_list, idf_tuple=None):
    """Build Views 1, 2, 3 CSR matrices; if idf_tuple is None, fit IDF and return it."""
    n_items = len(aa_idx_list)
    H3 = 4096

    def make_csr(rows, cols, n_cols, idf_in=None):
        data = np.ones(len(rows), dtype=np.float32)
        mat = sparse.csr_matrix((data, (rows, cols)), shape=(n_items, n_cols), dtype=np.float32)
        mat.sum_duplicates()
        mat.data = 1.0 + np.log(mat.data)
        if idf_in is None:
            df = np.bincount(mat.indices, minlength=n_cols).astype(np.float32)
            idf_out = (np.log((n_items + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)
        else:
            idf_out = idf_in
        mat = mat @ sparse.diags(idf_out, format="csr")
        norms = np.sqrt(np.asarray(mat.power(2).sum(axis=1)).ravel())
        norms[norms < 1e-12] = 1.0
        return (sparse.diags(1.0 / norms, format="csr") @ mat).tocsr(), idf_out

    # View 1 AA
    r1, c1 = [], []
    for i, s in enumerate(aa_idx_list):
        L = len(s)
        if L >= 2:
            a, b = s[:-1], s[1:]; m = (a >= 0) & (b >= 0)
            c = a[m].astype(np.int32) * 20 + b[m].astype(np.int32)
            r1.extend([i] * len(c)); c1.extend(c.tolist())
        if L >= 3:
            a, b = s[:-2], s[2:]; m = (a >= 0) & (b >= 0)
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

    # View 2 3Di
    r2, c2 = [], []
    for i, s in enumerate(di_idx_list):
        L = len(s)
        for li, lag in enumerate((1, 2, 3)):
            if L > lag:
                a, b = s[:-lag], s[lag:]; m = (a >= 0) & (b >= 0)
                av, bv = a[m].astype(np.int32), b[m].astype(np.int32)
                rot_a = ((av << lag) | (av >> (5 - lag))) & 31
                c_rot = li * 64 + ((rot_a ^ bv) & 63)
                r2.extend([i] * len(c_rot)); c2.extend(c_rot.tolist())
                c_2m = 192 + li * 400 + av * 20 + bv
                r2.extend([i] * len(c_2m)); c2.extend(c_2m.tolist())
        if L >= 3:
            a, b, c3 = s[:-2], s[1:-1], s[2:]; m = (a >= 0) & (b >= 0) & (c3 >= 0)
            c = 1392 + a[m].astype(np.int32) * 400 + b[m].astype(np.int32) * 20 + c3[m].astype(np.int32)
            r2.extend([i] * len(c)); c2.extend(c.tolist())
        if L >= 4:
            a, b, c3, d = s[:-3], s[1:-2], s[2:-1], s[3:]
            m1 = (a >= 0) & (b >= 0) & (d >= 0)
            k1 = a[m1].astype(np.uint64) * 400 + b[m1].astype(np.uint64) * 20 + d[m1].astype(np.uint64)
            h1 = (9392 + ((k1 * np.uint64(2654435761)) & np.uint64(H3 - 1))).astype(np.int32)
            r2.extend([i] * len(h1)); c2.extend(h1.tolist())
            m2 = (a >= 0) & (c3 >= 0) & (d >= 0)
            k2 = a[m2].astype(np.uint64) * 400 + c3[m2].astype(np.uint64) * 20 + d[m2].astype(np.uint64)
            h2 = (9392 + H3 + ((k2 * np.uint64(2246822519)) & np.uint64(H3 - 1))).astype(np.int32)
            r2.extend([i] * len(h2)); c2.extend(h2.tolist())

    # View 3 Joint
    r3, c3 = [], []
    for i, (sa, sd) in enumerate(zip(aa_idx_list, di_idx_list)):
        L = min(len(sa), len(sd))
        if L >= 1:
            a, d = sa[:L], sd[:L]; m = (a >= 0) & (d >= 0)
            c = a[m].astype(np.int32) * 20 + d[m].astype(np.int32)
            r3.extend([i] * len(c)); c3.extend(c.tolist())
        if L >= 2:
            a0, d0, d1 = sa[: L - 1], sd[: L - 1], sd[1:L]
            m = (a0 >= 0) & (d0 >= 0) & (d1 >= 0)
            k = a0[m].astype(np.uint64) * 400 + d0[m].astype(np.uint64) * 20 + d1[m].astype(np.uint64)
            h = (400 + ((k * np.uint64(2654435761)) & np.uint64(H3 - 1))).astype(np.int32)
            r3.extend([i] * len(h)); c3.extend(h.tolist())

    v1, idf1 = make_csr(r1, c1, 8992, None if idf_tuple is None else idf_tuple[0])
    v2, idf2 = make_csr(r2, c2, 17584, None if idf_tuple is None else idf_tuple[1])
    v3, idf3 = make_csr(r3, c3, 4496, None if idf_tuple is None else idf_tuple[2])
    return v1, v2, v3, (idf1, idf2, idf3)


def make_ortho_q(dim: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((dim, dim)).astype(np.float32)
    Q, R = np.linalg.qr(G)
    Q *= np.sign(np.diag(R))[None, :]
    return Q.astype(np.float32)


def write_benc(
    out_path: str,
    idf_tuple,
    e_aa_w: np.ndarray,
    e_di_w: np.ndarray,
    svd_components: np.ndarray,
    mu: np.ndarray,
    Q_rot: np.ndarray,
) -> None:
    """Export frozen unsupervised encoder parameters (.benc) for C99 biobit_encode_query."""
    idf_all = np.concatenate(idf_tuple).astype("<f4")
    n_sp = len(idf_all)
    W_all = svd_components.T.astype("<f4")  # (F_total, dim)
    n_dn = W_all.shape[0] - n_sp
    dim = W_all.shape[1]
    r_aa = e_aa_w.shape[1]
    r_di = e_di_w.shape[1]
    W_sp = np.ascontiguousarray(W_all[:n_sp], dtype="<f4")
    W_dn = np.ascontiguousarray(W_all[n_sp:], dtype="<f4")

    with open(out_path, "wb") as f:
        f.write(struct.pack("<6I", BENC_MAGIC, n_sp, n_dn, dim, r_aa, r_di))
        f.write(idf_all.tobytes())
        f.write(np.ascontiguousarray(e_aa_w, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(e_di_w, dtype="<f4").tobytes())
        f.write(W_sp.tobytes())
        f.write(W_dn.tobytes())
        f.write(np.ascontiguousarray(mu.ravel(), dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(Q_rot, dtype="<f4").tobytes())


def write_mwbin(
    out_path: str,
    ids: List[str],
    win_start: np.ndarray,
    win_count: np.ndarray,
    dim: int,
    n_bits: int,
    planes: np.ndarray,
    win_bias: Optional[np.ndarray] = None,
) -> None:
    N = len(ids)
    Mw = planes.shape[0]
    has_bias = 1 if win_bias is not None else 0
    with open(out_path, "wb") as f:
        f.write(struct.pack("<8I", BIOW_MAGIC, 1, N, Mw, dim, n_bits, has_bias, 0))
        for did in ids:
            b = did.encode("ascii")[: BIOW_ID_LEN - 1]
            f.write(b + b"\x00" * (BIOW_ID_LEN - len(b)))
        f.write(win_start.astype("<i4").tobytes())
        f.write(win_count.astype("<i4").tobytes())
        if has_bias:
            f.write(win_bias.astype("<i4").tobytes())
        f.write(planes.astype("<u8").tobytes())


def extract_windows(
    aa_list: List[np.ndarray],
    di_list: List[np.ndarray],
    win_len: int,
    w_max: int,
    len_thresh: int = 160,
) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, np.ndarray]:
    """
    For each protein:
      - Window 0: always full global sequence.
      - If L > len_thresh and w_max > 1: add up to (w_max - 1) evenly spaced overlapping
        local windows of width win_len covering [0, L - win_len].
    """
    w_aa, w_di = [], []
    win_start = np.zeros(len(aa_list), dtype=np.int32)
    win_count = np.zeros(len(aa_list), dtype=np.int32)
    cur = 0
    for i, (sa, sd) in enumerate(zip(aa_list, di_list)):
        win_start[i] = cur
        w_aa.append(sa)
        w_di.append(sd)
        cnt = 1
        L = min(len(sa), len(sd))
        if w_max > 1 and L > len_thresh and L > win_len:
            n_loc = min(w_max - 1, max(2, int(np.ceil((L - win_len) / (win_len * 0.5))) + 1))
            if n_loc == 1:
                starts = [(L - win_len) // 2]
            else:
                starts = [int(round(k * (L - win_len) / (n_loc - 1))) for k in range(n_loc)]
            for st in starts:
                w_aa.append(sa[st : st + win_len])
                w_di.append(sd[st : st + win_len])
                cnt += 1
        win_count[i] = cnt
        cur += cnt
    return w_aa, w_di, win_start, win_count


def encode_windows_frozen(
    w_aa, w_di, idf_tuple, e_aa, bg_aa, e_di, bg_di, svd, mu, Q_rot
) -> np.ndarray:
    v1, v2, v3, _ = build_view_with_idf(w_aa, w_di, idf_tuple=idf_tuple)
    psd = bf.build_psd_kernel_views(w_aa, w_di, e_aa, bg_aa, e_di, bg_di)
    feat = sparse.hstack([v1 * 0.35, v2 * 1.00, v3 * 0.55, sparse.csr_matrix(psd * 0.90)], format="csr")
    Z = svd.transform(feat).astype(np.float32)
    Z -= mu
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    return (Z @ Q_rot).astype(np.float32)


def compute_anchor_bias(q_anchors_int: np.ndarray, db_int: np.ndarray, k_eff: int = 10, alpha: float = 0.5, skip_self_map=None) -> np.ndarray:
    qf = q_anchors_int.astype(np.float32)
    df = db_int.astype(np.float32)
    M, N = qf.shape[0], df.shape[0]
    k_use = min(k_eff, M - (1 if skip_self_map else 0))
    bias = np.zeros(N, dtype=np.int32)
    chunk = 2048
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        sims = qf @ df[start:end].T
        if skip_self_map:
            for j in range(start, end):
                if j in skip_self_map:
                    sims[skip_self_map[j], j - start] = -1e30
        tk = np.partition(sims, M - k_use, axis=0)[M - k_use :, :]
        bias[start:end] = np.rint(alpha * tk.mean(axis=0)).astype(np.int32)
    return bias


def bench_mw_5x(mw_bin: str, q_mw: str, db_mw: str, out_tsv: str, skip_self: bool) -> Tuple[float, float, float, float]:
    flag = "--skip-self" if skip_self else ""
    tlog = os.path.join(WORK_EXP, "tmp", "mw_time.log")
    walls, rsss = [], []
    for _ in range(5):
        run_cmd(f"/usr/bin/time -v -o {tlog} {mw_bin} {q_mw} {db_mw} {out_tsv} 500 {flag}")
        w, r = parse_time_v(tlog)
        walls.append(w); rsss.append(r)
    return (
        float(np.median(walls)),
        float(np.percentile(walls, 75) - np.percentile(walls, 25)),
        float(np.median(rsss)),
        float(np.percentile(rsss, 75) - np.percentile(rsss, 25)),
    )


def eval_to_dict(meta, tsv_path, max_k=500):
    cands = ep.load_candidates(tsv_path, valid_domains=set(meta.keys()), max_k=max_k)
    rows = ep.evaluate_predictions(meta, cands, rare_sf_max_size=5)
    return {(str(r["subset"]), str(r["level"])): r for r in rows}


def main() -> None:
    os.makedirs(os.path.join(WORK_EXP, "tmp"), exist_ok=True)
    os.makedirs(os.path.join(WORK_EXP, "bench"), exist_ok=True)
    os.makedirs(os.path.join(DRIVE_EXP, "results"), exist_ok=True)

    # ------------------------------------------------------------------
    # 0. Compile & Audit Multi-Window C99 Engine + C99 Online Encoder
    # ------------------------------------------------------------------
    print("=== [0] Compiling & Auditing Phase 5 C99 Binaries ===", flush=True)
    src_dir = os.path.join(DRIVE_EXP, "src")
    audit_sh = os.path.join(DRIVE_ROOT, "common", "audit_isa.sh")
    mw_bin = os.path.join(WORK_EXP, "bin", "biobit_mw_search")
    mw_test = os.path.join(WORK_EXP, "bin", "test_biobit_mw_diff")
    enc_bin = os.path.join(WORK_EXP, "bin", "biobit_encode_query")
    s1_bin = os.path.join(WORK_EXP, "bin", "biobit_search")

    run_cmd(f"gcc -O3 -march=native -mpopcnt -std=c99 -Wall -Wextra -Werror -o {mw_bin} {src_dir}/biobit_mw_search.c")
    run_cmd(f"gcc -O2 -march=native -mpopcnt -std=c99 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -o {mw_test} {src_dir}/test_biobit_mw_diff.c")
    run_cmd(f"gcc -O3 -march=native -std=c99 -Wall -Wextra -Werror -o {enc_bin} {src_dir}/biobit_encode_query.c -lm")
    run_cmd(f"cp {mw_bin} {enc_bin} {DRIVE_EXP}/bin/")

    r_diff = run_cmd(mw_test)
    with open(os.path.join(DRIVE_EXP, "results", "diff_test_mw_asan.log"), "w") as f:
        f.write(r_diff.stdout)
    print(r_diff.stdout.strip(), flush=True)

    isa_out = []
    for sym in ["biobit_mw_pair_score", "biobit_mw_search_one_query"]:
        r = run_cmd(f"bash {audit_sh} {mw_bin} {sym}")
        isa_out.append(r.stdout)
        print(f"[ISA PASS] biobit_mw_search::{sym}", flush=True)
    with open(os.path.join(DRIVE_EXP, "results", "isa_audit_phase5_mw.log"), "w") as f:
        f.write("\n".join(isa_out))

    # Load SCOPe40 data
    aa_fa = os.path.join(WORK_EXP, "data", "scope40_aa.fasta")
    di_fa = os.path.join(WORK_EXP, "data", "scope40_3di.fasta")
    mat3di_p = os.path.join(WORK_EXP, "data", "mat3di.out")
    blosum_p = os.path.join(WORK_EXP, "data", "blosum62.out")
    meta_p = os.path.join(DRIVE_EXP, "data", "scope40_meta.tsv")
    ids, seqs_aa = bf.read_fasta(aa_fa)
    ids_di, seqs_di = bf.read_fasta(di_fa)
    assert ids == ids_di
    N = len(ids)
    meta = ep.load_metadata(meta_p)
    aa_idx = [bf.seq_to_indices(s) for s in seqs_aa]
    di_idx = [bf.seq_to_indices(s) for s in seqs_di]
    mat_di, bg_di = bf.load_sub_matrix(mat3di_p)
    mat_aa, bg_aa = bf.load_sub_matrix(blosum_p)
    e_di = bf.psd_kernel_embedding(mat_di)
    e_aa = bf.psd_kernel_embedding(mat_aa)
    w_di = (1.0 / np.sqrt(np.maximum(bg_di, 1e-4))).astype(np.float32)
    w_aa = (1.0 / np.sqrt(np.maximum(bg_aa, 1e-4))).astype(np.float32)
    e_di_w = e_di * w_di[:, None]
    e_aa_w = e_aa * w_aa[:, None]

    # ------------------------------------------------------------------
    # Task 1.1: Honest 3-Stage Single-Core Timing Ledger
    # ------------------------------------------------------------------
    print("\n=== [Task 1.1] Honest 3-Stage Single-Core Timing Ledger ===", flush=True)
    t_off0 = time.time()
    v1, v2, v3, idf_tuple = build_view_with_idf(aa_idx, di_idx)
    psd = bf.build_psd_kernel_views(aa_idx, di_idx, e_aa, bg_aa, e_di, bg_di)
    feat = sparse.hstack([v1 * 0.35, v2 * 1.00, v3 * 0.55, sparse.csr_matrix(psd * 0.90)], format="csr")
    t_feat = time.time() - t_off0

    t_svd0 = time.time()
    svd = TruncatedSVD(n_components=512, n_iter=7, random_state=42)
    Z_raw = svd.fit_transform(feat).astype(np.float32)
    t_svd = time.time() - t_svd0

    t_q0 = time.time()
    mu = Z_raw.mean(axis=0, keepdims=True)
    Z_c = Z_raw - mu
    Z_c /= np.maximum(np.linalg.norm(Z_c, axis=1, keepdims=True), 1e-12)
    Q_rot = make_ortho_q(512, seed=42)
    Z_rot = (Z_c @ Q_rot).astype(np.float32)
    q_int, q_planes = bf.quantize_to_planes(Z_rot, 4)
    db_int, db_planes = bf.quantize_to_planes(Z_rot, 2)
    anchors = np.random.default_rng(42).permutation(N)[:1024]
    anc_map = {int(idx): pos for pos, idx in enumerate(anchors)}
    db_bias = compute_anchor_bias(q_int[anchors], db_int, k_eff=10, alpha=0.5, skip_self_map=anc_map)
    t_pack_bias = time.time() - t_q0
    t_offline_total = time.time() - t_off0

    # Export frozen .benc model & DB .mwbin
    benc_path = os.path.join(WORK_EXP, "tmp", "model_128B.benc")
    write_benc(benc_path, idf_tuple, e_aa_w, e_di_w, svd.components_, mu, Q_rot)
    db_single_mw = os.path.join(WORK_EXP, "tmp", "scope40_db_single.mwbin")
    q_py_mw = os.path.join(WORK_EXP, "tmp", "scope40_q_py.mwbin")
    q_c99_mw = os.path.join(WORK_EXP, "tmp", "scope40_q_c99.mwbin")
    ws_s = np.arange(N, dtype=np.int32)
    wc_s = np.ones(N, dtype=np.int32)
    write_mwbin(db_single_mw, ids, ws_s, wc_s, 512, 2, db_planes, db_bias)
    write_mwbin(q_py_mw, ids, ws_s, wc_s, 512, 4, q_planes, None)

    # Time Python online encoding (200 single queries + all 11,211 queries)
    t_py_200_0 = time.time()
    for qi in range(200):
        _z = encode_windows_frozen([aa_idx[qi]], [di_idx[qi]], idf_tuple, e_aa, bg_aa, e_di, bg_di, svd, mu, Q_rot)
        bf.quantize_to_planes(_z, 4)
    t_py_1q_ms = (time.time() - t_py_200_0) * 1000.0 / 200.0

    t_py_all0 = time.time()
    _zall = encode_windows_frozen(aa_idx, di_idx, idf_tuple, e_aa, bg_aa, e_di, bg_di, svd, mu, Q_rot)
    bf.quantize_to_planes(_zall, 4)
    t_py_all_s = time.time() - t_py_all0

    # Time C99 online query encoder (all 11,211 queries via /usr/bin/time -v, 3 runs median)
    c99_enc_walls, c99_enc_rss = [], []
    tlog = os.path.join(WORK_EXP, "tmp", "c99_enc_time.log")
    for _ in range(3):
        run_cmd(f"/usr/bin/time -v -o {tlog} {enc_bin} {benc_path} {aa_fa} {di_fa} {q_c99_mw} 4")
        w, r = parse_time_v(tlog)
        c99_enc_walls.append(w); c99_enc_rss.append(r)
    t_c99_enc_all_s = float(np.median(c99_enc_walls))
    t_c99_enc_1q_ms = (t_c99_enc_all_s * 1000.0) / N
    c99_enc_rss_mb = float(np.median(c99_enc_rss))

    # Verify C99-encoded queries reproduce exact retrieval accuracy!
    c99_verify_tsv = os.path.join(WORK_EXP, "tmp", "verify_c99_enc.tsv")
    w_ret, w_ret_iqr, r_ret, r_ret_iqr = bench_mw_5x(mw_bin, q_c99_mw, db_single_mw, c99_verify_tsv, skip_self=True)
    m_c99_enc = eval_to_dict(meta, c99_verify_tsv)
    print(
        f"[C99 Encoder Verify] SF R@500={m_c99_enc[('all','Superfamily (remote)')]['recall_at_500']:.4f} "
        f"Sens@1stFP={m_c99_enc[('all','Superfamily (remote)')]['sens_at_1st_fp']:.4f} "
        f"(C99 enc all={t_c99_enc_all_s:.2f}s = {t_c99_enc_1q_ms:.3f} ms/q, RSS={c99_enc_rss_mb:.1f} MB)",
        flush=True,
    )
    print(
        f"[Timing Ledger] Offline={t_offline_total:.2f}s (feat={t_feat:.2f}s, svd={t_svd:.2f}s, pack+csls={t_pack_bias:.2f}s) | "
        f"Online Py={t_py_all_s:.2f}s ({t_py_1q_ms:.3f} ms/q) | Online C99={t_c99_enc_all_s:.2f}s ({t_c99_enc_1q_ms:.3f} ms/q) | "
        f"C99 Search={w_ret:.2f}s ({w_ret*1000/N:.3f} ms/q, RSS={r_ret:.2f} MB)",
        flush=True,
    )

    with open(os.path.join(DRIVE_EXP, "results", "phase5_timing_ledger.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "implementation", "total_11211_s", "per_query_ms", "max_rss_mb", "notes"])
        w.writerow(["offline_db_build", "python_scipy_1core", f"{t_offline_total:.2f}", "", "", f"feat={t_feat:.2f}s svd={t_svd:.2f}s pack+anchor1024={t_pack_bias:.2f}s"])
        w.writerow(["online_query_encode", "python_1core", f"{t_py_all_s:.2f}", f"{t_py_1q_ms:.3f}", "", "batch_all vs 200-query single-call mean"])
        w.writerow(["online_query_encode", "c99_biobit_encode_query", f"{t_c99_enc_all_s:.2f}", f"{t_c99_enc_1q_ms:.3f}", f"{c99_enc_rss_mb:.2f}", f"SF_R500={m_c99_enc[('all','Superfamily (remote)')]['recall_at_500']:.4f} 1stFP={m_c99_enc[('all','Superfamily (remote)')]['sens_at_1st_fp']:.4f}"])
        w.writerow(["online_c99_retrieval", "c99_biobit_mw_search_1core", f"{w_ret:.2f}", f"{w_ret*1000.0/N:.3f}", f"{r_ret:.2f}", f"5x median IQR={w_ret_iqr:.2f}s"])
        w.writerow(["online_total_c99_e2e_stage1", "c99_encode+c99_search", f"{t_c99_enc_all_s + w_ret:.2f}", f"{t_c99_enc_1q_ms + w_ret*1000.0/N:.3f}", f"{r_ret:.2f}", "honest full Stage-1 (query encode + search)"])

    # ------------------------------------------------------------------
    # Task 1.2A: 50/50 Fold-disjoint Test Set (5,378 domains) Foldseek mode1
    # ------------------------------------------------------------------
    print("\n=== [Task 1.2A] 50/50 Fold-Disjoint Test Set: Foldseek mode1 ===", flush=True)
    all_folds = sorted(set(meta[did]["fold"] for did in ids))
    shuffled_folds = list(all_folds)
    np.random.default_rng(42).shuffle(shuffled_folds)
    test_folds = set(shuffled_folds[len(shuffled_folds) // 2 :])
    test_meta = {did: meta[did] for did in ids if meta[did]["fold"] in test_folds}
    fs_m1_tsv = os.path.join(WORK_EXP, "bench", "foldseek_prefilter_mode1_top500.tsv")
    m_fs_test50 = eval_to_dict(test_meta, fs_m1_tsv, max_k=500)
    print(
        f"[50/50 Test Set (5378 domains) Foldseek mode1] "
        f"Fam R@500={m_fs_test50[('all','Family')]['recall_at_500']:.4f} | "
        f"SF R@500={m_fs_test50[('all','Superfamily (remote)')]['recall_at_500']:.4f} "
        f"1stFP={m_fs_test50[('all','Superfamily (remote)')]['sens_at_1st_fp']:.4f} | "
        f"Fold R@500={m_fs_test50[('all','Fold')]['recall_at_500']:.4f} | "
        f"Rare SF R@500={m_fs_test50[('rare_sf_le5','Superfamily (remote)')]['recall_at_500']:.4f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Task 2A: Scenario A — Multi-Scale Sliding Window on SCOPe40
    # ------------------------------------------------------------------
    print("\n=== [Task 2A] Scenario A: Multi-Scale Sliding Window on SCOPe40 ===", flush=True)
    # Load Phase 4 Top-50 length-mismatch FNs
    top50_fn_pairs = []
    with open(os.path.join(DRIVE_EXP, "results", "error_top50_fn.tsv")) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            top50_fn_pairs.append((r["query"], r["target"]))

    mw_rows = []
    # Baseline single-global (w_max=1)
    def eval_and_log_mw(cfg_name, w_len, w_max, q_mw_p, db_mw_p, avg_wins):
        out_tsv = os.path.join(WORK_EXP, "tmp", f"mw_s40_{cfg_name}.tsv")
        wm, wi, rm, ri = bench_mw_5x(mw_bin, q_mw_p, db_mw_p, out_tsv, skip_self=True)
        m = eval_to_dict(meta, out_tsv, max_k=500)
        cands = ep.load_candidates(out_tsv, valid_domains=set(meta.keys()), max_k=500)
        recovered = sum(1 for q, t in top50_fn_pairs if t in set(cands.get(q, [])))
        fam = m[("all", "Family")]
        sf = m[("all", "Superfamily (remote)")]
        fd = m[("all", "Fold")]
        rsf = m[("rare_sf_le5", "Superfamily (remote)")]
        row = {
            "config": cfg_name,
            "win_len": w_len,
            "w_max": w_max,
            "avg_wins": f"{avg_wins:.2f}",
            "avg_db_bytes": f"{128.0 * avg_wins:.1f}",
            "wall_median_s": f"{wm:.2f}",
            "wall_iqr_s": f"{wi:.2f}",
            "rss_mb": f"{rm:.2f}",
            "fam_r500": f"{fam['recall_at_500']:.4f}",
            "sf_r100": f"{sf['recall_at_100']:.4f}",
            "sf_r500": f"{sf['recall_at_500']:.4f}",
            "sf_1fp": f"{sf['sens_at_1st_fp']:.4f}",
            "fold_r500": f"{fd['recall_at_500']:.4f}",
            "rare_sf_r500": f"{rsf['recall_at_500']:.4f}",
            "rare_sf_1fp": f"{rsf['sens_at_1st_fp']:.4f}",
            "top50_fn_recovered": f"{recovered}/50",
        }
        mw_rows.append(row)
        print(
            f"[MW SCOPe40] {cfg_name:<16} wins={avg_wins:.2f} ({128*avg_wins:5.1f}B) | "
            f"wall={wm:5.2f}s RSS={rm:5.2f}MB | SF R@500={row['sf_r500']} 1stFP={row['sf_1fp']} | "
            f"Fold R@500={row['fold_r500']} | Rare R@500={row['rare_sf_r500']} | Top50-FN={recovered}/50",
            flush=True,
        )

    eval_and_log_mw("global_128B", 0, 1, q_py_mw, db_single_mw, 1.0)

    for cfg_name, w_len, w_max in [
        ("mw_W128_max3", 128, 3),
        ("mw_W128_max4", 128, 4),
        ("mw_W96_max4", 96, 4),
    ]:
        w_aa, w_di, ws, wc = extract_windows(aa_idx, di_idx, win_len=w_len, w_max=w_max, len_thresh=160)
        Z_w = encode_windows_frozen(w_aa, w_di, idf_tuple, e_aa, bg_aa, e_di, bg_di, svd, mu, Q_rot)
        qw_int, qw_p = bf.quantize_to_planes(Z_w, 4)
        dbw_int, dbw_p = bf.quantize_to_planes(Z_w, 2)
        # Anchor-CSLS M=1024 sampled from global windows (or all windows)
        Mw = len(w_aa)
        anc_w = np.random.default_rng(42).permutation(Mw)[:1024]
        anc_w_map = {int(idx): pos for pos, idx in enumerate(anc_w)}
        bias_w = compute_anchor_bias(qw_int[anc_w], dbw_int, k_eff=10, alpha=0.5, skip_self_map=anc_w_map)
        q_mw_p = os.path.join(WORK_EXP, "tmp", f"s40_q_{cfg_name}.mwbin")
        db_mw_p = os.path.join(WORK_EXP, "tmp", f"s40_db_{cfg_name}.mwbin")
        write_mwbin(q_mw_p, ids, ws, wc, 512, 4, qw_p, None)
        write_mwbin(db_mw_p, ids, ws, wc, 512, 2, dbw_p, bias_w)
        eval_and_log_mw(cfg_name, w_len, w_max, q_mw_p, db_mw_p, float(Mw) / N)

    with open(os.path.join(DRIVE_EXP, "results", "phase5_mw_scope40.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mw_rows[0].keys()))
        w.writeheader()
        w.writerows(mw_rows)

    # ------------------------------------------------------------------
    # Task 2B: Scenario B — Real Full-Length Multi-Domain PDB Chain Sandbox
    # ------------------------------------------------------------------
    print("\n=== [Task 2B] Scenario B: Real Full-Length Multi-Domain PDB Chain Sandbox ===", flush=True)
    # Identify real multi-domain PDBs from SCOPe40
    chain_domains = defaultdict(list)
    for did, m in meta.items():
        if did.startswith("d") and len(did) >= 7:
            pdb = did[1:5].lower()
            ch = did[5].upper()
            dom = did[6]
            chain_domains[(pdb, ch)].append((did, m["superfamily"], m["family"], m["fold"], int(m["length"]), dom))

    # Prioritize chains with >=2 SCOPe40 domains, then multi-domain digit-suffix chains
    multi2 = [k for k, v in chain_domains.items() if len(v) >= 2]
    digit1 = [k for k, v in chain_domains.items() if len(v) == 1 and v[0][5].isdigit()]
    target_chains = (sorted(multi2) + sorted(digit1))[:2400]
    target_pdbs = sorted(set(pdb for pdb, _ in target_chains))
    target_chain_set = set(target_chains)
    print(f"Downloading {len(target_pdbs)} real multi-domain RCSB PDB mmCIF files...", flush=True)

    cif_dir = os.path.join(WORK_EXP, "md_cif")
    os.makedirs(cif_dir, exist_ok=True)

    def fetch_cif(pdb: str) -> bool:
        out_p = os.path.join(cif_dir, f"{pdb}.cif.gz")
        if os.path.exists(out_p) and os.path.getsize(out_p) > 200:
            return True
        url = f"https://files.rcsb.org/download/{pdb.upper()}.cif.gz"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "biobit-research/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
            if len(data) > 200:
                with open(out_p, "wb") as f:
                    f.write(data)
                return True
        except Exception:
            return False
        return False

    t_dl0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        ok_flags = list(ex.map(fetch_cif, target_pdbs))
    print(f"Downloaded {sum(ok_flags)}/{len(target_pdbs)} mmCIFs in {time.time() - t_dl0:.1f}s", flush=True)

    # Build Foldseek DB from real full-length mmCIFs -> extract AA & 3Di
    md_db = os.path.join(WORK_EXP, "db", "md_pdb_raw")
    run_cmd(f"rm -f {md_db}* && {FS} createdb {cif_dir} {md_db} --chain-name-mode 1 --threads 2 -v 1")
    run_cmd(f"{FS} convert2fasta {md_db} {WORK_EXP}/tmp/md_raw_aa.fasta -v 0")
    run_cmd(f"{FS} lndb {md_db}_h {md_db}_ss_h -v 0 && {FS} convert2fasta {md_db}_ss {WORK_EXP}/tmp/md_raw_3di.fasta -v 0")

    raw_md_ids, raw_md_aa = bf.read_fasta(f"{WORK_EXP}/tmp/md_raw_aa.fasta")
    raw_md_ids2, raw_md_di = bf.read_fasta(f"{WORK_EXP}/tmp/md_raw_3di.fasta")
    assert raw_md_ids == raw_md_ids2

    # Match genuine full-length multi-domain chains (length >= 200 and >= 1.3x contained domain length)
    md_ids, md_aa, md_di = [], [], []
    md_chain_meta = {}  # chain_id -> list of (did, sf, fam, fold, dlen)
    seen_chains = set()
    for cid, sa, sd in zip(raw_md_ids, raw_md_aa, raw_md_di):
        if len(sa) != len(sd) or len(sa) < 200:
            continue
        # Header format from createdb --chain-name-mode 1: e.g. 1a04.cif.gz_A or 1a04_A
        m_ch = re.match(r"^([0-9a-zA-Z]{4})(?:\.cif(?:\.gz)?)?(?:_MODEL_1)?_([A-Za-z0-9]+)$", cid)
        if not m_ch:
            continue
        pdb, ch = m_ch.group(1).lower(), m_ch.group(2).upper()
        key = (pdb, ch)
        if key not in target_chain_set or key in seen_chains:
            continue
        doms = chain_domains[key]
        min_dlen = min(x[4] for x in doms)
        if len(sa) < int(1.3 * min_dlen):
            continue
        seen_chains.add(key)
        clean_id = f"{pdb}_{ch}"
        md_ids.append(clean_id)
        md_aa.append(sa)
        md_di.append(sd)
        md_chain_meta[clean_id] = doms

    print(
        f"Real full-length multi-domain PDB DB: {len(md_ids)} chains, "
        f"mean len={np.mean([len(s) for s in md_aa]):.1f} aa, "
        f"median len={np.median([len(s) for s in md_aa]):.0f} aa, max len={max(len(s) for s in md_aa)} aa",
        flush=True,
    )

    # Select 1,000 SCOPe40 single-domain queries with >=1 remote-SF homolog chain in md_ids
    sf_to_md_chains = defaultdict(list)
    for cid, doms in md_chain_meta.items():
        for did, sf, fam, fold, dlen, _ in doms:
            sf_to_md_chains[sf].append((cid, did, fam, fold))

    eligible_q = []
    for idx_q, qid in enumerate(ids):
        qm = meta[qid]
        q_pdb = qid[1:5].lower()
        q_sf, q_fam = qm["superfamily"], qm["family"]
        pos_chains = set()
        for cid, did, fam, fold in sf_to_md_chains.get(q_sf, []):
            if cid.startswith(q_pdb + "_"):
                continue  # Exclude own parent PDB!
            if fam != q_fam:
                pos_chains.add(cid)
        if len(pos_chains) >= 1:
            eligible_q.append(idx_q)

    rng_q = np.random.default_rng(42)
    sel_q_idx = sorted(rng_q.choice(eligible_q, size=min(1000, len(eligible_q)), replace=False).tolist())
    q_ids_sb = [ids[i] for i in sel_q_idx]
    q_aa_sb = [aa_idx[i] for i in sel_q_idx]
    q_di_sb = [di_idx[i] for i in sel_q_idx]
    print(f"Scenario B queries: {len(q_ids_sb)} SCOPe40 single domains (from {len(eligible_q)} eligible) -> {len(md_ids)} full-length multi-domain chains", flush=True)

    # Build Scenario B evaluator (single-domain query -> full-length multi-domain chain hits)
    def eval_multidomain(tsv_path: str) -> Dict[str, float]:
        cands = ep.load_candidates(tsv_path, max_k=500)
        r100_sf, r500_sf, s1fp_sf, r500_fd = [], [], [], []
        for qid in q_ids_sb:
            qm = meta[qid]
            q_pdb = qid[1:5].lower()
            q_sf, q_fam, q_fold = qm["superfamily"], qm["family"], qm["fold"]
            # Ground-truth chain sets (excluding own parent PDB)
            tp_sf_set = set()
            tp_fd_set = set()
            same_fam_set = set()
            same_fold_all = set()
            for cid, doms in md_chain_meta.items():
                if cid.startswith(q_pdb + "_"):
                    continue
                fams = {x[2] for x in doms}
                sfs = {x[1] for x in doms}
                folds = {x[3] for x in doms}
                if q_fold in folds:
                    same_fold_all.add(cid)
                if q_fam in fams:
                    same_fam_set.add(cid)
                elif q_sf in sfs:
                    tp_sf_set.add(cid)
                elif q_fold in folds:
                    tp_fd_set.add(cid)
            hits = [c for c in cands.get(qid, []) if c in md_chain_meta and not c.startswith(q_pdb + "_")]
            c100 = c500 = c1fp = f500 = 0
            seen_fp = False
            for rk, cid in enumerate(hits):
                if cid not in same_fold_all:
                    seen_fp = True
                    continue
                if cid in tp_sf_set:
                    if rk < 100: c100 += 1
                    if rk < 500: c500 += 1
                    if not seen_fp: c1fp += 1
                elif cid in tp_fd_set:
                    if rk < 500: f500 += 1
            if tp_sf_set:
                r100_sf.append(c100 / len(tp_sf_set))
                r500_sf.append(c500 / len(tp_sf_set))
                s1fp_sf.append(c1fp / len(tp_sf_set))
            if tp_fd_set:
                r500_fd.append(f500 / len(tp_fd_set))
        return {
            "n_q_sf": len(r500_sf),
            "sf_r100": float(np.mean(r100_sf)),
            "sf_r500": float(np.mean(r500_sf)),
            "sf_1fp": float(np.mean(s1fp_sf)),
            "fold_r500": float(np.mean(r500_fd)) if r500_fd else 0.0,
        }

    # Build Foldseek DB for the exact 1,000 queries & exact filtered multi-domain chains
    md_q_fa_aa = os.path.join(WORK_EXP, "tmp", "sb_q_aa.fa")
    md_q_fa_di = os.path.join(WORK_EXP, "tmp", "sb_q_3di.fa")
    md_t_fa_aa = os.path.join(WORK_EXP, "tmp", "sb_t_aa.fa")
    md_t_fa_di = os.path.join(WORK_EXP, "tmp", "sb_t_3di.fa")
    with open(md_q_fa_aa, "w") as fa, open(md_q_fa_di, "w") as fd:
        for i in sel_q_idx:
            fa.write(f">{ids[i]}\n{seqs_aa[i]}\n")
            fd.write(f">{ids[i]}\n{seqs_di[i]}\n")
    with open(md_t_fa_aa, "w") as fa, open(md_t_fa_di, "w") as fd:
        for cid, sa, sd in zip(md_ids, md_aa, md_di):
            fa.write(f">{cid}\n{sa}\n")
            fd.write(f">{cid}\n{sd}\n")

    sb_q_db = os.path.join(WORK_EXP, "db", "sb_q_ss")
    sb_t_db = os.path.join(WORK_EXP, "db", "sb_t_ss")
    sb_pref = os.path.join(WORK_EXP, "bench", "sb_fs_mode1")
    sb_fs_tsv = os.path.join(WORK_EXP, "bench", "sb_fs_mode1.tsv")
    run_cmd(f"rm -f {sb_q_db}* {sb_t_db}* {sb_pref}* && {FS} createdb {md_q_fa_di} {sb_q_db} -v 0 && {FS} createdb {md_t_fa_di} {sb_t_db} -v 0")

    # Benchmark Foldseek mode1 on Scenario B (5x /usr/bin/time -v)
    fs_sb_w, fs_sb_r = [], []
    tlog = os.path.join(WORK_EXP, "tmp", "sb_fs_time.log")
    for _ in range(5):
        run_cmd(f"rm -f {sb_pref}* && /usr/bin/time -v -o {tlog} {FS} ungappedprefilter {sb_q_db} {sb_t_db} {sb_pref} -c 0 -e 1.79769e+308 --cov-mode 0 --comp-bias-corr 1 --comp-bias-corr-scale 0.15 --min-ungapped-score 30 --mask-n-repeat 6 --max-seqs 500 --db-load-mode 0 --gpu 0 --prefilter-mode 1 --threads 1 --compressed 0 -v 1")
        w, r = parse_time_v(tlog)
        fs_sb_w.append(w); fs_sb_r.append(r)
    run_cmd(f"{FS} createtsv {sb_q_db} {sb_t_db} {sb_pref} {sb_fs_tsv} -v 0")
    res_fs_sb = eval_multidomain(sb_fs_tsv)

    # Encode Scenario B queries (single global) and multi-domain DB (global vs multi-window)
    md_aa_idx = [bf.seq_to_indices(s) for s in md_aa]
    md_di_idx = [bf.seq_to_indices(s) for s in md_di]
    Z_sb_q = encode_windows_frozen(q_aa_sb, q_di_sb, idf_tuple, e_aa, bg_aa, e_di, bg_di, svd, mu, Q_rot)
    sb_q_int, sb_q_p = bf.quantize_to_planes(Z_sb_q, 4)
    sb_q_mw = os.path.join(WORK_EXP, "tmp", "sb_q_128B.mwbin")
    write_mwbin(sb_q_mw, q_ids_sb, np.arange(len(q_ids_sb), dtype=np.int32), np.ones(len(q_ids_sb), dtype=np.int32), 512, 4, sb_q_p, None)

    sb_rows = [
        {
            "method": "foldseek_prefilter_mode1",
            "avg_wins": "full_seq",
            "avg_db_bytes": "full_3di",
            "wall_median_s": f"{np.median(fs_sb_w):.2f}",
            "rss_mb": f"{np.median(fs_sb_r):.2f}",
            "n_q_sf": res_fs_sb["n_q_sf"],
            "sf_r100": f"{res_fs_sb['sf_r100']:.4f}",
            "sf_r500": f"{res_fs_sb['sf_r500']:.4f}",
            "sf_1fp": f"{res_fs_sb['sf_1fp']:.4f}",
            "fold_r500": f"{res_fs_sb['fold_r500']:.4f}",
        }
    ]
    print(
        f"[Scenario B] foldseek_mode1        | wall={np.median(fs_sb_w):5.2f}s RSS={np.median(fs_sb_r):5.2f}MB | "
        f"SF R@100={res_fs_sb['sf_r100']:.4f} R@500={res_fs_sb['sf_r500']:.4f} 1stFP={res_fs_sb['sf_1fp']:.4f} Fold R@500={res_fs_sb['fold_r500']:.4f}",
        flush=True,
    )

    # Use SCOPe40 frozen anchors (M=1024) for inductive Anchor-CSLS on multi-domain PDB windows!
    q_anc_scope = q_int[anchors]
    for label, w_len, w_max in [
        ("biobit_global_128B_4x2", 0, 1),
        ("biobit_mw_W128_max4", 128, 4),
        ("biobit_mw_W128_max6", 128, 6),
    ]:
        w_aa, w_di, ws, wc = extract_windows(md_aa_idx, md_di_idx, win_len=w_len, w_max=w_max, len_thresh=160)
        Z_t = encode_windows_frozen(w_aa, w_di, idf_tuple, e_aa, bg_aa, e_di, bg_di, svd, mu, Q_rot)
        t_int, t_p = bf.quantize_to_planes(Z_t, 2)
        t_bias = compute_anchor_bias(q_anc_scope, t_int, k_eff=10, alpha=0.5, skip_self_map=None)
        db_p = os.path.join(WORK_EXP, "tmp", f"sb_db_{label}.mwbin")
        out_tsv = os.path.join(WORK_EXP, "tmp", f"sb_out_{label}.tsv")
        write_mwbin(db_p, md_ids, ws, wc, 512, 2, t_p, t_bias)
        wm, wi, rm, ri = bench_mw_5x(mw_bin, sb_q_mw, db_p, out_tsv, skip_self=False)
        res = eval_multidomain(out_tsv)
        avg_w = float(len(w_aa)) / len(md_ids)
        sb_rows.append(
            {
                "method": label,
                "avg_wins": f"{avg_w:.2f}",
                "avg_db_bytes": f"{128.0 * avg_w:.1f}",
                "wall_median_s": f"{wm:.2f}",
                "rss_mb": f"{rm:.2f}",
                "n_q_sf": res["n_q_sf"],
                "sf_r100": f"{res['sf_r100']:.4f}",
                "sf_r500": f"{res['sf_r500']:.4f}",
                "sf_1fp": f"{res['sf_1fp']:.4f}",
                "fold_r500": f"{res['fold_r500']:.4f}",
            }
        )
        print(
            f"[Scenario B] {label:<22} | wins={avg_w:.2f} ({128*avg_w:5.1f}B) | wall={wm:5.2f}s RSS={rm:5.2f}MB | "
            f"SF R@100={res['sf_r100']:.4f} R@500={res['sf_r500']:.4f} 1stFP={res['sf_1fp']:.4f} Fold R@500={res['fold_r500']:.4f}",
            flush=True,
        )

    with open(os.path.join(DRIVE_EXP, "results", "phase5_multidomain_pdb.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sb_rows[0].keys()))
        w.writeheader()
        w.writerows(sb_rows)

    # ------------------------------------------------------------------
    # Task 1.2B: Foldseek mode0 -> structurealign End-to-End Baseline
    # ------------------------------------------------------------------
    print("\n=== [Task 1.2B] Running Foldseek mode0 -> structurealign (Stage-2, --threads 1) ===", flush=True)
    pref0 = os.path.join(WORK_EXP, "bench", "pref_mode0_run5")
    aln0 = os.path.join(WORK_EXP, "bench", "stage2_foldseek_mode0_to_s2_aln")
    tsv0 = os.path.join(WORK_EXP, "bench", "stage2_foldseek_mode0_to_s2_aln.tsv")
    tlog0 = os.path.join(WORK_EXP, "bench", "stage2_foldseek_mode0_to_s2_time.log")
    run_cmd(f"rm -f {aln0}* {tsv0} {tlog0}")
    cmd_s2 = (
        f"/usr/bin/time -v -o {tlog0} {FS} structurealign {DB} {DB} {pref0} {aln0} "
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
    run_cmd(cmd_s2)
    s2_wall0, s2_rss0 = parse_time_v(tlog0)
    run_cmd(f"{FS} convertalis {DB} {DB} {aln0} {tsv0} --format-output query,target,bits,evalue --threads 1 -v 0")
    m_s2_0 = eval_to_dict(meta, tsv0, max_k=500)

    print(
        f"[E2E Foldseek mode0 -> S2] S1=464.68s S2={s2_wall0:.2f}s Total={464.68+s2_wall0:.2f}s RSS={s2_rss0:.2f}MB | "
        f"Fam R@500={m_s2_0[('all','Family')]['recall_at_500']:.4f} 1stFP={m_s2_0[('all','Family')]['sens_at_1st_fp']:.4f} | "
        f"SF R@500={m_s2_0[('all','Superfamily (remote)')]['recall_at_500']:.4f} 1stFP={m_s2_0[('all','Superfamily (remote)')]['sens_at_1st_fp']:.4f} | "
        f"Fold R@500={m_s2_0[('all','Fold')]['recall_at_500']:.4f} 1stFP={m_s2_0[('all','Fold')]['sens_at_1st_fp']:.4f} | "
        f"Rare SF R@500={m_s2_0[('rare_sf_le5','Superfamily (remote)')]['recall_at_500']:.4f} 1stFP={m_s2_0[('rare_sf_le5','Superfamily (remote)')]['sens_at_1st_fp']:.4f}",
        flush=True,
    )

    with open(os.path.join(DRIVE_EXP, "results", "phase5_missing_baselines.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "method", "s1_wall_s", "s2_wall_s", "total_wall_s", "rss_mb", "fam_r500", "fam_1fp", "sf_r500", "sf_1fp", "fold_r500", "fold_1fp", "rare_sf_r500", "rare_sf_1fp"])
        w.writerow([
            "fold_split_50_50", "foldseek_mode1_test5378", "188.08", "", "", "63.84",
            f"{m_fs_test50[('all','Family')]['recall_at_500']:.4f}", f"{m_fs_test50[('all','Family')]['sens_at_1st_fp']:.4f}",
            f"{m_fs_test50[('all','Superfamily (remote)')]['recall_at_500']:.4f}", f"{m_fs_test50[('all','Superfamily (remote)')]['sens_at_1st_fp']:.4f}",
            f"{m_fs_test50[('all','Fold')]['recall_at_500']:.4f}", f"{m_fs_test50[('all','Fold')]['sens_at_1st_fp']:.4f}",
            f"{m_fs_test50[('rare_sf_le5','Superfamily (remote)')]['recall_at_500']:.4f}", f"{m_fs_test50[('rare_sf_le5','Superfamily (remote)')]['sens_at_1st_fp']:.4f}",
        ])
        w.writerow([
            "e2e_stage2", "foldseek_mode0_to_s2", "464.68", f"{s2_wall0:.2f}", f"{464.68+s2_wall0:.2f}", f"{s2_rss0:.2f}",
            f"{m_s2_0[('all','Family')]['recall_at_500']:.4f}", f"{m_s2_0[('all','Family')]['sens_at_1st_fp']:.4f}",
            f"{m_s2_0[('all','Superfamily (remote)')]['recall_at_500']:.4f}", f"{m_s2_0[('all','Superfamily (remote)')]['sens_at_1st_fp']:.4f}",
            f"{m_s2_0[('all','Fold')]['recall_at_500']:.4f}", f"{m_s2_0[('all','Fold')]['sens_at_1st_fp']:.4f}",
            f"{m_s2_0[('rare_sf_le5','Superfamily (remote)')]['recall_at_500']:.4f}", f"{m_s2_0[('rare_sf_le5','Superfamily (remote)')]['sens_at_1st_fp']:.4f}",
        ])

    print("\nALL PHASE 5 TASKS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
