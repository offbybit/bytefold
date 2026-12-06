#!/usr/bin/env python3
"""
Zero-Cost Local SCOPe40 P0 Ablation Suite (11,211 domains).

Outputs to exp01_3di/release/results/local_ablation/:
  1. quantization_ablation.json   : 512-d FP32 exact cosine vs 4x2-bit (C=0) vs Cascade vs +Anchor-CSLS
                                    (Superfamily R@10, R@100, R@500, Family R@500, Fold R@500, Sens@1stFP)
  2. sf_isolated_generalization.json : Strict 80/20 Superfamily-isolated train/test split
                                    (IDF, SVD, centering mu, Q_rot, and 1,024 anchors fitted strictly on Train SFs only)
  3. local_batch_latency.json     : Single-query & small-batch (q = 1, 10, 100, 1000) E2E latency
                                    (C99 query encoding + search) on local CPU (t=1 and t=16, 5 repeats)
"""

import csv
import json
import os
import platform
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

# Read-only reference to frozen SCOPe40 data & feature builders
sys.path.insert(0, "/home/liujie/workspace/biobit/exp01_3di/src")
import build_features as bf  # noqa: E402

ROOT = Path("/home/liujie/workspace/biobit/exp01_3di")
DATA_DIR = ROOT / "data"
REL_DIR = ROOT / "release"
BIN_DIR = REL_DIR / "bin"
MOD_DIR = REL_DIR / "models"
OUT_DIR = REL_DIR / "results/local_ablation"

AA_FA = DATA_DIR / "scope40_aa.fasta"
DI_FA = DATA_DIR / "scope40_3di.fasta"
META_TSV = DATA_DIR / "scope40_meta.tsv"
MAT3DI = DATA_DIR / "mat3di.out"
BLOSUM62 = DATA_DIR / "blosum62.out"
BENC_PATH = MOD_DIR / "bytefold_d512.benc"
ANC_PATH = MOD_DIR / "scope40_anc1024_4b.cbin"
ENC_BIN = BIN_DIR / "bytefold_encode_db"
SRC_BIN = BIN_DIR / "bytefold_cascade_search"


def load_meta(path: Path) -> Dict[str, Dict[str, str]]:
    meta = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            did = row["domain_id"].strip()
            meta[did] = {k: v.strip() for k, v in row.items()}
    return meta


def eval_scope40_ranked(
    meta: Dict[str, Dict[str, str]],
    ids: List[str],
    ranked_indices: np.ndarray,
    query_mask: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Exact Foldseek SCOPe40 benchmark evaluator computing Recall@10, Recall@100,
    Recall@500, and Sens@1stFP for Family, Remote Superfamily, and Fold.
    ranked_indices: shape (N_eval, K) of target indices (excluding self) or full (N, K).
    """
    N = len(ids)
    folds = [meta[d]["fold"] for d in ids]
    sfs = [meta[d]["superfamily"] for d in ids]
    fams = [meta[d]["family"] for d in ids]

    fam_cnt = Counter(fams)
    sf_cnt = Counter(sfs)
    fold_cnt = Counter(folds)

    if query_mask is None:
        q_indices = np.arange(N)
    else:
        q_indices = np.where(query_mask)[0]

    levels = ("family", "superfamily", "fold")
    acc = {lv: {"r10": [], "r100": [], "r500": [], "s1fp": []} for lv in levels}

    for qi in q_indices:
        qf, qsf, qfm = folds[qi], sfs[qi], fams[qi]
        n_tp_fam = fam_cnt[qfm] - 1
        n_tp_sf = sf_cnt[qsf] - fam_cnt[qfm]
        n_tp_fold = fold_cnt[qf] - sf_cnt[qsf]

        row = ranked_indices[qi]

        # Family
        if n_tp_fam > 0:
            tp10 = tp100 = tp500 = tp_fp = 0
            hit_fp = False
            for rnk, ti in enumerate(row):
                if ti == qi or ti < 0:
                    continue
                if fams[ti] == qfm:
                    if rnk < 10: tp10 += 1
                    if rnk < 100: tp100 += 1
                    if rnk < 500: tp500 += 1
                    if not hit_fp: tp_fp += 1
                elif folds[ti] != qf:
                    hit_fp = True
            acc["family"]["r10"].append(tp10 / n_tp_fam)
            acc["family"]["r100"].append(tp100 / n_tp_fam)
            acc["family"]["r500"].append(tp500 / n_tp_fam)
            acc["family"]["s1fp"].append(tp_fp / n_tp_fam)

        # Remote Superfamily (same SF, diff family; same-family ignored)
        if n_tp_sf > 0:
            tp10 = tp100 = tp500 = tp_fp = 0
            hit_fp = False
            for rnk, ti in enumerate(row):
                if ti == qi or ti < 0:
                    continue
                if fams[ti] == qfm:
                    continue
                if sfs[ti] == qsf:
                    if rnk < 10: tp10 += 1
                    if rnk < 100: tp100 += 1
                    if rnk < 500: tp500 += 1
                    if not hit_fp: tp_fp += 1
                elif folds[ti] != qf:
                    hit_fp = True
            acc["superfamily"]["r10"].append(tp10 / n_tp_sf)
            acc["superfamily"]["r100"].append(tp100 / n_tp_sf)
            acc["superfamily"]["r500"].append(tp500 / n_tp_sf)
            acc["superfamily"]["s1fp"].append(tp_fp / n_tp_sf)

        # Fold (same fold, diff SF; same-SF ignored)
        if n_tp_fold > 0:
            tp10 = tp100 = tp500 = tp_fp = 0
            hit_fp = False
            for rnk, ti in enumerate(row):
                if ti == qi or ti < 0:
                    continue
                if sfs[ti] == qsf:
                    continue
                if folds[ti] == qf:
                    if rnk < 10: tp10 += 1
                    if rnk < 100: tp100 += 1
                    if rnk < 500: tp500 += 1
                    if not hit_fp: tp_fp += 1
                else:
                    hit_fp = True
            acc["fold"]["r10"].append(tp10 / n_tp_fold)
            acc["fold"]["r100"].append(tp100 / n_tp_fold)
            acc["fold"]["r500"].append(tp500 / n_tp_fold)
            acc["fold"]["s1fp"].append(tp_fp / n_tp_fold)

    out = {}
    for lv in levels:
        out[lv] = {
            "n_queries": len(acc[lv]["r500"]),
            "R@10": round(float(np.mean(acc[lv]["r10"])), 6) if acc[lv]["r10"] else 0.0,
            "R@100": round(float(np.mean(acc[lv]["r100"])), 6) if acc[lv]["r100"] else 0.0,
            "R@500": round(float(np.mean(acc[lv]["r500"])), 6) if acc[lv]["r500"] else 0.0,
            "Sens@1stFP": round(float(np.mean(acc[lv]["s1fp"])), 6) if acc[lv]["s1fp"] else 0.0,
        }
    return out


def parse_c_tsv_to_ranked(tsv_path: Path, id_to_idx: Dict[str, int], n_items: int, topk: int = 500) -> np.ndarray:
    ranked = np.full((n_items, topk), -1, dtype=np.int32)
    counts = np.zeros(n_items, dtype=np.int32)
    with open(tsv_path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 2:
                continue
            qi = id_to_idx.get(p[0])
            ti = id_to_idx.get(p[1])
            if qi is None or ti is None or qi == ti:
                continue
            c = counts[qi]
            if c < topk:
                ranked[qi, c] = ti
                counts[qi] = c + 1
    return ranked


def load_benc_and_embed_fp32(
    benc_path: Path,
    aa_idx: List[np.ndarray],
    di_idx: List[np.ndarray],
) -> np.ndarray:
    """
    Compute the EXACT 512-d unit-normalized, orthogonally rotated FP32 embeddings
    using the frozen bytefold_d512.benc weights (100% aligned with biobit_encode_db.c).
    """
    with open(benc_path, "rb") as f:
        hdr = struct.unpack("<6I", f.read(24))
        assert hdr[0] == 0x42454E43
        n_sp, n_dn, dim, r_aa, r_di = hdr[1:]
        idf = np.frombuffer(f.read(n_sp * 4), dtype=np.float32).copy()
        e_aa_w = np.frombuffer(f.read(20 * r_aa * 4), dtype=np.float32).reshape(20, r_aa).copy()
        e_di_w = np.frombuffer(f.read(20 * r_di * 4), dtype=np.float32).reshape(20, r_di).copy()
        W_sp = np.frombuffer(f.read(n_sp * dim * 4), dtype=np.float32).reshape(n_sp, dim).copy()
        W_dn = np.frombuffer(f.read(n_dn * dim * 4), dtype=np.float32).reshape(n_dn, dim).copy()
        mu = np.frombuffer(f.read(dim * 4), dtype=np.float32).copy()
        Q_rot = np.frombuffer(f.read(dim * dim * 4), dtype=np.float32).reshape(dim, dim).copy()

    # Build sparse raw count views with exact column offsets matching biobit_encode_db.c
    N = len(aa_idx)
    nc1, nc2, H3 = 8992, 17584, 4096

    def build_view_raw(v_type: int) -> sparse.csr_matrix:
        rows, cols = [], []
        if v_type == 1:
            ncols = nc1
            for i, s in enumerate(aa_idx):
                L = len(s)
                if L >= 2:
                    a, b = s[:-1], s[1:]
                    m = (a >= 0) & (b >= 0)
                    c = a[m].astype(np.int32) * 20 + b[m].astype(np.int32)
                    rows.extend([i] * len(c)); cols.extend(c.tolist())
                if L >= 3:
                    a, b = s[:-2], s[2:]
                    m = (a >= 0) & (b >= 0)
                    c = 400 + a[m].astype(np.int32) * 20 + b[m].astype(np.int32)
                    rows.extend([i] * len(c)); cols.extend(c.tolist())
                if L >= 4:
                    a, b, c3, d = s[:-3], s[1:-2], s[2:-1], s[3:]
                    m1 = (a >= 0) & (b >= 0) & (d >= 0)
                    k1 = a[m1].astype(np.uint64) * 400 + b[m1].astype(np.uint64) * 20 + d[m1].astype(np.uint64)
                    h1 = (800 + ((k1 * np.uint64(2654435761)) & np.uint64(H3 - 1))).astype(np.int32)
                    rows.extend([i] * len(h1)); cols.extend(h1.tolist())
                    m2 = (a >= 0) & (c3 >= 0) & (d >= 0)
                    k2 = a[m2].astype(np.uint64) * 400 + c3[m2].astype(np.uint64) * 20 + d[m2].astype(np.uint64)
                    h2 = (800 + H3 + ((k2 * np.uint64(2246822519)) & np.uint64(H3 - 1))).astype(np.int32)
                    rows.extend([i] * len(h2)); cols.extend(h2.tolist())
        elif v_type == 2:
            ncols = nc2
            off_2m, off_3m, off_sp1, off_sp2 = 192, 1392, 9392, 13488
            for i, s in enumerate(di_idx):
                L = len(s)
                for li, lag in enumerate((1, 2, 3)):
                    if L > lag:
                        a, b = s[:-lag], s[lag:]
                        m = (a >= 0) & (b >= 0)
                        av, bv = a[m].astype(np.int32), b[m].astype(np.int32)
                        rot_a = ((av << lag) | (av >> (5 - lag))) & 31
                        bound = (rot_a ^ bv) & 63
                        rows.extend([i] * len(bound)); cols.extend((li * 64 + bound).tolist())
                        c2 = off_2m + li * 400 + (av * 20 + bv)
                        rows.extend([i] * len(c2)); cols.extend(c2.tolist())
                if L >= 3:
                    a, b, c3 = s[:-2], s[1:-1], s[2:]
                    m = (a >= 0) & (b >= 0) & (c3 >= 0)
                    c = off_3m + a[m].astype(np.int32) * 400 + b[m].astype(np.int32) * 20 + c3[m].astype(np.int32)
                    rows.extend([i] * len(c)); cols.extend(c.tolist())
                if L >= 4:
                    a, b, c3, d = s[:-3], s[1:-2], s[2:-1], s[3:]
                    m1 = (a >= 0) & (b >= 0) & (d >= 0)
                    k1 = a[m1].astype(np.uint64) * 400 + b[m1].astype(np.uint64) * 20 + d[m1].astype(np.uint64)
                    h1 = (off_sp1 + ((k1 * np.uint64(2654435761)) & np.uint64(H3 - 1))).astype(np.int32)
                    rows.extend([i] * len(h1)); cols.extend(h1.tolist())
                    m2 = (a >= 0) & (c3 >= 0) & (d >= 0)
                    k2 = a[m2].astype(np.uint64) * 400 + c3[m2].astype(np.uint64) * 20 + d[m2].astype(np.uint64)
                    h2 = (off_sp2 + ((k2 * np.uint64(2246822519)) & np.uint64(H3 - 1))).astype(np.int32)
                    rows.extend([i] * len(h2)); cols.extend(h2.tolist())
        else:
            ncols = n_sp - nc1 - nc2
            for i, (sa, sd) in enumerate(zip(aa_idx, di_idx)):
                L = min(len(sa), len(sd))
                if L >= 1:
                    a, d = sa[:L], sd[:L]
                    m = (a >= 0) & (d >= 0)
                    c = a[m].astype(np.int32) * 20 + d[m].astype(np.int32)
                    rows.extend([i] * len(c)); cols.extend(c.tolist())
                if L >= 2:
                    a0, d0, d1 = sa[:L - 1], sd[:L - 1], sd[1:L]
                    m = (a0 >= 0) & (d0 >= 0) & (d1 >= 0)
                    k = a0[m].astype(np.uint64) * 400 + d0[m].astype(np.uint64) * 20 + d1[m].astype(np.uint64)
                    h = (400 + ((k * np.uint64(2654435761)) & np.uint64(H3 - 1))).astype(np.int32)
                    rows.extend([i] * len(h)); cols.extend(h.tolist())
        mat = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(N, ncols), dtype=np.float32)
        mat.sum_duplicates()
        mat.data = 1.0 + np.log(mat.data)
        return mat

    def apply_idf_norm(mat: sparse.csr_matrix, idf_slice: np.ndarray, wt: float) -> sparse.csr_matrix:
        m = mat @ sparse.diags(idf_slice, format="csr")
        nrm = np.sqrt(np.asarray(m.power(2).sum(axis=1)).ravel())
        nrm[nrm < 1e-12] = 1.0
        return sparse.diags(wt / nrm, format="csr") @ m

    v1 = apply_idf_norm(build_view_raw(1), idf[:nc1], 0.35)
    v2 = apply_idf_norm(build_view_raw(2), idf[nc1:nc1 + nc2], 1.00)
    v3 = apply_idf_norm(build_view_raw(3), idf[nc1 + nc2:], 0.55)
    sp_all = sparse.hstack([v1, v2, v3], format="csr")

    # Dense PSD views using pre-weighted e_aa_w / e_di_w from .benc
    u_di = np.zeros((N, r_di), dtype=np.float32)
    lag_di = [np.zeros((N, r_di * r_di), dtype=np.float32) for _ in range(5)]
    u_aa = np.zeros((N, r_aa), dtype=np.float32)
    lag_aa = [np.zeros((N, r_aa * r_aa), dtype=np.float32) for _ in range(3)]
    j_mat = np.zeros((N, r_aa * r_di), dtype=np.float32)
    for i, (sa, sd) in enumerate(zip(aa_idx, di_idx)):
        md = sd >= 0
        if np.any(md):
            Ed = e_di_w[sd[md]]
            u_di[i] = Ed.mean(axis=0)
            Ld = len(Ed)
            for li, lag in enumerate((1, 2, 3, 4, 5)):
                if Ld > lag:
                    lag_di[li][i] = ((Ed[:-lag].T @ Ed[lag:]) / float(Ld - lag)).ravel()
        ma = sa >= 0
        if np.any(ma):
            Ea = e_aa_w[sa[ma]]
            u_aa[i] = Ea.mean(axis=0)
            La = len(Ea)
            for li, lag in enumerate((1, 2, 3)):
                if La > lag:
                    lag_aa[li][i] = ((Ea[:-lag].T @ Ea[lag:]) / float(La - lag)).ravel()
        L = min(len(sa), len(sd))
        if L > 0:
            mj = (sa[:L] >= 0) & (sd[:L] >= 0)
            if np.any(mj):
                j_mat[i] = ((e_aa_w[sa[:L][mj]].T @ e_di_w[sd[:L][mj]]) / float(mj.sum())).ravel()

    def nblk(X: np.ndarray, wt: float) -> np.ndarray:
        X = np.sign(X) * np.sqrt(np.abs(X) + 1e-12)
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        nrm[nrm < 1e-12] = 1.0
        return (X / nrm) * wt

    dn = np.hstack([nblk(u_di, 0.50)] + [nblk(b, 0.70) for b in lag_di] +
                   [nblk(u_aa, 0.25)] + [nblk(b, 0.30) for b in lag_aa] +
                   [nblk(j_mat, 0.55)]).astype(np.float32)
    dn_nrm = np.linalg.norm(dn, axis=1, keepdims=True)
    dn_nrm[dn_nrm < 1e-12] = 1.0
    dn = (dn / dn_nrm) * 0.90

    Z = (sp_all @ W_sp) + (dn @ W_dn)
    Z = Z - mu[None, :]
    zn = np.linalg.norm(Z, axis=1, keepdims=True)
    zn[zn < 1e-12] = 1.0
    Z = Z / zn
    Z_rot = (Z @ Q_rot).astype(np.float32)
    return Z_rot


def topk_from_scores(sims: np.ndarray, topk: int = 500) -> np.ndarray:
    """Return topk indices per row (excluding self on diagonal)."""
    N = sims.shape[0]
    np.fill_diagonal(sims, -1e9)
    part = np.argpartition(sims, sims.shape[1] - topk, axis=1)[:, sims.shape[1] - topk:]
    rows = np.arange(N)[:, None]
    vals = sims[rows, part]
    order = np.argsort(-vals, axis=1)
    return part[rows, order].astype(np.int32)


def randomized_svd_fit_transform(X_train, X_all, dim: int = 512, n_iter: int = 7, seed: int = 42) -> np.ndarray:
    """
    Exact Halko-Martinsson-Tropp randomized SVD fitted STRICTLY on X_train
    (identical to sklearn TruncatedSVD), returning X_all @ V_train.T of shape (N_all, dim).
    """
    rng = np.random.default_rng(seed)
    n_features = X_train.shape[1]
    n_oversamp = 10
    k = dim + n_oversamp
    Omega = rng.standard_normal((n_features, k)).astype(np.float32)
    Y = np.asarray(X_train @ Omega, dtype=np.float32)
    Q, _ = np.linalg.qr(Y, mode="reduced")
    for _ in range(n_iter):
        Z_tmp = np.asarray(X_train.T @ Q, dtype=np.float32)
        Q_z, _ = np.linalg.qr(Z_tmp, mode="reduced")
        Y = np.asarray(X_train @ Q_z, dtype=np.float32)
        Q, _ = np.linalg.qr(Y, mode="reduced")
    B = np.asarray(Q.T @ X_train, dtype=np.float32)  # (k, n_features)
    _, _, Vt = np.linalg.svd(B, full_matrices=False)
    V_top = Vt[:dim, :].T.copy()  # (n_features, dim)
    return np.asarray(X_all @ V_top, dtype=np.float32)


def run_experiment_a_quantization(ids, aa_idx, di_idx, meta):
    print("\n=== [Exp A] Quantization Losslessness Ablation on SCOPe40 (N=11,211) ===")
    id_to_idx = {d: i for i, d in enumerate(ids)}
    N = len(ids)

    # 1. FP32 embeddings from exact frozen bytefold_d512.benc
    t0 = time.time()
    Z = load_benc_and_embed_fp32(BENC_PATH, aa_idx, di_idx)
    print(f"  Computed exact FP32 embeddings {Z.shape} in {time.time()-t0:.2f}s")

    # Read anchor IDs from scope40_anc1024_4b.cbin to match exact M=1024 anchors
    with open(ANC_PATH, "rb") as f:
        hdr = struct.unpack("<8I", f.read(32))
        ver = hdr[1]
        if ver == 2:
            f.seek(0)
            b = f.read(128)
            n_anc = struct.unpack_from("<Q", b, 24)[0]
            ids_off = struct.unpack_from("<Q", b, 48)[0]
            f.seek(ids_off)
        else:
            n_anc = hdr[2]
        anc_ids = [f.read(32).split(b"\x00", 1)[0].decode("ascii") for _ in range(n_anc)]
    anc_idx = np.array([id_to_idx[a] for a in anc_ids], dtype=np.int32)
    print(f"  Loaded {len(anc_idx)} exact frozen SCOPe40 anchors")

    # FP32 cosine (no CSLS)
    sims_fp32 = Z @ Z.T
    rk_fp32_nocsls = topk_from_scores(sims_fp32.copy(), 500)
    res_fp32_nocsls = eval_scope40_ranked(meta, ids, rk_fp32_nocsls)

    # FP32 cosine + Anchor-CSLS (same M=1024 anchors, k_a=10, alpha=0.5)
    anc_sims = Z[anc_idx] @ Z.T  # (1024, N)
    top10 = np.partition(anc_sims, anc_sims.shape[0] - 10, axis=0)[-10:, :]
    fp32_bias = 0.5 * top10.mean(axis=0)
    rk_fp32_csls = topk_from_scores(sims_fp32 - fp32_bias[None, :], 500)
    res_fp32_csls = eval_scope40_ranked(meta, ids, rk_fp32_csls)

    # C99 4x2-bit runs via compiled bytefold_encode_db + bytefold_cascade_search
    c_results = {}
    with tempfile.TemporaryDirectory(prefix="bf_ablation_") as td:
        td = Path(td)
        q4_cbin = td / "scope40_4b.cbin"
        db2_cbin = td / "scope40_2b.cbin"
        subprocess.run([str(ENC_BIN), str(BENC_PATH), str(AA_FA), str(DI_FA), str(q4_cbin), "4", "-t", "16"],
                       check=True, stdout=subprocess.DEVNULL)
        subprocess.run([str(ENC_BIN), str(BENC_PATH), str(AA_FA), str(DI_FA), str(db2_cbin), "2", str(ANC_PATH), "-t", "16"],
                       check=True, stdout=subprocess.DEVNULL)

        configs = [
            ("4x2_exact_C0_noCSLS", 0, True),
            ("4x2_cascade_C2000_noCSLS", 2000, True),
            ("4x2_cascade_C1000_noCSLS", 1000, True),
            ("4x2_exact_C0_AnchorCSLS", 0, False),
            ("4x2_cascade_C2000_AnchorCSLS", 2000, False),
            ("4x2_cascade_C1000_AnchorCSLS", 1000, False),
        ]
        for name, c_val, no_csls in configs:
            out_tsv = td / f"{name}.tsv"
            cmd = [str(SRC_BIN), str(q4_cbin), str(db2_cbin), str(out_tsv), "500", str(c_val), "-t", "16"]
            if no_csls:
                cmd.append("--disable-csls")
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            rk = parse_c_tsv_to_ranked(out_tsv, id_to_idx, N, 500)
            c_results[name] = eval_scope40_ranked(meta, ids, rk)

    summary = {
        "dataset": "SCOPe40_2.01",
        "n_domains": N,
        "n_anchors": len(anc_idx),
        "methods": {
            "FP32_exact_cosine_noCSLS": res_fp32_nocsls,
            "FP32_exact_cosine_AnchorCSLS": res_fp32_csls,
            **c_results,
        },
    }
    for m, d in summary["methods"].items():
        sf = d["superfamily"]
        fm = d["family"]
        fl = d["fold"]
        print(f"  {m:30s} | SF R@10={sf['R@10']*100:5.2f}% R@100={sf['R@100']*100:5.2f}% R@500={sf['R@500']*100:5.2f}% S1FP={sf['Sens@1stFP']*100:5.2f}% | Fam R@500={fm['R@500']*100:5.2f}% | Fold R@500={fl['R@500']*100:5.2f}%")
    return summary, Z, anc_idx


def run_experiment_b_sf_isolation(ids, aa_idx, di_idx, meta):
    print("\n=== [Exp B] Strict Superfamily-Isolated Generalization Test (80/20 SF Split) ===")
    N = len(ids)
    sfs = [meta[d]["superfamily"] for d in ids]
    unique_sfs = sorted(set(sfs))
    rng = np.random.default_rng(42)
    perm_sfs = rng.permutation(unique_sfs)
    n_test_sf = int(round(len(unique_sfs) * 0.20))
    test_sf_set = set(perm_sfs[:n_test_sf].tolist())
    train_mask = np.array([sf not in test_sf_set for sf in sfs], dtype=bool)
    test_mask = ~train_mask
    print(f"  Unique SFs: {len(unique_sfs)} -> Train SFs: {len(unique_sfs)-n_test_sf} ({train_mask.sum()} doms), Held-Out Test SFs: {n_test_sf} ({test_mask.sum()} doms)")

    # Build raw count matrices ONCE (strictly sequence-only, no corpus stats yet!)
    def raw_tfidf_fit_apply(rows, cols, n_cols, fit_mask):
        mat = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(N, n_cols), dtype=np.float32)
        mat.sum_duplicates()
        mat.data = 1.0 + np.log(mat.data)
        mat_fit = mat[fit_mask]
        n_fit = int(fit_mask.sum())
        df = np.bincount(mat_fit.indices, minlength=n_cols).astype(np.float32)
        idf = np.log((n_fit + 1.0) / (df + 1.0)) + 1.0
        m = mat @ sparse.diags(idf, format="csr")
        nrm = np.sqrt(np.asarray(m.power(2).sum(axis=1)).ravel())
        nrm[nrm < 1e-12] = 1.0
        return sparse.diags(1.0 / nrm, format="csr") @ m

    # Collect raw sparse indices matching build_features.py
    H3 = 4096
    r1, c1 = [], []
    for i, s in enumerate(aa_idx):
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

    r2, c2 = [], []
    off_2m, off_3m, off_sp1, off_sp2 = 192, 1392, 9392, 13488
    for i, s in enumerate(di_idx):
        L = len(s)
        for li, lag in enumerate((1, 2, 3)):
            if L > lag:
                a, b = s[:-lag], s[lag:]; m = (a >= 0) & (b >= 0)
                av, bv = a[m].astype(np.int32), b[m].astype(np.int32)
                rot_a = ((av << lag) | (av >> (5 - lag))) & 31
                bound = (rot_a ^ bv) & 63
                r2.extend([i] * len(bound)); c2.extend((li * 64 + bound).tolist())
                cc = off_2m + li * 400 + (av * 20 + bv)
                r2.extend([i] * len(cc)); c2.extend(cc.tolist())
        if L >= 3:
            a, b, c3 = s[:-2], s[1:-1], s[2:]; m = (a >= 0) & (b >= 0) & (c3 >= 0)
            cc = off_3m + a[m].astype(np.int32) * 400 + b[m].astype(np.int32) * 20 + c3[m].astype(np.int32)
            r2.extend([i] * len(cc)); c2.extend(cc.tolist())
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

    r3, c3 = [], []
    for i, (sa, sd) in enumerate(zip(aa_idx, di_idx)):
        L = min(len(sa), len(sd))
        if L >= 1:
            a, d = sa[:L], sd[:L]; m = (a >= 0) & (d >= 0)
            cc = a[m].astype(np.int32) * 20 + d[m].astype(np.int32)
            r3.extend([i] * len(cc)); c3.extend(cc.tolist())
        if L >= 2:
            a0, d0, d1 = sa[:L - 1], sd[:L - 1], sd[1:L]; m = (a0 >= 0) & (d0 >= 0) & (d1 >= 0)
            k = a0[m].astype(np.uint64) * 400 + d0[m].astype(np.uint64) * 20 + d1[m].astype(np.uint64)
            h = (400 + ((k * np.uint64(2654435761)) & np.uint64(H3 - 1))).astype(np.int32)
            r3.extend([i] * len(h)); c3.extend(h.tolist())

    # Dense PSD views (strictly per-protein from public BLOSUM62 & 3Di matrices, zero corpus fitting)
    mat_di, bg_di = bf.load_sub_matrix(str(MAT3DI))
    mat_aa, bg_aa = bf.load_sub_matrix(str(BLOSUM62))
    e_di = bf.psd_kernel_embedding(mat_di)
    e_aa = bf.psd_kernel_embedding(mat_aa)
    psd_dense = bf.build_psd_kernel_views(aa_idx, di_idx, e_aa, bg_aa, e_di, bg_di)

    def fit_and_eval(fit_mask: np.ndarray, label: str):
        v1 = raw_tfidf_fit_apply(r1, c1, 8992, fit_mask) * 0.35
        v2 = raw_tfidf_fit_apply(r2, c2, 17584, fit_mask) * 1.00
        v3 = raw_tfidf_fit_apply(r3, c3, 4496, fit_mask) * 0.55
        feat = sparse.hstack([v1, v2, v3, sparse.csr_matrix(psd_dense * 0.90)], format="csr")

        Z_proj = randomized_svd_fit_transform(feat[fit_mask], feat, dim=512, n_iter=7, seed=42)
        # Center strictly using fit_mask mean
        mu_fit = Z_proj[fit_mask].mean(axis=0, keepdims=True)
        Z_c = Z_proj - mu_fit
        nrm = np.linalg.norm(Z_c, axis=1, keepdims=True)
        nrm[nrm < 1e-12] = 1.0
        Z_u = Z_c / nrm
        rng_q = np.random.default_rng(42)
        G = rng_q.standard_normal((512, 512)).astype(np.float32)
        Q, R = np.linalg.qr(G)
        Q *= np.sign(np.diag(R))[None, :]
        Z_rot = (Z_u @ Q).astype(np.float32)

        # Sample 1,024 anchors STRICTLY from fit_mask
        rng_a = np.random.default_rng(123)
        fit_indices = np.where(fit_mask)[0]
        anc = rng_a.choice(fit_indices, size=1024, replace=False)

        # Evaluate 4x2-bit exact + Anchor-CSLS (strictly matching C99 bit-serial math)
        q_int, _ = bf.quantize_to_planes(Z_rot, 4)
        db_int, _ = bf.quantize_to_planes(Z_rot, 2)
        qf = q_int.astype(np.float32)
        df = db_int.astype(np.float32)
        anc_sims = qf[anc] @ df.T  # (1024, N)
        top10 = np.partition(anc_sims, anc_sims.shape[0] - 10, axis=0)[-10:, :]
        bias = np.rint(0.5 * top10.mean(axis=0)).astype(np.int32)

        sims_4x2_csls = (qf @ df.T) - bias[None, :].astype(np.float32)
        rk_4x2_csls = topk_from_scores(sims_4x2_csls, 500)
        ev_4x2_csls = eval_scope40_ranked(meta, ids, rk_4x2_csls, query_mask=test_mask)

        # Also evaluate FP32 + Anchor-CSLS on same held-out test SFs
        anc_fp = Z_rot[anc] @ Z_rot.T
        fp_bias = 0.5 * np.partition(anc_fp, anc_fp.shape[0] - 10, axis=0)[-10:, :].mean(axis=0)
        rk_fp_csls = topk_from_scores((Z_rot @ Z_rot.T) - fp_bias[None, :], 500)
        ev_fp_csls = eval_scope40_ranked(meta, ids, rk_fp_csls, query_mask=test_mask)

        print(f"  [{label}] Held-out SF queries ({ev_4x2_csls['superfamily']['n_queries']}): "
              f"4x2+CSLS SF R@10={ev_4x2_csls['superfamily']['R@10']*100:.2f}% "
              f"R@100={ev_4x2_csls['superfamily']['R@100']*100:.2f}% "
              f"R@500={ev_4x2_csls['superfamily']['R@500']*100:.2f}% "
              f"S1FP={ev_4x2_csls['superfamily']['Sens@1stFP']*100:.2f}% | "
              f"FP32+CSLS SF R@500={ev_fp_csls['superfamily']['R@500']*100:.2f}%")
        return {"4x2_AnchorCSLS": ev_4x2_csls, "FP32_AnchorCSLS": ev_fp_csls}

    res_full = fit_and_eval(np.ones(N, dtype=bool), "Full-corpus fit (100% doms)")
    res_iso = fit_and_eval(train_mask, "Train-SF-only fit (80% SFs, 0% test SF overlap)")

    delta_sf_r500 = (res_iso["4x2_AnchorCSLS"]["superfamily"]["R@500"] -
                     res_full["4x2_AnchorCSLS"]["superfamily"]["R@500"]) * 100.0
    print(f"  => Delta (Isolated minus Full) on Held-Out SF R@500: {delta_sf_r500:+.2f} pp")
    return {
        "split_seed": 42,
        "n_unique_sfs": len(unique_sfs),
        "n_train_sfs": len(unique_sfs) - n_test_sf,
        "n_test_sfs": n_test_sf,
        "n_train_domains": int(train_mask.sum()),
        "n_test_domains": int(test_mask.sum()),
        "full_corpus_fit_on_test_sfs": res_full,
        "strict_sf_isolated_fit_on_test_sfs": res_iso,
        "delta_4x2_sf_R500_pp": round(delta_sf_r500, 3),
    }


def run_experiment_c_local_latency(ids, seqs_aa, seqs_di):
    print("\n=== [Exp C] Local CPU Single-Query & Small-Batch Latency (q = 1, 10, 100, 1000) ===")
    cpu_model = ""
    isa_flags = []
    try:
        out = subprocess.check_output(["lscpu"], text=True)
        for line in out.splitlines():
            if line.startswith("Model name:"):
                cpu_model = line.split(":", 1)[1].strip()
            if line.startswith("Flags:"):
                fl = set(line.split(":", 1)[1].split())
                isa_flags = [x for x in ("popcnt", "avx2", "avx512f", "avx512_vpopcntdq") if x in fl]
    except Exception:
        cpu_model = platform.processor()

    results = {
        "cpu_model": cpu_model,
        "cpu_threads_avail": os.cpu_count(),
        "isa_flags": isa_flags,
        "n_db_domains": len(ids),
        "topk": 500,
        "repeats": 5,
        "benchmarks": [],
    }
    print(f"  Host CPU: {cpu_model} ({os.cpu_count()} threads; ISA: {isa_flags})")

    with tempfile.TemporaryDirectory(prefix="bf_lat_") as td:
        td = Path(td)
        db2_cbin = td / "scope40_2b.cbin"
        subprocess.run([str(ENC_BIN), str(BENC_PATH), str(AA_FA), str(DI_FA), str(db2_cbin), "2", str(ANC_PATH), "-t", "16"],
                       check=True, stdout=subprocess.DEVNULL)

        for nq in (1, 10, 100, 1000):
            q_aa = td / f"q{nq}_aa.fa"
            q_di = td / f"q{nq}_3di.fa"
            q_cbin = td / f"q{nq}_4b.cbin"
            out_tsv = td / f"q{nq}_out.tsv"
            with open(q_aa, "w") as fa, open(q_di, "w") as fd:
                for i in range(nq):
                    fa.write(f">{ids[i]}\n{seqs_aa[i]}\n")
                    fd.write(f">{ids[i]}\n{seqs_di[i]}\n")

            for threads in (1, 16):
                for c_val in (0, 2000):
                    enc_ms_list, srch_ms_list, e2e_ms_list = [], [], []
                    # 1 warmup
                    subprocess.run([str(ENC_BIN), str(BENC_PATH), str(q_aa), str(q_di), str(q_cbin), "4", "-t", str(threads)],
                                   check=True, stdout=subprocess.DEVNULL)
                    subprocess.run([str(SRC_BIN), str(q_cbin), str(db2_cbin), str(out_tsv), "500", str(c_val), "-t", str(threads)],
                                   check=True, stdout=subprocess.DEVNULL)
                    for _ in range(5):
                        t0 = time.perf_counter()
                        subprocess.run([str(ENC_BIN), str(BENC_PATH), str(q_aa), str(q_di), str(q_cbin), "4", "-t", str(threads)],
                                       check=True, stdout=subprocess.DEVNULL)
                        t1 = time.perf_counter()
                        subprocess.run([str(SRC_BIN), str(q_cbin), str(db2_cbin), str(out_tsv), "500", str(c_val), "-t", str(threads)],
                                       check=True, stdout=subprocess.DEVNULL)
                        t2 = time.perf_counter()
                        enc_ms_list.append((t1 - t0) * 1000.0)
                        srch_ms_list.append((t2 - t1) * 1000.0)
                        e2e_ms_list.append((t2 - t0) * 1000.0)

                    rec = {
                        "n_queries": nq,
                        "threads": threads,
                        "cascade_C": c_val,
                        "encode_med_ms": round(float(np.median(enc_ms_list)), 2),
                        "search_med_ms": round(float(np.median(srch_ms_list)), 2),
                        "e2e_med_ms": round(float(np.median(e2e_ms_list)), 2),
                        "e2e_sd_ms": round(float(np.std(e2e_ms_list, ddof=1)), 2),
                        "search_ms_per_query": round(float(np.median(srch_ms_list)) / nq, 3),
                        "e2e_ms_per_query": round(float(np.median(e2e_ms_list)) / nq, 3),
                    }
                    results["benchmarks"].append(rec)
                    if c_val == 2000:
                        print(f"  q={nq:4d} t={threads:2d} C={c_val:4d} | enc={rec['encode_med_ms']:6.1f}ms  srch={rec['search_med_ms']:6.1f}ms ({rec['search_ms_per_query']:6.2f}ms/q)  e2e={rec['e2e_med_ms']:6.1f}±{rec['e2e_sd_ms']:4.1f}ms")
    return results


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ids_aa, seqs_aa = bf.read_fasta(str(AA_FA))
    ids_di, seqs_di = bf.read_fasta(str(DI_FA))
    assert ids_aa == ids_di
    meta = load_meta(META_TSV)
    aa_idx = [bf.seq_to_indices(s) for s in seqs_aa]
    di_idx = [bf.seq_to_indices(s) for s in seqs_di]

    exp_a, _, _ = run_experiment_a_quantization(ids_aa, aa_idx, di_idx, meta)
    (OUT_DIR / "quantization_ablation.json").write_text(json.dumps(exp_a, indent=2), encoding="utf-8")

    exp_b = run_experiment_b_sf_isolation(ids_aa, aa_idx, di_idx, meta)
    (OUT_DIR / "sf_isolated_generalization.json").write_text(json.dumps(exp_b, indent=2), encoding="utf-8")

    exp_c = run_experiment_c_local_latency(ids_aa, seqs_aa, seqs_di)
    (OUT_DIR / "local_batch_latency.json").write_text(json.dumps(exp_c, indent=2), encoding="utf-8")

    print(f"\n[DONE] Saved all 3 local ablation JSONs to {OUT_DIR}")


if __name__ == "__main__":
    main()
