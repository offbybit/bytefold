#!/usr/bin/env python3
"""
Deterministic frozen .benc model exporter for ByteFold (d=512, 128 B/protein).

Reproduces the EXACT unsupervised SCOPe40 projection parameters used in
run_phase5.py (L350-402) and run_phase6.py (1M AFDB zero-refit benchmark):
  - Input (read-only): scope40_aa.fasta, scope40_3di.fasta, mat3di.out, blosum62.out
  - Zero label leakage: never reads scope40_meta.tsv
  - Exact pipeline:
      * 3-view TF-IDF (AA w=0.35, 3Di w=1.00, Joint w=0.55)
      * PSD substitution-lag kernels (3Di + BLOSUM62, w=0.90)
      * TruncatedSVD(n_components=512, n_iter=7, random_state=42)
      * Mean centering mu + L2 normalization
      * Random orthogonal rotation Q_rot (dim=512, seed=42)
  - Output: <out_benc> (magic 0x42454E43 "BENC", ~65-78 MB)
"""

import argparse
import hashlib
import os
import struct
import sys
import time
from typing import Tuple

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import build_features as bf  # noqa: E402

BENC_MAGIC = 0x42454E43


def build_view_with_idf(aa_idx_list, di_idx_list):
    """Exact copy of run_phase5.py::build_view_with_idf (Views 1, 2, 3 CSR + IDF)."""
    n_items = len(aa_idx_list)
    H3 = 4096

    def make_csr(rows, cols, n_cols):
        data = np.ones(len(rows), dtype=np.float32)
        mat = sparse.csr_matrix((data, (rows, cols)), shape=(n_items, n_cols), dtype=np.float32)
        mat.sum_duplicates()
        mat.data = 1.0 + np.log(mat.data)
        df = np.bincount(mat.indices, minlength=n_cols).astype(np.float32)
        idf_out = (np.log((n_items + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)
        mat = mat @ sparse.diags(idf_out, format="csr")
        norms = np.sqrt(np.asarray(mat.power(2).sum(axis=1)).ravel())
        norms[norms < 1e-12] = 1.0
        return (sparse.diags(1.0 / norms, format="csr") @ mat).tocsr(), idf_out

    # View 1: AA
    r1, c1 = [], []
    for i, s in enumerate(aa_idx_list):
        L = len(s)
        if L >= 2:
            a, b = s[:-1], s[1:]
            m = (a >= 0) & (b >= 0)
            c = a[m].astype(np.int32) * 20 + b[m].astype(np.int32)
            r1.extend([i] * len(c))
            c1.extend(c.tolist())
        if L >= 3:
            a, b = s[:-2], s[2:]
            m = (a >= 0) & (b >= 0)
            c = 400 + a[m].astype(np.int32) * 20 + b[m].astype(np.int32)
            r1.extend([i] * len(c))
            c1.extend(c.tolist())
        if L >= 4:
            a, b, c3, d = s[:-3], s[1:-2], s[2:-1], s[3:]
            m1 = (a >= 0) & (b >= 0) & (d >= 0)
            k1 = a[m1].astype(np.uint64) * 400 + b[m1].astype(np.uint64) * 20 + d[m1].astype(np.uint64)
            h1 = (800 + ((k1 * np.uint64(2654435761)) & np.uint64(H3 - 1))).astype(np.int32)
            r1.extend([i] * len(h1))
            c1.extend(h1.tolist())
            m2 = (a >= 0) & (c3 >= 0) & (d >= 0)
            k2 = a[m2].astype(np.uint64) * 400 + c3[m2].astype(np.uint64) * 20 + d[m2].astype(np.uint64)
            h2 = (800 + H3 + ((k2 * np.uint64(2246822519)) & np.uint64(H3 - 1))).astype(np.int32)
            r1.extend([i] * len(h2))
            c1.extend(h2.tolist())

    # View 2: 3Di
    r2, c2 = [], []
    for i, s in enumerate(di_idx_list):
        L = len(s)
        for li, lag in enumerate((1, 2, 3)):
            if L > lag:
                a, b = s[:-lag], s[lag:]
                m = (a >= 0) & (b >= 0)
                av, bv = a[m].astype(np.int32), b[m].astype(np.int32)
                rot_a = ((av << lag) | (av >> (5 - lag))) & 31
                c_rot = li * 64 + ((rot_a ^ bv) & 63)
                r2.extend([i] * len(c_rot))
                c2.extend(c_rot.tolist())
                c_2m = 192 + li * 400 + av * 20 + bv
                r2.extend([i] * len(c_2m))
                c2.extend(c_2m.tolist())
        if L >= 3:
            a, b, c3 = s[:-2], s[1:-1], s[2:]
            m = (a >= 0) & (b >= 0) & (c3 >= 0)
            c = 1392 + a[m].astype(np.int32) * 400 + b[m].astype(np.int32) * 20 + c3[m].astype(np.int32)
            r2.extend([i] * len(c))
            c2.extend(c.tolist())
        if L >= 4:
            a, b, c3, d = s[:-3], s[1:-2], s[2:-1], s[3:]
            m1 = (a >= 0) & (b >= 0) & (d >= 0)
            k1 = a[m1].astype(np.uint64) * 400 + b[m1].astype(np.uint64) * 20 + d[m1].astype(np.uint64)
            h1 = (9392 + ((k1 * np.uint64(2654435761)) & np.uint64(H3 - 1))).astype(np.int32)
            r2.extend([i] * len(h1))
            c2.extend(h1.tolist())
            m2 = (a >= 0) & (c3 >= 0) & (d >= 0)
            k2 = a[m2].astype(np.uint64) * 400 + c3[m2].astype(np.uint64) * 20 + d[m2].astype(np.uint64)
            h2 = (9392 + H3 + ((k2 * np.uint64(2246822519)) & np.uint64(H3 - 1))).astype(np.int32)
            r2.extend([i] * len(h2))
            c2.extend(h2.tolist())

    # View 3: Joint
    r3, c3 = [], []
    for i, (sa, sd) in enumerate(zip(aa_idx_list, di_idx_list)):
        L = min(len(sa), len(sd))
        if L >= 1:
            a, d = sa[:L], sd[:L]
            m = (a >= 0) & (d >= 0)
            c = a[m].astype(np.int32) * 20 + d[m].astype(np.int32)
            r3.extend([i] * len(c))
            c3.extend(c.tolist())
        if L >= 2:
            a0, d0, d1 = sa[: L - 1], sd[: L - 1], sd[1:L]
            m = (a0 >= 0) & (d0 >= 0) & (d1 >= 0)
            k = a0[m].astype(np.uint64) * 400 + d0[m].astype(np.uint64) * 20 + d1[m].astype(np.uint64)
            h = (400 + ((k * np.uint64(2654435761)) & np.uint64(H3 - 1))).astype(np.int32)
            r3.extend([i] * len(h))
            c3.extend(h.tolist())

    v1, idf1 = make_csr(r1, c1, 8992)
    v2, idf2 = make_csr(r2, c2, 17584)
    v3, idf3 = make_csr(r3, c3, 4496)
    return v1, v2, v3, (idf1, idf2, idf3)


def make_ortho_q(dim: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((dim, dim)).astype(np.float32)
    Q, R = np.linalg.qr(G)
    Q *= np.sign(np.diag(R))[None, :]
    return Q.astype(np.float32)


def write_benc(
    out_path: str,
    idf_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray],
    e_aa_w: np.ndarray,
    e_di_w: np.ndarray,
    svd_components: np.ndarray,
    mu: np.ndarray,
    Q_rot: np.ndarray,
) -> Tuple[int, int, int, int, int]:
    idf_all = np.concatenate(idf_tuple).astype("<f4")
    n_sp = int(len(idf_all))
    W_all = svd_components.T.astype("<f4")  # (F_total, dim)
    n_dn = int(W_all.shape[0] - n_sp)
    dim = int(W_all.shape[1])
    r_aa = int(e_aa_w.shape[1])
    r_di = int(e_di_w.shape[1])
    W_sp = np.ascontiguousarray(W_all[:n_sp], dtype="<f4")
    W_dn = np.ascontiguousarray(W_all[n_sp:], dtype="<f4")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<6I", BENC_MAGIC, n_sp, n_dn, dim, r_aa, r_di))
        f.write(idf_all.tobytes())
        f.write(np.ascontiguousarray(e_aa_w, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(e_di_w, dtype="<f4").tobytes())
        f.write(W_sp.tobytes())
        f.write(W_dn.tobytes())
        f.write(np.ascontiguousarray(mu.ravel(), dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(Q_rot, dtype="<f4").tobytes())
    return n_sp, n_dn, dim, r_aa, r_di


def main() -> None:
    ap = argparse.ArgumentParser(description="Export frozen SCOPe40 ByteFold .benc model (d=512)")
    ap.add_argument("--data-dir", required=True, help="Directory with scope40_aa.fasta, scope40_3di.fasta, mat3di.out, blosum62.out")
    ap.add_argument("--out", required=True, help="Output .benc path (e.g. models/bytefold_d512.benc)")
    ap.add_argument("--dim", type=int, default=512, help="Projection dimension (default: 512)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for TruncatedSVD and Q_rot (default: 42)")
    args = ap.parse_args()

    aa_fa = os.path.join(args.data_dir, "scope40_aa.fasta")
    di_fa = os.path.join(args.data_dir, "scope40_3di.fasta")
    mat3di_p = os.path.join(args.data_dir, "mat3di.out")
    blosum_p = os.path.join(args.data_dir, "blosum62.out")

    t0 = time.time()
    ids, seqs_aa = bf.read_fasta(aa_fa)
    ids_di, seqs_di = bf.read_fasta(di_fa)
    assert ids == ids_di, "AA and 3Di FASTA IDs do not match"
    print(f"[export_benc] Loaded N={len(ids)} SCOPe40 domains from {args.data_dir}", flush=True)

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

    t_f0 = time.time()
    v1, v2, v3, idf_tuple = build_view_with_idf(aa_idx, di_idx)
    psd = bf.build_psd_kernel_views(aa_idx, di_idx, e_aa, bg_aa, e_di, bg_di)
    feat = sparse.hstack([v1 * 0.35, v2 * 1.00, v3 * 0.55, sparse.csr_matrix(psd * 0.90)], format="csr")
    print(f"[export_benc] Built multi-view matrix {feat.shape} (nnz={feat.nnz:,}) in {time.time() - t_f0:.2f}s", flush=True)

    t_s0 = time.time()
    svd = TruncatedSVD(n_components=args.dim, n_iter=7, random_state=args.seed)
    Z_raw = svd.fit_transform(feat).astype(np.float32)
    print(f"[export_benc] Fitted TruncatedSVD(d={args.dim}, n_iter=7, seed={args.seed}) in {time.time() - t_s0:.2f}s", flush=True)

    mu = Z_raw.mean(axis=0, keepdims=True)
    Q_rot = make_ortho_q(args.dim, seed=args.seed)

    n_sp, n_dn, dim, r_aa, r_di = write_benc(args.out, idf_tuple, e_aa_w, e_di_w, svd.components_, mu, Q_rot)
    fsize = os.path.getsize(args.out)
    sha = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
    print(
        f"[export_benc] Exported {args.out}: size={fsize:,} bytes ({fsize / (1024*1024):.2f} MiB), "
        f"header=(magic=0x{BENC_MAGIC:08X}, n_sp={n_sp}, n_dn={n_dn}, dim={dim}, r_aa={r_aa}, r_di={r_di}), "
        f"sha256={sha}, total={time.time() - t0:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
