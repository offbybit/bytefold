#!/usr/bin/env python3
"""
Strictly Unsupervised Multi-View Feature Builder & Bit-Plane Packer for biobit/exp01_3di.

ZERO LEAKAGE GUARANTEE:
  - This script NEVER reads scope40_meta.tsv or any SCOPe class/fold/superfamily/family labels.
  - All IDF weights, substitution matrix PSD kernels, SVD projections, feature centering,
    and CSLS Hubness biases are computed strictly unsupervised from AA + 3Di sequences.

Supports versions:
  - v0_aa       : View 1 (AA spaced seeds + 2-mers) only
  - v0_3di      : View 2 (3Di rotational binding + n-grams + spaced seeds) only
  - v0_multi    : Views 1 + 2 + 3 (AA + 3Di + AA×3Di joint)
  - v1_psd      : v0_multi + Official Foldseek 3Di & BLOSUM62 PSD substitution kernel views
  - v2_hub      : v1_psd + Unsupervised centering + CSLS integer db_bias[j] Hubness suppression
"""

import argparse
import os
import struct
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

AA_ALPH = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {c: i for i, c in enumerate(AA_ALPH)}
BIOBIT_MAGIC = 0x42494F42
BIOBIT_ID_LEN = 32


def read_fasta(path: str) -> Tuple[List[str], List[str]]:
    ids, seqs = [], []
    cur_id, buf = None, []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    ids.append(cur_id)
                    seqs.append("".join(buf).upper())
                cur_id = line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
        if cur_id is not None:
            ids.append(cur_id)
            seqs.append("".join(buf).upper())
    return ids, seqs


def load_sub_matrix(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parse Foldseek/MMseqs2 substitution matrix (.out) for standard 20 letters.
    Returns (S_20x20, bg_freq_20).
    """
    bg_freq = np.full(20, 0.05, dtype=np.float64)
    col_letters = None
    mat = np.zeros((20, 20), dtype=np.float64)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("# Background"):
                parts = s.split(":")[1].strip().split()
                if len(parts) >= 20:
                    bg_freq = np.array([float(x) for x in parts[:20]], dtype=np.float64)
                    bg_freq /= bg_freq.sum()
                continue
            if s.startswith("#"):
                continue
            parts = s.split()
            if col_letters is None:
                col_letters = parts
                continue
            row_ch = parts[0]
            if row_ch not in AA_TO_IDX:
                continue
            ri = AA_TO_IDX[row_ch]
            for j, ch in enumerate(col_letters):
                if ch in AA_TO_IDX and (j + 1) < len(parts):
                    mat[ri, AA_TO_IDX[ch]] = float(parts[j + 1])
    return mat, bg_freq


def psd_kernel_embedding(mat: np.ndarray) -> np.ndarray:
    """
    Symmetrize S = 0.5*(M + M^T), eigendecompose, truncate negative eigenvalues,
    and return PSD kernel embedding E = U * sqrt(max(lambda, 0)) of shape (20, r).
    """
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    pos = eigvals > 1e-8
    emb = eigvecs[:, pos] * np.sqrt(eigvals[pos])[None, :]
    return emb.astype(np.float32)


def seq_to_indices(seq: str) -> np.ndarray:
    return np.array([AA_TO_IDX.get(c, -1) for c in seq], dtype=np.int16)


def tfidf_l2_csr(rows: List[int], cols: List[int], n_items: int, n_cols: int) -> sparse.csr_matrix:
    """Build sublinear TF-IDF matrix (strictly unsupervised) and L2-normalize each row."""
    data = np.ones(len(rows), dtype=np.float32)
    mat = sparse.csr_matrix((data, (rows, cols)), shape=(n_items, n_cols), dtype=np.float32)
    mat.sum_duplicates()
    # Sublinear TF: 1 + log(tf)
    mat.data = 1.0 + np.log(mat.data)
    # Unsupervised IDF: log((N + 1) / (df + 1)) + 1
    df = np.bincount(mat.indices, minlength=n_cols).astype(np.float32)
    idf = np.log((n_items + 1.0) / (df + 1.0)) + 1.0
    mat = mat @ sparse.diags(idf, format="csr")
    # Row L2 normalization
    norms = np.sqrt(np.asarray(mat.power(2).sum(axis=1)).ravel())
    norms[norms < 1e-12] = 1.0
    mat = sparse.diags(1.0 / norms, format="csr") @ mat
    return mat.tocsr()


def build_view1_aa(aa_idx_list: List[np.ndarray]) -> sparse.csr_matrix:
    """
    View 1: AA spaced seeds (1101, 1011) + contiguous 2-mers (11) + 101 spaced 2-mers.
    Uses exact indexing for 2-mers (400+400) and deterministic hashing (4096) for 3-mers.
    """
    n_items = len(aa_idx_list)
    H3 = 4096
    n_cols = 400 + 400 + H3 + H3
    rows, cols = [], []
    for i, s in enumerate(aa_idx_list):
        L = len(s)
        # 11 (contiguous 2-mers)
        if L >= 2:
            a, b = s[:-1], s[1:]
            m = (a >= 0) & (b >= 0)
            c = (a[m].astype(np.int32) * 20 + b[m].astype(np.int32))
            rows.extend([i] * len(c))
            cols.extend(c.tolist())
        # 101 (spaced 2-mers)
        if L >= 3:
            a, b = s[:-2], s[2:]
            m = (a >= 0) & (b >= 0)
            c = 400 + (a[m].astype(np.int32) * 20 + b[m].astype(np.int32))
            rows.extend([i] * len(c))
            cols.extend(c.tolist())
        # 1101 and 1011 spaced 3-mers
        if L >= 4:
            a, b, c3, d = s[:-3], s[1:-2], s[2:-1], s[3:]
            m1 = (a >= 0) & (b >= 0) & (d >= 0)
            k1 = (a[m1].astype(np.uint64) * 400 + b[m1].astype(np.uint64) * 20 + d[m1].astype(np.uint64))
            h1 = (800 + ((k1 * np.uint64(2654435761)) & np.uint64(H3 - 1))).astype(np.int32)
            rows.extend([i] * len(h1))
            cols.extend(h1.tolist())

            m2 = (a >= 0) & (c3 >= 0) & (d >= 0)
            k2 = (a[m2].astype(np.uint64) * 400 + c3[m2].astype(np.uint64) * 20 + d[m2].astype(np.uint64))
            h2 = (800 + H3 + ((k2 * np.uint64(2246822519)) & np.uint64(H3 - 1))).astype(np.int32)
            rows.extend([i] * len(h2))
            cols.extend(h2.tolist())
    return tfidf_l2_csr(rows, cols, n_items, n_cols)


def build_view2_3di(di_idx_list: List[np.ndarray]) -> sparse.csr_matrix:
    """
    View 2: 3Di short-window rotational binding (R(A) ^ B) + contiguous 2/3-mers + spaced seeds.
    Exact 2-mers (lag 1,2,3 -> 3*400) + rotational binding (3*64) + exact 3-mers (8000) +
    spaced 3-mers 1101 & 1011 (hashed 4096 each).
    """
    n_items = len(di_idx_list)
    H3 = 4096
    off_rot = 0
    off_2m = 3 * 64
    off_3m = off_2m + 3 * 400
    off_sp1 = off_3m + 8000
    off_sp2 = off_sp1 + H3
    n_cols = off_sp2 + H3

    rows, cols = [], []
    for i, s in enumerate(di_idx_list):
        L = len(s)
        # Short-window rotational binding R_k(A) ^ B for lags 1, 2, 3 (5-bit rotation)
        for lag_idx, lag in enumerate((1, 2, 3)):
            if L > lag:
                a, b = s[:-lag], s[lag:]
                m = (a >= 0) & (b >= 0)
                av = a[m].astype(np.int32)
                bv = b[m].astype(np.int32)
                # 5-bit circular rotation of A XOR B
                rot_a = ((av << lag) | (av >> (5 - lag))) & 31
                bound = (rot_a ^ bv) & 63
                c_rot = off_rot + lag_idx * 64 + bound
                rows.extend([i] * len(c_rot))
                cols.extend(c_rot.tolist())

                c_2m = off_2m + lag_idx * 400 + (av * 20 + bv)
                rows.extend([i] * len(c_2m))
                cols.extend(c_2m.tolist())
        # Contiguous 3Di 3-mers (111, exact 8000 vocab)
        if L >= 3:
            a, b, c3 = s[:-2], s[1:-1], s[2:]
            m = (a >= 0) & (b >= 0) & (c3 >= 0)
            c = off_3m + (a[m].astype(np.int32) * 400 + b[m].astype(np.int32) * 20 + c3[m].astype(np.int32))
            rows.extend([i] * len(c))
            cols.extend(c.tolist())
        # Spaced 3Di seeds 1101 and 1011
        if L >= 4:
            a, b, c3, d = s[:-3], s[1:-2], s[2:-1], s[3:]
            m1 = (a >= 0) & (b >= 0) & (d >= 0)
            k1 = (a[m1].astype(np.uint64) * 400 + b[m1].astype(np.uint64) * 20 + d[m1].astype(np.uint64))
            h1 = (off_sp1 + ((k1 * np.uint64(2654435761)) & np.uint64(H3 - 1))).astype(np.int32)
            rows.extend([i] * len(h1))
            cols.extend(h1.tolist())

            m2 = (a >= 0) & (c3 >= 0) & (d >= 0)
            k2 = (a[m2].astype(np.uint64) * 400 + c3[m2].astype(np.uint64) * 20 + d[m2].astype(np.uint64))
            h2 = (off_sp2 + ((k2 * np.uint64(2246822519)) & np.uint64(H3 - 1))).astype(np.int32)
            rows.extend([i] * len(h2))
            cols.extend(h2.tolist())
    return tfidf_l2_csr(rows, cols, n_items, n_cols)


def build_view3_joint(
    aa_idx_list: List[np.ndarray], di_idx_list: List[np.ndarray]
) -> sparse.csr_matrix:
    """
    View 3: Same-position (AA[i], 3Di[i]) joint pairs (400 exact) +
    short-range joint pairs (AA[i], 3Di[i], 3Di[i+1]) (hashed 4096).
    """
    n_items = len(aa_idx_list)
    H_J = 4096
    n_cols = 400 + H_J
    rows, cols = [], []
    for i, (sa, sd) in enumerate(zip(aa_idx_list, di_idx_list)):
        L = min(len(sa), len(sd))
        if L >= 1:
            a, d = sa[:L], sd[:L]
            m = (a >= 0) & (d >= 0)
            c = a[m].astype(np.int32) * 20 + d[m].astype(np.int32)
            rows.extend([i] * len(c))
            cols.extend(c.tolist())
        if L >= 2:
            a0, d0, d1 = sa[: L - 1], sd[: L - 1], sd[1:L]
            m = (a0 >= 0) & (d0 >= 0) & (d1 >= 0)
            k = a0[m].astype(np.uint64) * 400 + d0[m].astype(np.uint64) * 20 + d1[m].astype(np.uint64)
            h = (400 + ((k * np.uint64(2654435761)) & np.uint64(H_J - 1))).astype(np.int32)
            rows.extend([i] * len(h))
            cols.extend(h.tolist())
    return tfidf_l2_csr(rows, cols, n_items, n_cols)


def build_psd_kernel_views(
    aa_idx_list: List[np.ndarray],
    di_idx_list: List[np.ndarray],
    e_aa: np.ndarray,
    bg_aa: np.ndarray,
    e_di: np.ndarray,
    bg_di: np.ndarray,
) -> np.ndarray:
    """
    v1: Non-orthogonal substitution matrix PSD kernel views.
    Computes inverse-background-weighted PSD tensor lag-kernels:
      - 3Di PSD unigram + lags 1..5 (outer products e_di(a_i) ⊗ e_di(a_{i+lag}))
      - AA PSD unigram + lags 1..3 (outer products e_aa(b_i) ⊗ e_aa(b_{i+lag}))
      - AA × 3Di PSD joint outer product e_aa(b_i) ⊗ e_di(a_i)
    Each sub-block is power-normalized (signed sqrt) and L2-normalized.
    """
    n_items = len(di_idx_list)
    r_di = e_di.shape[1]
    r_aa = e_aa.shape[1]
    # Inverse sqrt background weighting suppresses ubiquitous 'V' (21.6%) helix noise
    w_di = (1.0 / np.sqrt(np.maximum(bg_di, 1e-4))).astype(np.float32)
    w_aa = (1.0 / np.sqrt(np.maximum(bg_aa, 1e-4))).astype(np.float32)

    e_di_w = e_di * w_di[:, None]
    e_aa_w = e_aa * w_aa[:, None]

    di_lags = (1, 2, 3, 4, 5)
    aa_lags = (1, 2, 3)

    blocks = []
    # 3Di unigram
    u_di = np.zeros((n_items, r_di), dtype=np.float32)
    # 3Di lag outer products
    lag_di = [np.zeros((n_items, r_di * r_di), dtype=np.float32) for _ in di_lags]
    # AA unigram
    u_aa = np.zeros((n_items, r_aa), dtype=np.float32)
    # AA lag outer products
    lag_aa = [np.zeros((n_items, r_aa * r_aa), dtype=np.float32) for _ in aa_lags]
    # Joint AA x 3Di outer product
    j_mat = np.zeros((n_items, r_aa * r_di), dtype=np.float32)

    for i, (sa, sd) in enumerate(zip(aa_idx_list, di_idx_list)):
        # 3Di
        md = sd >= 0
        if np.any(md):
            Ed = e_di_w[sd[md]]
            u_di[i] = Ed.mean(axis=0)
            Ld = len(Ed)
            for li, lag in enumerate(di_lags):
                if Ld > lag:
                    cov = (Ed[:-lag].T @ Ed[lag:]) / float(Ld - lag)
                    lag_di[li][i] = cov.ravel()
        # AA
        ma = sa >= 0
        if np.any(ma):
            Ea = e_aa_w[sa[ma]]
            u_aa[i] = Ea.mean(axis=0)
            La = len(Ea)
            for li, lag in enumerate(aa_lags):
                if La > lag:
                    cov = (Ea[:-lag].T @ Ea[lag:]) / float(La - lag)
                    lag_aa[li][i] = cov.ravel()
        # Joint
        L = min(len(sa), len(sd))
        if L > 0:
            mj = (sa[:L] >= 0) & (sd[:L] >= 0)
            if np.any(mj):
                Ea_j = e_aa_w[sa[:L][mj]]
                Ed_j = e_di_w[sd[:L][mj]]
                j_mat[i] = ((Ea_j.T @ Ed_j) / float(len(Ea_j))).ravel()

    def norm_block(X: np.ndarray, weight: float) -> np.ndarray:
        # Signed square-root (power normalization) reduces burstiness
        X = np.sign(X) * np.sqrt(np.abs(X) + 1e-12)
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        nrm[nrm < 1e-12] = 1.0
        return (X / nrm) * weight

    blocks.append(norm_block(u_di, 0.50))
    for blk in lag_di:
        blocks.append(norm_block(blk, 0.70))
    blocks.append(norm_block(u_aa, 0.25))
    for blk in lag_aa:
        blocks.append(norm_block(blk, 0.30))
    blocks.append(norm_block(j_mat, 0.55))

    dense_psd = np.hstack(blocks).astype(np.float32)
    nrm = np.linalg.norm(dense_psd, axis=1, keepdims=True)
    nrm[nrm < 1e-12] = 1.0
    return dense_psd / nrm


def project_and_rotate(
    feat_matrix, dim: int, center: bool = False, seed: int = 42
) -> np.ndarray:
    """
    Unsupervised TruncatedSVD(dim) + optional corpus centering + random orthogonal rotation
    (equalizes coordinate variance across all D dims for optimal ultra-low-bit quantization).
    Returns L2-normalized FP32 matrix Z of shape (N, dim).
    """
    svd = TruncatedSVD(n_components=dim, n_iter=7, random_state=seed)
    Z = svd.fit_transform(feat_matrix).astype(np.float32)

    if center:
        Z = Z - Z.mean(axis=0, keepdims=True)

    # L2 normalize before orthogonal rotation (rotation preserves inner products & L2 norms!)
    nrm = np.linalg.norm(Z, axis=1, keepdims=True)
    nrm[nrm < 1e-12] = 1.0
    Z = Z / nrm

    # Random orthogonal matrix via QR (variance equalization across dimensions)
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((dim, dim)).astype(np.float32)
    Q, R = np.linalg.qr(G)
    # Deterministic sign convention
    Q *= np.sign(np.diag(R))[None, :]
    Z_rot = Z @ Q
    return Z_rot.astype(np.float32)


def quantize_to_planes(Z: np.ndarray, n_bits: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Symmetric mid-riser quantizer matching C99 bit-serial convention:
      v in [0, 2^b - 1], signed odd value s = 2*v - (2^b - 1).
    Returns:
      - q_int: (N, D) int32 centered signed integers s_d
      - planes: (N, n_bits, D // 64) uint64 bit-planes (LSB plane 0 .. MSB plane b-1)
    """
    N, D = Z.shape
    assert D % 64 == 0
    W = D // 64
    sigma = 1.0 / np.sqrt(float(D))

    if n_bits == 1:
        v = (Z >= 0.0).astype(np.uint8)
    else:
        # Optimal Gaussian clip radius for uniform mid-riser quantization
        clip_sigma = {2: 2.0, 4: 3.0, 6: 3.5}.get(n_bits, 3.0)
        limit = clip_sigma * sigma
        levels = 1 << n_bits
        scaled = (np.clip(Z, -limit, limit) + limit) / (2.0 * limit) * levels
        v = np.clip(np.floor(scaled), 0, levels - 1).astype(np.uint8)

    s_int = (v.astype(np.int32) << 1) - ((1 << n_bits) - 1)

    # Pack into uint64 bit-planes: bit 0 is LSB of each uint64 word (little-endian bitorder)
    planes = np.zeros((N, n_bits, W), dtype=np.uint64)
    bit_weights = (np.uint64(1) << np.arange(64, dtype=np.uint64))
    for p in range(n_bits):
        bits_p = ((v >> p) & 1).reshape(N, W, 64).astype(np.uint64)
        planes[:, p, :] = np.sum(bits_p * bit_weights[None, None, :], axis=2, dtype=np.uint64)
    return s_int, planes


def compute_csls_bias_int(
    q_int: np.ndarray, db_int: np.ndarray, k_hub: int = 20, alpha: float = 0.5
) -> np.ndarray:
    """
    Strictly unsupervised CSLS background bias in quantized integer score space:
      db_bias[j] = round(alpha * mean_{m in topK_neighbors(j)} score_int(m, j))
    """
    N = db_int.shape[0]
    # Compute in float32 matrix multiply (exact for int32 values up to 2^24)
    qf = q_int.astype(np.float32)
    df = db_int.astype(np.float32)
    # Chunked column-wise top-K to keep memory low
    bias = np.zeros(N, dtype=np.int32)
    chunk = 1024
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        # sims[m, c] = score(query m, db start+c)
        sims = qf @ df[start:end].T
        # Exclude self-similarity
        for c in range(end - start):
            sims[start + c, c] = -1e30
        topk_vals = np.partition(sims, N - k_hub, axis=0)[N - k_hub :, :]
        mean_k = topk_vals.mean(axis=0)
        bias[start:end] = np.rint(alpha * mean_k).astype(np.int32)
    return bias


def write_bbin(
    out_path: str,
    ids: List[str],
    dim: int,
    q_bits: int,
    db_bits: int,
    q_planes: np.ndarray,
    db_planes: np.ndarray,
    db_bias: Optional[np.ndarray] = None,
) -> None:
    N = len(ids)
    has_bias = 1 if db_bias is not None else 0
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(
            struct.pack(
                "<8I",
                BIOBIT_MAGIC,
                1,
                N,
                dim,
                q_bits,
                db_bits,
                has_bias,
                0,
            )
        )
        for did in ids:
            b = did.encode("ascii")[: BIOBIT_ID_LEN - 1]
            f.write(b + b"\x00" * (BIOBIT_ID_LEN - len(b)))
        if has_bias:
            f.write(db_bias.astype("<i4").tobytes())
        f.write(q_planes.astype("<u8").tobytes())
        f.write(db_planes.astype("<u8").tobytes())


def export_fp32_upper_bound(
    Z: np.ndarray,
    ids: List[str],
    out_tsv: str,
    topk: int = 500,
    use_csls: bool = False,
    k_hub: int = 20,
    alpha: float = 0.5,
) -> None:
    """Diagnostic FP32 cosine (or cosine + CSLS) upper bound Top-K exporter."""
    N = Z.shape[0]
    os.makedirs(os.path.dirname(os.path.abspath(out_tsv)), exist_ok=True)
    # Normalize rows to unit norm
    nrm = np.linalg.norm(Z, axis=1, keepdims=True)
    nrm[nrm < 1e-12] = 1.0
    U = (Z / nrm).astype(np.float32)

    db_hub = np.zeros(N, dtype=np.float32)
    if use_csls:
        chunk = 1024
        for start in range(0, N, chunk):
            end = min(start + chunk, N)
            sims = U @ U[start:end].T
            for c in range(end - start):
                sims[start + c, c] = -1e9
            tk = np.partition(sims, N - k_hub, axis=0)[N - k_hub :, :]
            db_hub[start:end] = alpha * tk.mean(axis=0)

    chunk = 512
    with open(out_tsv, "w", encoding="utf-8") as f:
        for start in range(0, N, chunk):
            end = min(start + chunk, N)
            sims = U[start:end] @ U.T
            if use_csls:
                sims -= db_hub[None, :]
            for r in range(end - start):
                sims[r, start + r] = -1e9
            idx_part = np.argpartition(sims, N - topk, axis=1)[:, N - topk :]
            for r in range(end - start):
                row_idx = idx_part[r]
                row_sc = sims[r, row_idx]
                order = np.argsort(-row_sc)
                qid = ids[start + r]
                for oi in order:
                    tid = ids[row_idx[oi]]
                    f.write(f"{qid}\t{tid}\t{row_sc[oi]:.6f}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unsupervised feature builder & bit-plane packer.")
    parser.add_argument("--aa-fasta", required=True)
    parser.add_argument("--di-fasta", required=True)
    parser.add_argument("--mat3di", default="")
    parser.add_argument("--blosum62", default="")
    parser.add_argument(
        "--version",
        required=True,
        choices=["v0_aa", "v0_3di", "v0_multi", "v1_psd", "v2_hub"],
    )
    parser.add_argument("--budget-bytes", type=int, required=True, choices=[64, 128])
    parser.add_argument("--q-bits", type=int, default=2)
    parser.add_argument("--db-bits", type=int, default=2)
    parser.add_argument("--out-bbin", required=True)
    parser.add_argument("--out-fp32-tsv", default="")
    parser.add_argument("--csls-k", type=int, default=20)
    parser.add_argument("--csls-alpha", type=float, default=0.5)
    args = parser.parse_args()

    t0 = time.time()
    ids_aa, seqs_aa = read_fasta(args.aa_fasta)
    ids_di, seqs_di = read_fasta(args.di_fasta)
    assert ids_aa == ids_di, "AA and 3Di FASTA IDs must match 1-to-1"
    N = len(ids_aa)

    # DB dimension D is strictly fixed by budget_bytes and db_bits:
    #   D = (budget_bytes * 8) / db_bits
    dim = (args.budget_bytes * 8) // args.db_bits
    assert dim % 64 == 0, f"dim={dim} must be a multiple of 64"

    aa_idx = [seq_to_indices(s) for s in seqs_aa]
    di_idx = [seq_to_indices(s) for s in seqs_di]

    if args.version == "v0_aa":
        feat = build_view1_aa(aa_idx)
    elif args.version == "v0_3di":
        feat = build_view2_3di(di_idx)
    elif args.version == "v0_multi":
        v1 = build_view1_aa(aa_idx) * 0.35
        v2 = build_view2_3di(di_idx) * 1.00
        v3 = build_view3_joint(aa_idx, di_idx) * 0.55
        feat = sparse.hstack([v1, v2, v3], format="csr")
    elif args.version in ("v1_psd", "v2_hub"):
        if not args.mat3di or not args.blosum62:
            raise ValueError("--mat3di and --blosum62 are required for v1_psd / v2_hub")
        v1 = build_view1_aa(aa_idx) * 0.35
        v2 = build_view2_3di(di_idx) * 1.00
        v3 = build_view3_joint(aa_idx, di_idx) * 0.55
        mat_di, bg_di = load_sub_matrix(args.mat3di)
        mat_aa, bg_aa = load_sub_matrix(args.blosum62)
        e_di = psd_kernel_embedding(mat_di)
        e_aa = psd_kernel_embedding(mat_aa)
        psd_dense = build_psd_kernel_views(aa_idx, di_idx, e_aa, bg_aa, e_di, bg_di)
        feat = sparse.hstack([v1, v2, v3, sparse.csr_matrix(psd_dense * 0.90)], format="csr")
    else:
        raise ValueError(args.version)

    use_center = args.version == "v2_hub"
    Z = project_and_rotate(feat, dim=dim, center=use_center, seed=42)

    q_int, q_planes = quantize_to_planes(Z, args.q_bits)
    if args.db_bits == args.q_bits:
        db_int, db_planes = q_int, q_planes
    else:
        db_int, db_planes = quantize_to_planes(Z, args.db_bits)

    db_bias = None
    if args.version == "v2_hub":
        db_bias = compute_csls_bias_int(q_int, db_int, k_hub=args.csls_k, alpha=args.csls_alpha)

    write_bbin(
        args.out_bbin,
        ids_aa,
        dim=dim,
        q_bits=args.q_bits,
        db_bits=args.db_bits,
        q_planes=q_planes,
        db_planes=db_planes,
        db_bias=db_bias,
    )
    print(
        f"[build_features] version={args.version} budget={args.budget_bytes}B "
        f"D={dim} q={args.q_bits}b db={args.db_bits}b bias={db_bias is not None} "
        f"-> {args.out_bbin} ({time.time() - t0:.1f}s)"
    )

    if args.out_fp32_tsv:
        t1 = time.time()
        export_fp32_upper_bound(
            Z,
            ids_aa,
            args.out_fp32_tsv,
            topk=500,
            use_csls=(args.version == "v2_hub"),
            k_hub=args.csls_k,
            alpha=args.csls_alpha,
        )
        print(f"[build_features] FP32 upper bound -> {args.out_fp32_tsv} ({time.time() - t1:.1f}s)")


if __name__ == "__main__":
    main()
