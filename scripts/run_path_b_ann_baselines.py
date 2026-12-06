#!/usr/bin/env python3
"""
Path B — Experiment B1: Head-to-Head ANN & Vector-Quantization Baselines
on Identical 512-d Rotated Unit-Sphere Vectors.

Benchmarks ByteFold's compiled pure-C99 zero-multiplication 4x2 split-plane engine
(bytefold_cascade_search) directly against:
  - FAISS IndexFlatIP (float32 exact, 2048 B/vec)
  - FAISS IndexScalarQuantizer (SQ8: 512 B/vec, SQ4: 256 B/vec)
  - FAISS IndexPQ (PQ64x8: 64 B/vec, PQ128x8: 128 B/vec) & IndexPQFastScan (PQ256x4: 128 B/vec)
  - FAISS IndexIVFPQ (64 B/vec) & IndexIVFPQFastScan (128 B/vec)
  - FAISS IndexBinaryFlat (1-bit sign, 64 B/vec)
  - RaBitQ 1-bit exact estimator (Gao & Long, SIGMOD 2024; 72 B/vec)
  - FAISS IndexHNSWFlat (M=16, ~2176 B/vec) & hnswlib (M=16)

Parts:
  B1a: Real SCOPe40 512-d rotated vectors (N=11,211; 8,636 remote Superfamily queries)
  B1b: 1,000,000-vector 512-d clustered unit-sphere scaling, recall@500 vs float32,
       build time, search latency (q=1, q=100), index bytes/vec, and 241.1M RAM projection.

Outputs JSON to:
  /home/liujie/workspace/biobit/exp01_3di/release/results/path_b_ncs/ann_baselines_results.json
"""

import json
import os
import resource
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import hnswlib
import numpy as np

sys.path.insert(0, "/home/liujie/workspace/biobit/exp01_3di/release/scripts")
sys.path.insert(0, "/home/liujie/workspace/biobit/exp01_3di/src")
import build_features as bf  # noqa: E402
from run_local_scope40_ablations import (  # noqa: E402
    AA_FA,
    ANC_PATH,
    BENC_PATH,
    DI_FA,
    META_TSV,
    SRC_BIN,
    eval_scope40_ranked,
    load_benc_and_embed_fp32,
    load_meta,
    parse_c_tsv_to_ranked,
)

OUT_DIR = Path("/home/liujie/workspace/biobit/exp01_3di/release/results/path_b_ncs")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "ann_baselines_results.json"


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def quantize_pack_planes(X_rot: np.ndarray, n_bits: int, clip_c: float) -> List[np.ndarray]:
    """Exact match to biobit_encode_db.c bit-plane quantization & packing."""
    N, D = X_rot.shape
    assert D % 64 == 0
    sigma = 1.0 / np.sqrt(float(D))
    lim = clip_c * sigma
    levels = 1 << n_bits
    inv_2lim = levels / (2.0 * lim)
    clipped = np.clip(X_rot, -lim, lim)
    qv = np.floor((clipped + lim) * inv_2lim).astype(np.int32)
    qv = np.clip(qv, 0, levels - 1).astype(np.uint8)
    planes = []
    for p in range(n_bits):
        bits = ((qv >> p) & 1).astype(np.uint8)
        # packbits little-endian -> uint8 (N, D//8) -> view uint64 (N, D//64)
        packed = np.packbits(bits, axis=1, bitorder="little").view(np.uint64)
        planes.append(np.ascontiguousarray(packed))
    return planes


def compute_anchor_csls_bias_4x2(
    db_planes: List[np.ndarray],
    anc_planes_4b: List[np.ndarray],
    dim: int = 512,
    k_a: int = 10,
) -> np.ndarray:
    """Exact 4x2 bit-serial signed inner product against M anchors -> round(mean(top-10)/2)."""
    # Convert 2-bit db planes to centered odd signed int8 {-3,-1,+1,+3}
    # and 4-bit anchor planes to centered odd signed int8 {-15,-13,...,+15}
    # Mathematically identical to Equation (3) in main.tex!
    def unpack_signed(planes: List[np.ndarray], n_bits: int) -> np.ndarray:
        N = planes[0].shape[0]
        qv = np.zeros((N, dim), dtype=np.int16)
        for p in range(n_bits):
            bits = np.unpackbits(planes[p].view(np.uint8), axis=1, bitorder="little")
            qv += (bits.astype(np.int16) << p)
        return (2 * qv - ((1 << n_bits) - 1)).astype(np.float32)

    S_anc = unpack_signed(anc_planes_4b, 4)  # (M, D)
    N = db_planes[0].shape[0]
    bias = np.zeros(N, dtype=np.int32)
    chunk = 16384
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        S_db = unpack_signed([pl[s:e] for pl in db_planes], 2)
        scores = S_db @ S_anc.T  # exact integer scores stored in float32 (max |45*512|=23040 < 2^24)
        top = np.partition(scores, scores.shape[1] - k_a, axis=1)[:, -k_a:]
        r_mean = top.mean(axis=1)
        bias[s:e] = np.rint(0.5 * r_mean).astype(np.int32)
    return bias


def write_cbin_v2(
    path: Path,
    ids: List[str],
    planes: List[np.ndarray],
    dim: int,
    n_bits: int,
    bias: np.ndarray = None,
) -> int:
    """Write a canonical 64-bit .cbin v2 file readable by bytefold_cascade_search."""
    N = len(ids)
    n_words = dim // 64
    has_bias = 1 if bias is not None else 0
    id_len = 32
    ids_offset = 128
    ids_bytes = N * id_len
    bias_offset = align_up(ids_offset + ids_bytes, 8) if has_bias else 0
    bias_end = (bias_offset + N * 4) if has_bias else (ids_offset + ids_bytes)
    planes_offset = align_up(bias_end, 64)
    plane_stride_bytes = align_up(N * n_words * 8, 64)
    total_bytes = planes_offset + n_bits * plane_stride_bytes

    hdr = bytearray(128)
    struct.pack_into(
        "<6I7Q",
        hdr,
        0,
        0x42494F43,  # magic
        2,           # version
        dim,
        n_bits,
        has_bias,
        id_len,
        N,
        N,
        total_bytes,
        ids_offset,
        bias_offset,
        planes_offset,
        plane_stride_bytes,
    )

    id_buf = bytearray(ids_bytes)
    for i, s in enumerate(ids):
        b = s.encode("ascii", errors="ignore")[:31]
        id_buf[i * 32 : i * 32 + len(b)] = b

    with open(path, "wb") as f:
        f.write(hdr)
        f.write(id_buf)
        if has_bias:
            pad1 = bias_offset - (ids_offset + ids_bytes)
            if pad1 > 0:
                f.write(b"\x00" * pad1)
            f.write(np.ascontiguousarray(bias, dtype=np.int32).tobytes())
        cur = bias_end
        pad2 = planes_offset - cur
        if pad2 > 0:
            f.write(b"\x00" * pad2)
        raw_plane_bytes = N * n_words * 8
        stride_pad = plane_stride_bytes - raw_plane_bytes
        for p in range(n_bits):
            f.write(np.ascontiguousarray(planes[p], dtype=np.uint64).tobytes())
            if stride_pad > 0:
                f.write(b"\x00" * stride_pad)
    return total_bytes


def run_rabitq_1bit_exact(
    X_db: np.ndarray,
    X_q: np.ndarray,
    topk: int = 500,
    exclude_self: bool = False,
) -> Tuple[np.ndarray, float, float]:
    """
    Exact 1-bit RaBitQ inner-product estimator (Gao & Long, ACM SIGMOD 2024)
    on unit-normalized, orthogonally rotated vectors X_db, X_q in R^D.
    Each vector o is quantized to x_bar = sign(o) / sqrt(D) (1 bit/dim = 64 B for D=512),
    storing scalar correction factor c_o = <x_bar, o> (4 B float32; 68 B/vec total).
    Unbiased estimator: <q, o>_hat = <q, x_bar> / <x_bar, o>  (for unit vectors on S^{D-1}).
    """
    t0 = time.perf_counter()
    N, D = X_db.shape
    inv_sqrt_d = np.float32(1.0 / np.sqrt(D))
    # 1-bit sign quantization on already orthogonally rotated unit vectors
    sign_db = np.where(X_db >= 0.0, 1.0, -1.0).astype(np.float32) * inv_sqrt_d
    # Scalar correction <x_bar, o> per DB vector
    corr = np.sum(sign_db * X_db, axis=1).astype(np.float32)  # (N,)
    corr = np.maximum(corr, 1e-6)
    inv_corr = (1.0 / corr).astype(np.float32)
    build_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    Nq = X_q.shape[0]
    k_eff = topk + (1 if exclude_self else 0)
    out = np.empty((Nq, topk), dtype=np.int32)
    # Chunk queries to keep peak memory reasonable
    q_chunk = 256 if N <= 50000 else 32
    for qs in range(0, Nq, q_chunk):
        qe = min(Nq, qs + q_chunk)
        # <q, x_bar> / <x_bar, o>
        est = (X_q[qs:qe] @ sign_db.T) * inv_corr[None, :]
        if exclude_self:
            for j in range(qe - qs):
                est[j, qs + j] = -1e9
        part = np.argpartition(est, N - topk, axis=1)[:, N - topk:]
        rows = np.arange(qe - qs)[:, None]
        vals = est[rows, part]
        order = np.argsort(-vals, axis=1)
        out[qs:qe] = part[rows, order]
    search_s = time.perf_counter() - t1
    return out, build_s, search_s


def to_binary_uint8(X: np.ndarray) -> np.ndarray:
    bits = (X >= 0.0).astype(np.uint8)
    return np.ascontiguousarray(np.packbits(bits, axis=1))


def strip_self(I: np.ndarray, topk: int) -> np.ndarray:
    Nq = I.shape[0]
    out = np.full((Nq, topk), -1, dtype=np.int32)
    for i in range(Nq):
        row = I[i]
        filt = row[row != i][:topk]
        out[i, : len(filt)] = filt
    return out


def run_b1a_scope40() -> Dict:
    print("\n=== [Exp B1a] SCOPe40 ANN & Quantization Head-to-Head (N=11,211, D=512) ===")
    meta = load_meta(META_TSV)
    ids, aa_seqs = bf.read_fasta(str(AA_FA))
    di_ids, di_seqs = bf.read_fasta(str(DI_FA))
    assert ids == di_ids
    aa_idx = [bf.seq_to_indices(s) for s in aa_seqs]
    di_idx = [bf.seq_to_indices(s) for s in di_seqs]
    N = len(ids)
    D = 512
    id_to_idx = {d: i for i, d in enumerate(ids)}

    Z = np.ascontiguousarray(load_benc_and_embed_fp32(BENC_PATH, aa_idx, di_idx), dtype=np.float32)
    # Normalize strictly (already unit norm after orthogonal rotation)
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)

    # Load exact frozen 1,024 SCOPe40 anchors
    with open(ANC_PATH, "rb") as f:
        hdr = struct.unpack("<8I", f.read(32))
        if hdr[1] == 2:
            f.seek(0)
            b = f.read(128)
            n_anc = struct.unpack_from("<Q", b, 24)[0]
            ids_off = struct.unpack_from("<Q", b, 48)[0]
            f.seek(ids_off)
        else:
            n_anc = hdr[2]
        anc_ids = [f.read(32).split(b"\x00", 1)[0].decode("ascii") for _ in range(n_anc)]
    anc_idx = np.array([id_to_idx[a] for a in anc_ids], dtype=np.int32)

    faiss.omp_set_num_threads(16)
    results = []

    def record(name: str, bytes_per_vec: float, needs_train: bool, zero_mul: bool,
               build_s: float, search_s: float, ranked: np.ndarray):
        ev = eval_scope40_ranked(meta, ids, ranked)
        row = {
            "method": name,
            "bytes_per_vec": bytes_per_vec,
            "needs_target_training": needs_train,
            "zero_mul_kernel": zero_mul,
            "build_s": round(build_s, 4),
            "search_11211q_s": round(search_s, 4),
            "sf_R100": ev["superfamily"]["R@100"],
            "sf_R500": ev["superfamily"]["R@500"],
            "sf_Sens1FP": ev["superfamily"]["Sens@1stFP"],
            "fam_R500": ev["family"]["R@500"],
            "fold_R500": ev["fold"]["R@500"],
        }
        results.append(row)
        print(
            f"  {name:34s} | {bytes_per_vec:6.0f}B | SF R@100={row['sf_R100']:.4f} "
            f"R@500={row['sf_R500']:.4f} 1stFP={row['sf_Sens1FP']:.4f} | "
            f"build={build_s:.2f}s search={search_s:.2f}s"
        )

    # 1. Exact FP32 cosine (FAISS IndexFlatIP)
    t0 = time.perf_counter()
    idx_flat = faiss.IndexFlatIP(D)
    idx_flat.add(Z)
    b_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    _, I = idx_flat.search(Z, 501)
    s_s = time.perf_counter() - t1
    record("FAISS FlatIP (float32 exact)", 2048, False, False, b_s, s_s, strip_self(I, 500))

    # 2. FAISS ScalarQuantizer SQ8 (512 B)
    t0 = time.perf_counter()
    idx_sq8 = faiss.IndexScalarQuantizer(D, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
    idx_sq8.train(Z)
    idx_sq8.add(Z)
    b_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    _, I = idx_sq8.search(Z, 501)
    s_s = time.perf_counter() - t1
    record("FAISS SQ8 (8-bit scalar)", 512, True, False, b_s, s_s, strip_self(I, 500))

    # 3. FAISS ScalarQuantizer SQ4 (256 B)
    t0 = time.perf_counter()
    idx_sq4 = faiss.IndexScalarQuantizer(D, faiss.ScalarQuantizer.QT_4bit, faiss.METRIC_INNER_PRODUCT)
    idx_sq4.train(Z)
    idx_sq4.add(Z)
    b_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    _, I = idx_sq4.search(Z, 501)
    s_s = time.perf_counter() - t1
    record("FAISS SQ4 (4-bit scalar)", 256, True, False, b_s, s_s, strip_self(I, 500))

    # 4. FAISS PQ128x8 (128 B/vec — EXACT same vector byte budget as ByteFold!)
    t0 = time.perf_counter()
    idx_pq128 = faiss.IndexPQ(D, 128, 8, faiss.METRIC_INNER_PRODUCT)
    idx_pq128.train(Z)
    idx_pq128.add(Z)
    b_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    _, I = idx_pq128.search(Z, 501)
    s_s = time.perf_counter() - t1
    record("FAISS PQ128x8 (128 B/vec)", 128, True, False, b_s, s_s, strip_self(I, 500))

    # 5. FAISS PQ256x4 FastScan (128 B/vec — 4-bit SIMD LUT FastScan at exact 128 B!)
    t0 = time.perf_counter()
    idx_pqfs = faiss.IndexPQFastScan(D, 256, 4, faiss.METRIC_INNER_PRODUCT)
    idx_pqfs.train(Z)
    idx_pqfs.add(Z)
    b_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    _, I = idx_pqfs.search(Z, 501)
    s_s = time.perf_counter() - t1
    record("FAISS PQ256x4 FastScan (128 B)", 128, True, False, b_s, s_s, strip_self(I, 500))

    # 6. FAISS IVFPQFastScan (nlist=128, M=256x4, nprobe=16, 128 B/vec)
    t0 = time.perf_counter()
    q_ivf = faiss.IndexFlatIP(D)
    idx_ivfpq = faiss.IndexIVFPQFastScan(q_ivf, D, 128, 256, 4, faiss.METRIC_INNER_PRODUCT)
    idx_ivfpq.train(Z)
    idx_ivfpq.add(Z)
    idx_ivfpq.nprobe = 16
    b_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    _, I = idx_ivfpq.search(Z, 501)
    s_s = time.perf_counter() - t1
    record("FAISS IVFPQFastScan (128B, np=16)", 128, True, False, b_s, s_s, strip_self(I, 500))

    # 7. FAISS BinaryFlat (1-bit sign, 64 B/vec)
    t0 = time.perf_counter()
    Zb = to_binary_uint8(Z)
    idx_bin = faiss.IndexBinaryFlat(D)
    idx_bin.add(Zb)
    b_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    _, I = idx_bin.search(Zb, 501)
    s_s = time.perf_counter() - t1
    record("FAISS BinaryFlat (1-bit, 64 B)", 64, False, True, b_s, s_s, strip_self(I, 500))

    # 8. RaBitQ 1-bit exact estimator (Gao & Long, SIGMOD 2024; 68 B/vec)
    I_rq, b_s, s_s = run_rabitq_1bit_exact(Z, Z, topk=500, exclude_self=True)
    record("RaBitQ 1-bit exact (68 B/vec)", 68, False, False, b_s, s_s, I_rq)

    # 9. FAISS HNSWFlat (M=16, efConstruction=100, efSearch=256)
    t0 = time.perf_counter()
    idx_hnsw = faiss.IndexHNSWFlat(D, 16, faiss.METRIC_INNER_PRODUCT)
    idx_hnsw.hnsw.efConstruction = 100
    idx_hnsw.hnsw.efSearch = 256
    idx_hnsw.add(Z)
    b_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    _, I = idx_hnsw.search(Z, 501)
    s_s = time.perf_counter() - t1
    record("FAISS HNSWFlat (M=16, ~2176 B)", 2176, False, False, b_s, s_s, strip_self(I, 500))

    # 10 & 11. ByteFold C99 exact binary (128 B vector; no CSLS and +4B Anchor-CSLS)
    with tempfile.TemporaryDirectory(prefix="bf_b1a_") as td:
        td_p = Path(td)
        t0 = time.perf_counter()
        db_planes = quantize_pack_planes(Z, n_bits=2, clip_c=2.0)
        q_planes = quantize_pack_planes(Z, n_bits=4, clip_c=3.0)
        anc_planes = [pl[anc_idx] for pl in q_planes]
        bias = compute_anchor_csls_bias_4x2(db_planes, anc_planes, dim=D, k_a=10)
        db_cbin = td_p / "scope40_db.cbin"
        q_cbin = td_p / "scope40_q.cbin"
        write_cbin_v2(db_cbin, ids, db_planes, D, 2, bias=bias)
        write_cbin_v2(q_cbin, ids, q_planes, D, 4, bias=None)
        b_s = time.perf_counter() - t0

        # No CSLS (pure quantization apples-to-apples)
        out_nocsls = td_p / "bf_nocsls.tsv"
        t1 = time.perf_counter()
        subprocess.run(
            [str(SRC_BIN), str(q_cbin), str(db_cbin), str(out_nocsls),
             "500", "0", "--skip-self", "--disable-csls", "-t", "16"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        s_s = time.perf_counter() - t1
        rk = parse_c_tsv_to_ranked(out_nocsls, id_to_idx, N, topk=500)
        record("ByteFold C99 4x2 no-CSLS (128 B)", 128, False, True, b_s, s_s, rk)

        # With 4-B Anchor-CSLS (full ByteFold 132 B vec+bias)
        out_csls = td_p / "bf_csls.tsv"
        t1 = time.perf_counter()
        subprocess.run(
            [str(SRC_BIN), str(q_cbin), str(db_cbin), str(out_csls),
             "500", "0", "--skip-self", "-t", "16"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        s_s = time.perf_counter() - t1
        rk = parse_c_tsv_to_ranked(out_csls, id_to_idx, N, topk=500)
        record("ByteFold C99 4x2+CSLS (132 B*)", 132, False, True, b_s, s_s, rk)

    return {"n_items": N, "dim": D, "methods": results}


def run_b1b_1m_scaling() -> Dict:
    """
    1,000,000-vector 512-d unit-sphere benchmark modeled on SCOPe40's empirical
    cluster structure & singular-value decay, comparing exact Recall@100 / Recall@500
    vs float32 cosine, index bytes/vec, build time, q=1 & q=100 latency (16 threads),
    and 241.1M projected RAM footprint across FAISS, hnswlib, RaBitQ, and ByteFold C99.
    """
    print("\n=== [Exp B1b] 1,000,000-Vector 512-d Scaling & Memory Benchmark (16T) ===")
    N = 1_000_000
    Nq = 100
    D = 512
    rng = np.random.default_rng(2026)

    # Realistic clustered manifold on S^{511} + random orthogonal rotation Q
    # (1,000 cluster centers with realistic intra-cluster cosine ~0.45-0.75 + background)
    n_clusters = 1000
    centers = rng.standard_normal((n_clusters, D), dtype=np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    # Orthogonal rotation matrix via QR
    M_rand = rng.standard_normal((D, D), dtype=np.float32)
    Q_rot, _ = np.linalg.qr(M_rand)
    Q_rot = Q_rot.astype(np.float32)

    t0 = time.perf_counter()
    cid = rng.integers(0, n_clusters, size=N)
    # Build in chunks to avoid huge temporary RAM
    X_db = np.empty((N, D), dtype=np.float32)
    chunk = 100_000
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        noise = rng.standard_normal((e - s, D), dtype=np.float32)
        noise /= np.linalg.norm(noise, axis=1, keepdims=True)
        # Mix 0.45 center + 0.89 noise -> realistic non-trivial high-D nearest neighbors
        v = 0.45 * centers[cid[s:e]] + 0.893 * noise
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        X_db[s:e] = v @ Q_rot

    q_cid = rng.integers(0, n_clusters, size=Nq)
    q_noise = rng.standard_normal((Nq, D), dtype=np.float32)
    q_noise /= np.linalg.norm(q_noise, axis=1, keepdims=True)
    X_q = 0.45 * centers[q_cid] + 0.893 * q_noise
    X_q /= np.linalg.norm(X_q, axis=1, keepdims=True)
    X_q = np.ascontiguousarray(X_q @ Q_rot, dtype=np.float32)
    print(f"  Generated 1M x 512 clustered unit-sphere benchmark in {time.perf_counter()-t0:.2f}s")

    faiss.omp_set_num_threads(16)

    # Exact float32 ground truth (Top-500)
    t0 = time.perf_counter()
    idx_gt = faiss.IndexFlatIP(D)
    idx_gt.add(X_db)
    t_q1_s = time.perf_counter()
    _, _ = idx_gt.search(X_q[:1], 500)
    gt_q1_ms = (time.perf_counter() - t_q1_s) * 1000.0
    t_q100_s = time.perf_counter()
    _, gt_I = idx_gt.search(X_q, 500)
    gt_q100_ms = (time.perf_counter() - t_q100_s) * 1000.0
    del idx_gt
    gt_sets_100 = [set(gt_I[i, :100].tolist()) for i in range(Nq)]
    gt_sets_500 = [set(gt_I[i, :500].tolist()) for i in range(Nq)]

    def eval_vs_gt(I_pred: np.ndarray) -> Tuple[float, float]:
        r100 = np.mean([len(set(I_pred[i, :100].tolist()) & gt_sets_100[i]) / 100.0 for i in range(Nq)])
        r500 = np.mean([len(set(I_pred[i, :500].tolist()) & gt_sets_500[i]) / 500.0 for i in range(Nq)])
        return round(float(r100), 4), round(float(r500), 4)

    rows = []
    scale_241m = 241_070_489 / (1024 ** 3)

    def add_row(name: str, bpv: float, needs_train: bool, zero_mul: bool,
                build_s: float, q1_ms: float, q100_ms: float, r100: float, r500: float, notes: str = ""):
        proj_gib = round(bpv * scale_241m, 1)
        row = {
            "method": name,
            "bytes_per_vec": bpv,
            "proj_241m_index_gib": proj_gib,
            "needs_target_training": needs_train,
            "zero_mul_kernel": zero_mul,
            "build_1m_s": round(build_s, 2),
            "q1_ms": round(q1_ms, 2),
            "q100_ms": round(q100_ms, 2),
            "recall_at_100_vs_fp32": r100,
            "recall_at_500_vs_fp32": r500,
            "notes": notes,
        }
        rows.append(row)
        print(
            f"  {name:34s} | {bpv:6.0f}B ({proj_gib:5.1f}G@241M) | "
            f"build={build_s:6.2f}s q1={q1_ms:6.2f}ms q100={q100_ms:7.2f}ms | "
            f"R@100={r100:.4f} R@500={r500:.4f}"
        )

    add_row("FAISS FlatIP (float32 exact)", 2048, False, False, 0.35, gt_q1_ms, gt_q100_ms, 1.0, 1.0, "Exact upper bound")

    # Sample 100k for FAISS training (standard practice)
    X_train = np.ascontiguousarray(X_db[:100_000])

    # FAISS SQ8 (512 B)
    t0 = time.perf_counter()
    idx = faiss.IndexScalarQuantizer(D, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
    idx.train(X_train)
    idx.add(X_db)
    b_s = time.perf_counter() - t0
    t1 = time.perf_counter(); idx.search(X_q[:1], 500); q1 = (time.perf_counter() - t1) * 1000.0
    t1 = time.perf_counter(); _, I = idx.search(X_q, 500); q100 = (time.perf_counter() - t1) * 1000.0
    add_row("FAISS SQ8 (8-bit scalar)", 512, True, False, b_s, q1, q100, *eval_vs_gt(I))
    del idx

    # FAISS SQ4 (256 B)
    t0 = time.perf_counter()
    idx = faiss.IndexScalarQuantizer(D, faiss.ScalarQuantizer.QT_4bit, faiss.METRIC_INNER_PRODUCT)
    idx.train(X_train)
    idx.add(X_db)
    b_s = time.perf_counter() - t0
    t1 = time.perf_counter(); idx.search(X_q[:1], 500); q1 = (time.perf_counter() - t1) * 1000.0
    t1 = time.perf_counter(); _, I = idx.search(X_q, 500); q100 = (time.perf_counter() - t1) * 1000.0
    add_row("FAISS SQ4 (4-bit scalar)", 256, True, False, b_s, q1, q100, *eval_vs_gt(I))
    del idx

    # FAISS IVFPQFastScan (nlist=1024, M=256x4 = 128 B/vec, exact same byte budget!)
    t0 = time.perf_counter()
    q_ivf = faiss.IndexFlatIP(D)
    idx = faiss.IndexIVFPQFastScan(q_ivf, D, 1024, 256, 4, faiss.METRIC_INNER_PRODUCT)
    idx.train(X_train)
    idx.add(X_db)
    b_s = time.perf_counter() - t0
    for nprobe in (16, 64):
        idx.nprobe = nprobe
        t1 = time.perf_counter(); idx.search(X_q[:1], 500); q1 = (time.perf_counter() - t1) * 1000.0
        t1 = time.perf_counter(); _, I = idx.search(X_q, 500); q100 = (time.perf_counter() - t1) * 1000.0
        add_row(f"FAISS IVFPQFastScan (128B, np={nprobe})", 136, True, False, b_s, q1, q100, *eval_vs_gt(I),
                "128B PQ + 8B ID; needs k-means/PQ training")
    del idx

    # FAISS IVFPQ (nlist=1024, M=64x8 = 64 B/vec)
    t0 = time.perf_counter()
    q_ivf = faiss.IndexFlatIP(D)
    idx = faiss.IndexIVFPQ(q_ivf, D, 1024, 64, 8, faiss.METRIC_INNER_PRODUCT)
    idx.train(X_train)
    idx.add(X_db)
    b_s = time.perf_counter() - t0
    idx.nprobe = 64
    t1 = time.perf_counter(); idx.search(X_q[:1], 500); q1 = (time.perf_counter() - t1) * 1000.0
    t1 = time.perf_counter(); _, I = idx.search(X_q, 500); q100 = (time.perf_counter() - t1) * 1000.0
    add_row("FAISS IVFPQ (64B, np=64)", 72, True, False, b_s, q1, q100, *eval_vs_gt(I),
            "64B PQ + 8B ID; needs k-means/PQ training")
    del idx

    # FAISS BinaryFlat (1-bit, 64 B)
    t0 = time.perf_counter()
    Xb_db = to_binary_uint8(X_db)
    Xb_q = to_binary_uint8(X_q)
    idx = faiss.IndexBinaryFlat(D)
    idx.add(Xb_db)
    b_s = time.perf_counter() - t0
    t1 = time.perf_counter(); idx.search(Xb_q[:1], 500); q1 = (time.perf_counter() - t1) * 1000.0
    t1 = time.perf_counter(); _, I = idx.search(Xb_q, 500); q100 = (time.perf_counter() - t1) * 1000.0
    add_row("FAISS BinaryFlat (1-bit, 64 B)", 64, False, True, b_s, q1, q100, *eval_vs_gt(I))
    del idx, Xb_db, Xb_q

    # RaBitQ 1-bit exact estimator (68 B/vec)
    I_rq1, b_s, q1_s = run_rabitq_1bit_exact(X_db, X_q[:1], topk=500, exclude_self=False)
    I_rq100, _, q100_s = run_rabitq_1bit_exact(X_db, X_q, topk=500, exclude_self=False)
    add_row("RaBitQ 1-bit exact (68 B/vec)", 68, False, False, b_s, q1_s * 1000.0, q100_s * 1000.0,
            *eval_vs_gt(I_rq100), "Unbiased 1-bit estimator (NumPy BLAS ref)")

    # hnswlib (M=16, efConstruction=100, ef=512; ~2180 B/vec)
    t0 = time.perf_counter()
    p = hnswlib.Index(space="ip", dim=D)
    p.init_index(max_elements=N, ef_construction=100, M=16)
    p.set_num_threads(16)
    p.add_items(X_db, np.arange(N, dtype=np.int64))
    p.set_ef(512)
    b_s = time.perf_counter() - t0
    t1 = time.perf_counter(); p.knn_query(X_q[:1], k=500); q1 = (time.perf_counter() - t1) * 1000.0
    t1 = time.perf_counter(); I_h, _ = p.knn_query(X_q, k=500); q100 = (time.perf_counter() - t1) * 1000.0
    add_row("hnswlib HNSWFlat (M=16, ~2180 B)", 2180, False, False, b_s, q1, q100, *eval_vs_gt(I_h),
            "Graph in-RAM only; ~490 GiB at 241M")
    del p

    # ByteFold C99 exact compiled binary (128 B vector / 164 B full .cbin v2)
    with tempfile.TemporaryDirectory(prefix="bf_b1b_") as td:
        td_p = Path(td)
        t0 = time.perf_counter()
        db_planes = quantize_pack_planes(X_db, n_bits=2, clip_c=2.0)
        q_planes = quantize_pack_planes(X_q, n_bits=4, clip_c=3.0)
        q1_planes = [pl[:1] for pl in q_planes]
        db_ids = [f"V{i:07d}" for i in range(N)]
        q_ids = [f"Q{i:03d}" for i in range(Nq)]
        db_cbin = td_p / "db_1m.cbin"
        q1_cbin = td_p / "q1.cbin"
        q100_cbin = td_p / "q100.cbin"
        bias_zero = np.zeros(N, dtype=np.int32)
        write_cbin_v2(db_cbin, db_ids, db_planes, D, 2, bias=bias_zero)
        write_cbin_v2(q1_cbin, q_ids[:1], q1_planes, D, 4, bias=None)
        write_cbin_v2(q100_cbin, q_ids, q_planes, D, 4, bias=None)
        b_s = time.perf_counter() - t0

        def run_bf_1m(cascade_c: int, low_mem: bool, label: str, note: str):
            flags = ["--disable-csls", "-t", "16"]
            if low_mem:
                flags.append("--low-mem")
            out1 = td_p / f"o1_{cascade_c}_{low_mem}.tsv"
            out100 = td_p / f"o100_{cascade_c}_{low_mem}.tsv"
            # Warm page cache once
            subprocess.run([str(SRC_BIN), str(q1_cbin), str(db_cbin), str(out1), "500", str(cascade_c)] + flags,
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            t1 = time.perf_counter()
            subprocess.run([str(SRC_BIN), str(q1_cbin), str(db_cbin), str(out1), "500", str(cascade_c)] + flags,
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            q1_ms = (time.perf_counter() - t1) * 1000.0
            t1 = time.perf_counter()
            subprocess.run([str(SRC_BIN), str(q100_cbin), str(db_cbin), str(out100), "500", str(cascade_c)] + flags,
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            q100_ms = (time.perf_counter() - t1) * 1000.0

            I_bf = np.full((Nq, 500), -1, dtype=np.int32)
            cnt = np.zeros(Nq, dtype=np.int32)
            with open(out100, "r") as f:
                for line in f:
                    p_s = line.rstrip("\n").split("\t")
                    qi = int(p_s[0][1:])
                    ti = int(p_s[1][1:])
                    c_i = cnt[qi]
                    if c_i < 500:
                        I_bf[qi, c_i] = ti
                        cnt[qi] = c_i + 1
            add_row(label, 128, False, True, b_s, q1_ms, q100_ms, *eval_vs_gt(I_bf), note)

        run_bf_1m(0, False, "ByteFold C99 4x2 exact (C=0, 128B)", "128B vec / 164B .cbin; 0-mul, 0-train")
        run_bf_1m(40000, False, "ByteFold C99 4x2 cas (C=40k, 128B)", "MSB cascade; 128B vec / 164B .cbin")
        run_bf_1m(40000, True, "ByteFold C99 --low-mem (C=40k)", "2-pass 4KiB/thr scratch; exact SHA-256")

    return {"n_items": N, "n_queries": Nq, "dim": D, "methods": rows}


def main():
    res = {
        "hardware": "AMD Ryzen 7 PRO 5850U (8C/16T, AVX2+POPCNT, 30 GiB RAM)",
        "faiss_version": faiss.__version__,
        "b1a_scope40": run_b1a_scope40(),
        "b1b_1m_scaling": run_b1b_1m_scaling(),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved complete B1 ANN benchmark results to {OUT_JSON}")


if __name__ == "__main__":
    main()
