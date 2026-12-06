#!/usr/bin/env python3
"""
Path B — Experiment B2: Cross-Domain Generalization Proof Using the
EXACT UNMODIFIED Compiled Pure-C99 Zero-Multiplication Binary (bytefold_cascade_search).

Tests the identical 128-B split-plane 4x2 + 4-B Anchor-CSLS kernel across
THREE non-protein scientific modalities (in addition to Protein Structures and ESM-2 650M):
  1. Biomedical Literature Retrieval: BeIR/NFCorpus (3,633 PubMed abstracts, 323 queries)
     embedded with BAAI/bge-small-en-v1.5 (dense neural embeddings).
  2. Scientific Claim Verification: BeIR/SciFact (5,183 scientific abstracts, 300 queries)
     embedded with BAAI/bge-small-en-v1.5 (dense neural embeddings).
  3. Cheminformatics Small-Molecule Virtual Screening: MoleculeNet HIV (41,127 compounds,
     1,443 active anti-HIV ligands) encoded via SMILES n-gram TF-IDF -> 512-d SVD.

Compares Exact float32 cosine vs FAISS BinaryFlat (64B), RaBitQ 1-bit (68B),
FAISS PQ128x8 (128B), FAISS SQ4 (256B), ByteFold C99 4x2 (128B), and
ByteFold C99 4x2 + Anchor-CSLS (132B).

Outputs JSON to:
  /home/liujie/workspace/biobit/exp01_3di/release/results/path_b_ncs/cross_domain_results.json
"""

import csv
import io
import json
import math
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
import torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, "/home/liujie/workspace/biobit/exp01_3di/release/scripts")
from run_path_b_ann_baselines import (  # noqa: E402
    SRC_BIN,
    compute_anchor_csls_bias_4x2,
    quantize_pack_planes,
    run_rabitq_1bit_exact,
    to_binary_uint8,
    write_cbin_v2,
)

CACHE_DIR = Path("/home/liujie/workspace/biobit/exp01_3di/release/results/path_b_ncs/datasets_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = Path("/home/liujie/workspace/biobit/exp01_3di/release/results/path_b_ncs/cross_domain_results.json")


def download_cached(url: str, filename: str) -> Path:
    dst = CACHE_DIR / filename
    if not dst.exists() or dst.stat().st_size == 0:
        print(f"  Downloading {url} -> {dst.name}...")
        urllib.request.urlretrieve(url, str(dst))
    return dst


def conditional_gini(ranked_indices: np.ndarray, topk: int = 100) -> Tuple[float, int, int]:
    """Exact conditional in-degree Gini over hit targets (in-degree >= 1)."""
    flat = ranked_indices[:, :topk].ravel()
    flat = flat[flat >= 0]
    cnt = Counter(flat.tolist())
    vals = np.sort(np.array(list(cnt.values()), dtype=np.float64))
    n = len(vals)
    if n == 0:
        return 0.0, 0, 0
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = float((2.0 * np.sum(idx * vals) / (n * np.sum(vals))) - (n + 1.0) / n)
    return round(gini, 5), int(vals[-1]), n


def orthogonal_pad_rotate(X: np.ndarray, target_dim: int = 512, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """L2-normalize, zero-pad to target_dim (if needed), and apply a fixed random orthogonal rotation."""
    N, d = X.shape
    X = X.astype(np.float32)
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.maximum(nrm, 1e-12)
    if d < target_dim:
        Xp = np.zeros((N, target_dim), dtype=np.float32)
        Xp[:, :d] = X
    elif d == target_dim:
        Xp = X
    else:
        raise ValueError(f"Input dim {d} > target_dim {target_dim}")
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((target_dim, target_dim), dtype=np.float32)
    Q, _ = np.linalg.qr(M)
    Q = Q.astype(np.float32)
    return np.ascontiguousarray(Xp @ Q, dtype=np.float32), Q


def embed_texts_bge(texts: List[str], model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 128) -> np.ndarray:
    torch.set_num_threads(16)
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    mod = AutoModel.from_pretrained(model_name, local_files_only=True)
    mod.eval()
    embs = []
    with torch.no_grad():
        for s in range(0, len(texts), batch_size):
            batch = texts[s : s + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
            out = mod(**enc)
            cls = out.last_hidden_state[:, 0]
            cls = torch.nn.functional.normalize(cls, p=2, dim=1)
            embs.append(cls.cpu().numpy().astype(np.float32))
    return np.vstack(embs)


def load_beir_dataset(name: str, url: str) -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, int]]]:
    zpath = download_cached(url, f"{name}.zip")
    corpus_ids, corpus_texts = [], []
    q_map = {}
    qrels = defaultdict(dict)
    with zipfile.ZipFile(zpath, "r") as zf:
        with zf.open(f"{name}/corpus.jsonl") as f:
            for line in f:
                obj = json.loads(line)
                corpus_ids.append(str(obj["_id"]))
                title = obj.get("title", "") or ""
                text = obj.get("text", "") or ""
                corpus_texts.append((title + " " + text).strip())
        with zf.open(f"{name}/queries.jsonl") as f:
            for line in f:
                obj = json.loads(line)
                q_map[str(obj["_id"])] = str(obj["text"]).strip()
        with zf.open(f"{name}/qrels/test.tsv") as f:
            rd = csv.reader(io.TextIOWrapper(f, encoding="utf-8"), delimiter="\t")
            next(rd, None)
            for row in rd:
                if len(row) >= 3 and int(row[2]) > 0:
                    qrels[str(row[0])][str(row[1])] = int(row[2])
    q_ids = sorted([qid for qid in qrels.keys() if qid in q_map])
    q_texts = [q_map[qid] for qid in q_ids]
    return corpus_ids, corpus_texts, q_ids, q_texts, dict(qrels)


def eval_ir_metrics(
    ranked_idx: np.ndarray,
    corpus_ids: List[str],
    q_ids: List[str],
    qrels: Dict[str, Dict[str, int]],
) -> Dict[str, float]:
    ndcg10s, r100s, mrr10s = [], [], []
    for qi, qid in enumerate(q_ids):
        rel_map = qrels[qid]
        if not rel_map:
            continue
        row = ranked_idx[qi]
        # nDCG@10
        dcg = 0.0
        for rnk, ti in enumerate(row[:10]):
            if ti < 0:
                continue
            rel = rel_map.get(corpus_ids[ti], 0)
            if rel > 0:
                dcg += (2 ** rel - 1) / math.log2(rnk + 2)
        ideal_rels = sorted(rel_map.values(), reverse=True)[:10]
        idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal_rels))
        ndcg10s.append(dcg / idcg if idcg > 0 else 0.0)
        # MRR@10
        rr = 0.0
        for rnk, ti in enumerate(row[:10]):
            if ti >= 0 and rel_map.get(corpus_ids[ti], 0) > 0:
                rr = 1.0 / (rnk + 1)
                break
        mrr10s.append(rr)
        # Recall@100
        hits100 = sum(1 for ti in row[:100] if ti >= 0 and rel_map.get(corpus_ids[ti], 0) > 0)
        r100s.append(hits100 / len(rel_map))
    gini, max_hub, uniq = conditional_gini(ranked_idx, topk=100)
    return {
        "nDCG@10": round(float(np.mean(ndcg10s)), 5),
        "MRR@10": round(float(np.mean(mrr10s)), 5),
        "Recall@100": round(float(np.mean(r100s)), 5),
        "hub_gini_100": gini,
        "max_hub_100": max_hub,
        "unique_targets_100": uniq,
    }


def run_bytefold_c99_on_vectors(
    X_db_rot: np.ndarray,
    X_q_rot: np.ndarray,
    topk: int = 100,
    n_anchors: int = 1024,
    seed: int = 42,
    exclude_self: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Pack arbitrary rotated 512-d vectors to .cbin v2 and invoke exact compiled C99 binary."""
    N, D = X_db_rot.shape
    Nq = X_q_rot.shape[0]
    rng = np.random.default_rng(seed)
    anc_idx = rng.choice(N, size=min(n_anchors, N), replace=False)

    db_planes = quantize_pack_planes(X_db_rot, n_bits=2, clip_c=2.0)
    q_planes = quantize_pack_planes(X_q_rot, n_bits=4, clip_c=3.0)
    anc_planes = quantize_pack_planes(X_db_rot[anc_idx], n_bits=4, clip_c=3.0)
    bias = compute_anchor_csls_bias_4x2(db_planes, anc_planes, dim=D, k_a=10)

    db_ids = [f"D{i:07d}" for i in range(N)]
    q_ids = [f"Q{i:07d}" for i in range(Nq)]
    k_req = topk + (1 if exclude_self else 0)

    with tempfile.TemporaryDirectory(prefix="bf_xdom_") as td:
        td_p = Path(td)
        db_cbin = td_p / "db.cbin"
        q_cbin = td_p / "q.cbin"
        write_cbin_v2(db_cbin, db_ids, db_planes, D, 2, bias=bias)
        write_cbin_v2(q_cbin, q_ids, q_planes, D, 4, bias=None)

        def call_c99(disable_csls: bool, out_name: str) -> Tuple[np.ndarray, float]:
            out_p = td_p / out_name
            cmd = [str(SRC_BIN), str(q_cbin), str(db_cbin), str(out_p), str(k_req), "0", "-t", "16"]
            if disable_csls:
                cmd.append("--disable-csls")
            t0 = time.perf_counter()
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            dt = time.perf_counter() - t0
            I = np.full((Nq, topk), -1, dtype=np.int32)
            cnt = np.zeros(Nq, dtype=np.int32)
            with open(out_p, "r") as f:
                for line in f:
                    p = line.rstrip("\n").split("\t")
                    qi = int(p[0][1:])
                    ti = int(p[1][1:])
                    if exclude_self and qi == ti:
                        continue
                    c = cnt[qi]
                    if c < topk:
                        I[qi, c] = ti
                        cnt[qi] = c + 1
            return I, dt

        I_no, t_no = call_c99(True, "no_csls.tsv")
        I_cs, t_cs = call_c99(False, "with_csls.tsv")
    return I_no, I_cs, t_no, t_cs


def benchmark_beir(name: str, url: str) -> Dict:
    print(f"\n=== [Exp B2 — Biomedical Literature] BeIR/{name} (BAAI/bge-small-en-v1.5 -> 512-d) ===")
    c_ids, c_texts, q_ids, q_texts, qrels = load_beir_dataset(name, url)
    print(f"  Corpus={len(c_ids)}, Queries={len(q_ids)}")

    # Embed texts with BGE instruction prefix for queries (standard BGE protocol)
    emb_cache = CACHE_DIR / f"{name}_bge_small_embs.npz"
    if emb_cache.exists():
        d_np = np.load(emb_cache)
        E_db, E_q = d_np["E_db"], d_np["E_q"]
    else:
        t0 = time.perf_counter()
        q_prefixed = ["Represent this sentence for searching relevant passages: " + qt for qt in q_texts]
        E_db = embed_texts_bge(c_texts)
        E_q = embed_texts_bge(q_prefixed)
        np.savez(emb_cache, E_db=E_db, E_q=E_q)
        print(f"  Embedded {len(c_texts)} docs + {len(q_texts)} queries in {time.perf_counter()-t0:.1f}s")

    # Orthogonal pad & rotate 384 -> 512 using ONE shared Q_rot
    rng = np.random.default_rng(42)
    M = rng.standard_normal((512, 512), dtype=np.float32)
    Q_rot, _ = np.linalg.qr(M)
    Q_rot = Q_rot.astype(np.float32)

    def pad_rot(X):
        Xp = np.zeros((X.shape[0], 512), dtype=np.float32)
        Xp[:, : X.shape[1]] = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        return np.ascontiguousarray(Xp @ Q_rot, dtype=np.float32)

    X_db = pad_rot(E_db)
    X_q = pad_rot(E_q)

    faiss.omp_set_num_threads(16)
    out_rows = []

    def add(label: str, bpv: int, I: np.ndarray):
        m = eval_ir_metrics(I, c_ids, q_ids, qrels)
        row = {"method": label, "bytes_per_vec": bpv, **m}
        out_rows.append(row)
        print(
            f"  {label:32s} | {bpv:5d}B | nDCG@10={m['nDCG@10']:.4f} "
            f"MRR@10={m['MRR@10']:.4f} R@100={m['Recall@100']:.4f} | Gini={m['hub_gini_100']:.4f}"
        )

    # 1. Exact float32 cosine
    idx = faiss.IndexFlatIP(512); idx.add(X_db); _, I = idx.search(X_q, 100)
    add("Exact float32 cosine", 2048, I)
    # 2. FAISS SQ4
    idx = faiss.IndexScalarQuantizer(512, faiss.ScalarQuantizer.QT_4bit, faiss.METRIC_INNER_PRODUCT)
    idx.train(X_db); idx.add(X_db); _, I = idx.search(X_q, 100)
    add("FAISS SQ4 (4-bit)", 256, I)
    # 3. FAISS PQ128x8 (128B)
    idx = faiss.IndexPQ(512, 128, 8, faiss.METRIC_INNER_PRODUCT)
    idx.train(X_db); idx.add(X_db); _, I = idx.search(X_q, 100)
    add("FAISS PQ128x8 (128 B)", 128, I)
    # 4. FAISS BinaryFlat (64B)
    idx = faiss.IndexBinaryFlat(512); idx.add(to_binary_uint8(X_db)); _, I = idx.search(to_binary_uint8(X_q), 100)
    add("FAISS BinaryFlat (1-bit, 64B)", 64, I)
    # 5. RaBitQ 1-bit (68B)
    I_rq, _, _ = run_rabitq_1bit_exact(X_db, X_q, topk=100, exclude_self=False)
    add("RaBitQ 1-bit exact (68 B)", 68, I_rq)
    # 6 & 7. ByteFold C99 exact compiled binary
    I_no, I_cs, t_no, t_cs = run_bytefold_c99_on_vectors(X_db, X_q, topk=100, n_anchors=1024, seed=42)
    add("ByteFold C99 4x2 (128 B)", 128, I_no)
    add("ByteFold C99 4x2+CSLS (132 B)", 132, I_cs)

    return {"dataset": f"BeIR/{name}", "n_docs": len(c_ids), "n_queries": len(q_ids),
            "encoder": "BAAI/bge-small-en-v1.5 (384->512-d rotated)", "methods": out_rows}


def benchmark_moleculenet_hiv() -> Dict:
    """
    Cheminformatics Small-Molecule Virtual Screening on MoleculeNet HIV (41,127 molecules).
    Strictly unsupervised SMILES k-mer (k=2..5) log-TF-IDF -> 512-d TruncatedSVD -> orthogonal rotation.
    Query set: all 1,443 HIV-active compounds querying the full 41,127-compound library (excluding self).
    Metrics: Active Recall@100, EF@1% (Enrichment Factor at top 411 = 1%), Hit@10, Hubness Gini@100.
    """
    print("\n=== [Exp B2 — Cheminformatics] MoleculeNet HIV (41,127 Small Molecules -> 512-d) ===")
    csv_path = download_cached("https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/HIV.csv", "HIV.csv")
    smiles_list, labels = [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = row["smiles"].strip()
            y = int(float(row["HIV_active"]))
            if s:
                smiles_list.append(s)
                labels.append(y)
    N = len(smiles_list)
    y_arr = np.array(labels, dtype=np.int32)
    active_idx = np.where(y_arr == 1)[0]
    n_act = len(active_idx)
    print(f"  Loaded {N} molecules ({n_act} active, prevalence={n_act/N*100:.2f}%)")

    # Cache 512-d SVD + rotated embeddings
    emb_cache = CACHE_DIR / "hiv_smiles_svd512.npy"
    if emb_cache.exists():
        X_rot = np.load(emb_cache)
    else:
        t0 = time.perf_counter()
        vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=32768,
                              sublinear_tf=True, dtype=np.float32)
        X_sp = vec.fit_transform(smiles_list)
        svd = TruncatedSVD(n_components=512, n_iter=7, random_state=42)
        Z = svd.fit_transform(X_sp).astype(np.float32)
        Z -= Z.mean(axis=0, keepdims=True)
        Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        rng = np.random.default_rng(42)
        Q_rot, _ = np.linalg.qr(rng.standard_normal((512, 512), dtype=np.float32))
        X_rot = np.ascontiguousarray(Z @ Q_rot.astype(np.float32), dtype=np.float32)
        np.save(emb_cache, X_rot)
        print(f"  Encoded 41,127 SMILES -> 512-d rotated unit sphere in {time.perf_counter()-t0:.1f}s")

    X_q = np.ascontiguousarray(X_rot[active_idx], dtype=np.float32)
    top1pct = max(1, int(round(0.01 * N)))  # 411
    base_rate = (n_act - 1) / (N - 1)

    def strip_self_active(I: np.ndarray, k_out: int) -> np.ndarray:
        out = np.full((n_act, k_out), -1, dtype=np.int32)
        for i, orig_i in enumerate(active_idx):
            row = I[i]
            f = row[row != orig_i][:k_out]
            out[i, : len(f)] = f
        return out

    def eval_chem(I: np.ndarray) -> Dict[str, float]:
        # I has shape (n_act, top1pct) with self excluded
        hits10 = [1.0 if np.any(y_arr[I[i, :10]] == 1) else 0.0 for i in range(n_act)]
        p10 = [float(np.mean(y_arr[I[i, :10]] == 1)) for i in range(n_act)]
        r100 = [float(np.sum(y_arr[I[i, :100]] == 1)) / (n_act - 1) for i in range(n_act)]
        ef1 = [float(np.mean(y_arr[I[i, :top1pct]] == 1)) / base_rate for i in range(n_act)]
        gini, max_hub, uniq = conditional_gini(I, topk=100)
        return {
            "Hit@10": round(float(np.mean(hits10)), 5),
            "Precision@10": round(float(np.mean(p10)), 5),
            "Active_R@100": round(float(np.mean(r100)), 5),
            "EF@1pct": round(float(np.mean(ef1)), 3),
            "hub_gini_100": gini,
            "max_hub_100": max_hub,
            "unique_targets_100": uniq,
        }

    faiss.omp_set_num_threads(16)
    k_req = top1pct + 1
    rows = []

    def add(label: str, bpv: int, I_raw: np.ndarray, already_stripped: bool = False):
        I = I_raw if already_stripped else strip_self_active(I_raw, top1pct)
        m = eval_chem(I)
        row = {"method": label, "bytes_per_vec": bpv, **m}
        rows.append(row)
        print(
            f"  {label:32s} | {bpv:5d}B | Hit@10={m['Hit@10']:.4f} P@10={m['Precision@10']:.4f} "
            f"EF@1%={m['EF@1pct']:.2f}x | Gini={m['hub_gini_100']:.4f}"
        )

    # 1. Exact float32
    idx = faiss.IndexFlatIP(512); idx.add(X_rot); _, I = idx.search(X_q, k_req)
    add("Exact float32 cosine", 2048, I)
    # 2. FAISS SQ4
    idx = faiss.IndexScalarQuantizer(512, faiss.ScalarQuantizer.QT_4bit, faiss.METRIC_INNER_PRODUCT)
    idx.train(X_rot); idx.add(X_rot); _, I = idx.search(X_q, k_req)
    add("FAISS SQ4 (4-bit)", 256, I)
    # 3. FAISS PQ128x8
    idx = faiss.IndexPQ(512, 128, 8, faiss.METRIC_INNER_PRODUCT)
    idx.train(X_rot); idx.add(X_rot); _, I = idx.search(X_q, k_req)
    add("FAISS PQ128x8 (128 B)", 128, I)
    # 4. FAISS BinaryFlat
    idx = faiss.IndexBinaryFlat(512); idx.add(to_binary_uint8(X_rot)); _, I = idx.search(to_binary_uint8(X_q), k_req)
    add("FAISS BinaryFlat (1-bit, 64B)", 64, I)
    # 5. RaBitQ 1-bit
    I_rq, _, _ = run_rabitq_1bit_exact(X_rot, X_q, topk=k_req, exclude_self=False)
    add("RaBitQ 1-bit exact (68 B)", 68, I_rq)
    # 6 & 7. ByteFold C99 exact binary (pass exclude_self=False then strip_self_active)
    I_no, I_cs, _, _ = run_bytefold_c99_on_vectors(X_rot, X_q, topk=k_req, n_anchors=1024, seed=42, exclude_self=False)
    add("ByteFold C99 4x2 (128 B)", 128, I_no)
    add("ByteFold C99 4x2+CSLS (132 B)", 132, I_cs)

    return {"dataset": "MoleculeNet/HIV", "n_molecules": N, "n_active_queries": n_act,
            "top1pct_k": top1pct, "encoder": "SMILES char 2-5gram TF-IDF -> 512-d SVD", "methods": rows}


def main():
    res = {
        "c99_binary": str(SRC_BIN),
        "nfcorpus": benchmark_beir("nfcorpus", "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip"),
        "scifact": benchmark_beir("scifact", "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"),
        "moleculenet_hiv": benchmark_moleculenet_hiv(),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved complete B2 Cross-Domain results to {OUT_JSON}")


if __name__ == "__main__":
    main()
