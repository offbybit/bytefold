#!/usr/bin/env python3
"""
Standalone ESM-2 650M (FP16, 1280-dim = 2,560 B/protein) SCOPe40 Baseline Script.

Designed as a 1-click ~5-minute T4 GPU (or CPU fallback) benchmark that extracts
mean-pooled ESM-2 650M embeddings from scope40_aa.fasta, performs cosine All-vs-All
Top-500 retrieval, and evaluates through the frozen src/eval_prefilter.py.

Usage (on Colab T4 GPU):
  pip install -q transformers torch
  python3 exp01_3di/scripts/bench_esm2_baseline.py \
      --aa-fasta exp01_3di/data/scope40_aa.fasta \
      --meta exp01_3di/data/scope40_meta.tsv \
      --out-csv exp01_3di/results/baseline_esm2_650m.csv
"""

import argparse
import os
import sys
import time
from typing import List, Tuple

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
import eval_prefilter as ep  # noqa: E402


def read_fasta(path: str) -> Tuple[List[str], List[str]]:
    ids, seqs = [], []
    cur, buf = None, []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur is not None:
                    ids.append(cur)
                    seqs.append("".join(buf).upper())
                cur = line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
        if cur is not None:
            ids.append(cur)
            seqs.append("".join(buf).upper())
    return ids, seqs


def main() -> None:
    parser = argparse.ArgumentParser(description="ESM-2 650M FP16 SCOPe40 cosine baseline.")
    parser.add_argument("--aa-fasta", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--model-name", default="facebook/esm2_t33_650M_UR50D")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=1022)
    parser.add_argument("--topk", type=int, default=500)
    parser.add_argument("--save-emb", default="", help="Optional .npy path to cache FP16 embeddings")
    parser.add_argument("--load-emb", default="", help="Optional precomputed .npy FP16 embeddings")
    parser.add_argument("--dry-run", action="store_true", help="Check deps/GPU and exit")
    args = parser.parse_args()

    ids, seqs = read_fasta(args.aa_fasta)
    N = len(ids)
    emb_dim = 1280
    bytes_per_prot_fp16 = emb_dim * 2  # 2,560 B/protein
    total_fp16_mb = (N * bytes_per_prot_fp16) / (1024.0 * 1024.0)
    print(f"[ESM-2 650M] N={N} sequences, FP16 footprint = {bytes_per_prot_fp16} B/protein ({total_fp16_mb:.2f} MB)")

    if args.dry_run:
        try:
            import torch
            import transformers
            print(f"[DRY-RUN] torch={torch.__version__}, cuda={torch.cuda.is_available()}, transformers={transformers.__version__}")
        except ImportError as e:
            print(f"[DRY-RUN] Missing optional package (install on T4 runtime): {e}")
        return

    t0 = time.time()
    if args.load_emb and os.path.exists(args.load_emb):
        embs_fp16 = np.load(args.load_emb)
        enc_time = 0.0
        print(f"Loaded cached embeddings {embs_fp16.shape} from {args.load_emb}")
    else:
        import torch
        from transformers import AutoModel, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        print(f"Loading {args.model_name} on {device} ({dtype})...")
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        model = AutoModel.from_pretrained(args.model_name, torch_dtype=dtype).to(device)
        model.eval()

        # Length-sort for minimal padding overhead
        order = np.argsort([len(s) for s in seqs])
        embs = np.zeros((N, emb_dim), dtype=np.float16)

        with torch.no_grad():
            for start in range(0, N, args.batch_size):
                batch_idx = order[start : start + args.batch_size]
                batch_seqs = [seqs[i][: args.max_len] for i in batch_idx]
                toks = tokenizer(batch_seqs, return_tensors="pt", padding=True, truncation=True).to(device)
                out = model(**toks).last_hidden_state  # (B, L+2, 1280)
                mask = toks["attention_mask"].clone()
                # Exclude BOS (pos 0) and EOS (last valid token)
                mask[:, 0] = 0
                for bi in range(len(batch_seqs)):
                    eos_pos = int(toks["attention_mask"][bi].sum().item()) - 1
                    if eos_pos > 0:
                        mask[bi, eos_pos] = 0
                mask_f = mask.unsqueeze(-1).to(out.dtype)
                pooled = (out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
                embs[batch_idx] = pooled.cpu().numpy().astype(np.float16)
                if (start // args.batch_size) % 50 == 0:
                    print(f"  Encoded {min(start + args.batch_size, N)}/{N} ({time.time() - t0:.1f}s)", flush=True)

        embs_fp16 = embs
        enc_time = time.time() - t0
        if args.save_emb:
            np.save(args.save_emb, embs_fp16)

    # Cosine All-vs-All Top-500 retrieval
    t_ret = time.time()
    U = embs_fp16.astype(np.float32)
    U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    tmp_tsv = args.out_csv + ".top500.tsv"
    chunk = 512
    with open(tmp_tsv, "w", encoding="utf-8") as f:
        for start in range(0, N, chunk):
            end = min(start + chunk, N)
            sims = U[start:end] @ U.T
            for r in range(end - start):
                sims[r, start + r] = -1e9
            idx_part = np.argpartition(sims, N - args.topk, axis=1)[:, N - args.topk :]
            for r in range(end - start):
                row_idx = idx_part[r]
                row_sc = sims[r, row_idx]
                ord_i = np.argsort(-row_sc)
                qid = ids[start + r]
                for oi in ord_i:
                    f.write(f"{qid}\t{ids[row_idx[oi]]}\t{row_sc[oi]:.6f}\n")
    ret_time = time.time() - t_ret
    print(f"Encoding: {enc_time:.2f}s | Cosine retrieval: {ret_time:.2f}s")

    meta = ep.load_metadata(args.meta)
    cands = ep.load_candidates(tmp_tsv, valid_domains=set(meta.keys()), max_k=args.topk)
    rows = ep.evaluate_predictions(meta, cands, rare_sf_max_size=5)
    ep.write_results_csv(
        args.out_csv,
        rows,
        method="esm2_650m_fp16_2560B",
        wall_median_s=ret_time,
        max_rss_mb_median=total_fp16_mb,
    )
    for r in rows:
        print(f"{r['subset']:<14} {r['level']:<22} R@100={r['recall_at_100']:.4f} R@500={r['recall_at_500']:.4f} 1stFP={r['sens_at_1st_fp']:.4f}")


if __name__ == "__main__":
    main()
