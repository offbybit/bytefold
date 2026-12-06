#!/usr/bin/env python3
"""
Helper analytics & data-prep routines for Stage 5 (5_reviewer_cloud_supplement.sh).

Subcommands:
  - eval-hits         : Evaluate local (alnTM>=0.50) & global (qTM,tTM>=0.50 / >=0.70)
                        Recall@100/500/1000/5000 & Query Hit@500 vs foldseek_baseline_54m.tsv.gz
  - build-pref        : Map ByteFold Top-K TSV -> Foldseek prefilter DB + unique_target_ids.txt
  - sample-1m-ids     : Sample 1,000,000 AFDB50 internal Foldseek IDs guaranteed to include
                        all 100 queries + all reference hits from foldseek_baseline_54m.tsv.gz
  - fp32-search-1m    : Exact 512-d FP32 cosine (+ optional Anchor-CSLS) search over 1M x 512 .f32
                        and emit ranked TSV for identical Recall@K evaluation
  - summarize-surv    : Summarize --survivor-log (min/p25/median/mean/p95/max & ratio to C)
  - extract-dark-qids : Extract Foldseek internal IDs from AFDB50 for Top-10 & all 164 dark queries
  - dark-overlap      : Compute query-level & pair-level overlap between Foldseek AFDB50 hits
                        and ByteFold 241.1M twilight-zone verified hits
"""

import argparse
import gzip
import json
import os
import struct
import sys
from collections import defaultdict
from typing import Dict, List, Set, Tuple

import numpy as np


def open_text(path: str):
    return gzip.open(path, "rt", encoding="utf-8", errors="ignore") if path.endswith(".gz") else open(path, "r", encoding="utf-8", errors="ignore")


def extract_acc(raw_id: str) -> str:
    s = raw_id.strip().lstrip(">").split()[0]
    if s.startswith("AF-"):
        parts = s.split("-")
        if len(parts) >= 2 and parts[1]:
            return parts[1]
    if "|" in s:
        parts = s.split("|")
        if len(parts) >= 2 and parts[1]:
            return parts[1]
    return s


def load_truth_sets(truth_path: str):
    """Load non-self local (alnTM>=0.50) and global (qTM,tTM>=0.50 & >=0.70) truth maps."""
    loc05: Dict[str, Set[str]] = defaultdict(set)
    glob05: Dict[str, Set[str]] = defaultdict(set)
    glob07: Dict[str, Set[str]] = defaultdict(set)
    with open_text(truth_path) as f:
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 9:
                continue
            try:
                alntm = float(p[6])
                qtm = float(p[7])
                ttm = float(p[8])
            except ValueError:
                continue
            qa, ta = extract_acc(p[0]), extract_acc(p[1])
            if qa == ta:
                continue
            if alntm >= 0.50:
                loc05[qa].add(ta)
            if qtm >= 0.50 and ttm >= 0.50:
                glob05[qa].add(ta)
            if qtm >= 0.70 and ttm >= 0.70:
                glob07[qa].add(ta)
    return loc05, glob05, glob07


def load_pred_ranks(pred_path: str, max_k: int = 5000) -> Dict[str, List[str]]:
    """Load ranked non-self predictions per query accession (preserving input rank order)."""
    preds: Dict[str, List[str]] = defaultdict(list)
    seen: Dict[str, Set[str]] = defaultdict(set)
    with open_text(pred_path) as f:
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 2:
                continue
            qa, ta = extract_acc(p[0]), extract_acc(p[1])
            if qa == ta or ta in seen[qa]:
                continue
            if len(preds[qa]) >= max_k:
                continue
            seen[qa].add(ta)
            preds[qa].append(ta)
    return preds


def score_truth(tmap: Dict[str, Set[str]], preds: Dict[str, List[str]], ks=(100, 500, 1000, 5000)):
    n_q = len(tmap)
    n_pairs = sum(len(v) for v in tmap.values())
    out = {"n_queries": n_q, "n_truth_pairs": n_pairs}
    for k in ks:
        rec_list, hit_list = [], []
        for q, tset in tmap.items():
            if not tset:
                continue
            top = set(preds.get(q, [])[:k])
            inter = len(top & tset)
            rec_list.append(inter / float(len(tset)))
            hit_list.append(1.0 if inter > 0 else 0.0)
        out[f"recall_at_{k}"] = round(float(np.mean(rec_list)) if rec_list else 0.0, 6)
        out[f"hit_at_{k}"] = round(float(np.mean(hit_list)) if hit_list else 0.0, 6)
    return out


def cmd_eval_hits(args):
    loc05, glob05, glob07 = load_truth_sets(args.truth)
    preds = load_pred_ranks(args.pred, max_k=args.max_k)
    ks = [int(x) for x in args.ks.split(",") if x.strip()]
    res = {
        "local_alntm_ge_050": score_truth(loc05, preds, ks),
        "global_tm_ge_050": score_truth(glob05, preds, ks),
        "global_tm_ge_070": score_truth(glob07, preds, ks),
    }
    print(json.dumps(res, indent=2))


def open_shards(base: str):
    shards = []
    if os.path.exists(f"{base}.0") and (not os.path.exists(base) or os.path.getsize(base) == 0):
        k, cum = 0, 0
        while os.path.exists(f"{base}.{k}"):
            sz = os.path.getsize(f"{base}.{k}")
            shards.append((cum, sz, open(f"{base}.{k}", "rb")))
            cum += sz
            k += 1
    else:
        shards.append((0, os.path.getsize(base), open(base, "rb")))
    return shards


def read_at(shards, off: int, length: int) -> bytes:
    rem, cur, out = length, off, bytearray()
    for start, sz, fp in shards:
        if cur < start + sz:
            l_off = cur - start
            take = min(rem, sz - l_off)
            fp.seek(l_off)
            out.extend(fp.read(take))
            cur += take
            rem -= take
            if rem == 0:
                break
    return bytes(out)


def map_tokens_to_fs_ids(raw_db: str, needed_tokens: Set[str]) -> Dict[str, int]:
    """Map exact token, truncated 31-char token, or extracted accession to Foldseek internal ID."""
    needed_accs = {extract_acc(t) for t in needed_tokens}
    found: Dict[str, int] = {}
    lookup_p = raw_db + ".lookup"
    if os.path.exists(lookup_p):
        with open(lookup_p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                p = line.split()
                if len(p) < 2:
                    continue
                rid = int(p[0])
                tok = p[1]
                acc = extract_acc(tok)
                if tok in needed_tokens:
                    found[tok] = rid
                if tok[:31] in needed_tokens and tok[:31] not in found:
                    found[tok[:31]] = rid
                if acc in needed_accs and acc not in found:
                    found[acc] = rid
                if len(found) >= len(needed_tokens) and all(a in found for a in needed_accs):
                    break
    else:
        sh = open_shards(raw_db + "_h")
        with open(raw_db + "_h.index", "r", encoding="utf-8") as f:
            for line in f:
                rid, off, ln = map(int, line.split()[:3])
                hd = read_at(sh, off, ln).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore").lstrip(">")
                tok = hd.split()[0] if hd else ""
                acc = extract_acc(tok)
                if tok in needed_tokens:
                    found[tok] = rid
                if tok[:31] in needed_tokens and tok[:31] not in found:
                    found[tok[:31]] = rid
                if acc in needed_accs and acc not in found:
                    found[acc] = rid
        for _, _, fp in sh:
            fp.close()
    return found


def cmd_build_pref(args):
    # Query DB mapping
    q_sh = open_shards(args.q_db + "_h")
    q_map: Dict[str, int] = {}
    q_all_ids: List[int] = []
    with open(args.q_db + "_h.index", "r", encoding="utf-8") as f:
        for line in f:
            rid, off, ln = map(int, line.split()[:3])
            q_all_ids.append(rid)
            hd = read_at(q_sh, off, ln).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore").lstrip(">")
            tok = hd.split()[0] if hd else ""
            q_map[tok] = rid
            q_map[tok[:31]] = rid
            q_map[extract_acc(tok)] = rid
    for _, _, fp in q_sh:
        fp.close()

    top_hits: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    needed_t: Set[str] = set()
    with open_text(args.hits_tsv) as f:
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 3:
                continue
            q, t, sc = p[0], p[1], int(p[2])
            if extract_acc(q) == extract_acc(t):
                continue
            if len(top_hits[q]) < args.top_n:
                top_hits[q].append((t, sc))
                needed_t.add(t)

    t_map = map_tokens_to_fs_ids(args.raw_db, needed_t)
    unique_tids = sorted({t_map[t] for t in needed_t if t in t_map} | {t_map[extract_acc(t)] for t in needed_t if extract_acc(t) in t_map})
    with open(args.t_ids_out, "w", encoding="utf-8") as f:
        for tid in unique_tids:
            f.write(f"{tid}\n")

    by_q: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    n_pairs = 0
    for q, lst in top_hits.items():
        qk = q_map.get(q) or q_map.get(extract_acc(q))
        if qk is None:
            continue
        for t, sc in lst:
            tk = t_map.get(t) if t in t_map else t_map.get(extract_acc(t))
            if tk is not None:
                by_q[qk].append((tk, sc))
                n_pairs += 1

    with open(args.pref_out, "wb") as fd, open(args.pref_out + ".index", "w", encoding="utf-8") as fi:
        off = 0
        for qk in sorted(set(q_all_ids)):
            blob = "".join(f"{tk}\t{sc}\t0\n" for tk, sc in by_q.get(qk, [])).encode("ascii") + b"\x00"
            fd.write(blob)
            fi.write(f"{qk}\t{off}\t{len(blob)}\n")
            off += len(blob)
    with open(args.pref_out + ".dbtype", "wb") as ft:
        ft.write(struct.pack("<i", 7))

    print(json.dumps({
        "n_queries_mapped": len(by_q),
        "n_unique_targets": len(unique_tids),
        "n_pairs": n_pairs,
    }))


def cmd_sample_1m_ids(args):
    # Mandatory IDs: all 100 queries + all reference targets in foldseek_baseline_54m.tsv.gz
    mandatory_ids: Set[int] = set()
    with open(args.q100_ids, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                mandatory_ids.add(int(s.split()[0]))

    needed_accs: Set[str] = set()
    with open_text(args.truth) as f:
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) >= 2:
                needed_accs.add(extract_acc(p[0]))
                needed_accs.add(extract_acc(p[1]))

    acc_to_id = map_tokens_to_fs_ids(args.raw_db, needed_accs)
    for rid in acc_to_id.values():
        mandatory_ids.add(rid)

    # Scan all internal IDs in raw_db.index and stride-sample up to target_n
    all_ids = []
    with open(args.raw_db + ".index", "r", encoding="utf-8") as f:
        for line in f:
            all_ids.append(int(line.split()[0]))

    target_n = args.target_n
    if len(mandatory_ids) >= target_n:
        selected = sorted(mandatory_ids)[:target_n]
    else:
        rem_pool = [rid for rid in all_ids if rid not in mandatory_ids]
        need = target_n - len(mandatory_ids)
        rng = np.random.default_rng(args.seed)
        chosen = rng.choice(len(rem_pool), size=min(need, len(rem_pool)), replace=False)
        selected = sorted(mandatory_ids | {rem_pool[int(i)] for i in chosen})

    with open(args.out_ids, "w", encoding="utf-8") as f:
        for rid in selected:
            f.write(f"{rid}\n")

    print(json.dumps({
        "target_n": target_n,
        "selected_n": len(selected),
        "mandatory_n": len(mandatory_ids),
        "truth_accs_mapped": len(acc_to_id),
        "truth_accs_total": len(needed_accs),
    }, indent=2))


def load_cbin_ids(cbin_path: str) -> List[str]:
    with open(cbin_path, "rb") as f:
        hdr = f.read(128)
        _, ver = struct.unpack_from("<2I", hdr, 0)
        if ver == 2:
            n_items = struct.unpack_from("<Q", hdr, 24)[0]
            ids_off = struct.unpack_from("<Q", hdr, 48)[0]
            f.seek(ids_off)
        else:
            n_items = struct.unpack_from("<I", hdr, 8)[0]
            f.seek(32)
        raw = f.read(n_items * 32)
    return [raw[i * 32:(i + 1) * 32].split(b"\x00", 1)[0].decode("ascii", errors="ignore") for i in range(n_items)]


def cmd_fp32_search_1m(args):
    q_ids = load_cbin_ids(args.q_cbin)
    db_ids = load_cbin_ids(args.db_cbin)
    dim = args.dim
    Q = np.fromfile(args.q_f32, dtype=np.float32).reshape(len(q_ids), dim)
    DB = np.memmap(args.db_f32, dtype=np.float32, mode="r", shape=(len(db_ids), dim))

    # Optional FP32 Anchor-CSLS using 1,024 frozen SCOPe40 anchors (same k_a=10, alpha=0.5)
    db_bias = np.zeros(len(db_ids), dtype=np.float32)
    if args.anc_f32:
        A = np.fromfile(args.anc_f32, dtype=np.float32).reshape(-1, dim)
        chunk = 50000
        for s in range(0, len(db_ids), chunk):
            e = min(s + chunk, len(db_ids))
            sims_a = A @ np.asarray(DB[s:e], dtype=np.float32).T  # (M, chunk)
            top10 = np.partition(sims_a, sims_a.shape[0] - 10, axis=0)[-10:, :]
            db_bias[s:e] = 0.5 * top10.mean(axis=0)

    # Stream dot products in chunks so peak RAM stays minimal
    topk = args.topk
    n_q = len(q_ids)
    best_sc = np.full((n_q, topk), -1e9, dtype=np.float32)
    best_idx = np.full((n_q, topk), -1, dtype=np.int32)

    chunk = 100000
    for s in range(0, len(db_ids), chunk):
        e = min(s + chunk, len(db_ids))
        blk = np.asarray(DB[s:e], dtype=np.float32)
        sims = Q @ blk.T
        if args.anc_f32:
            sims -= db_bias[None, s:e]
        k_loc = min(topk, e - s)
        part = np.argpartition(sims, sims.shape[1] - k_loc, axis=1)[:, -k_loc:]
        rows = np.arange(n_q)[:, None]
        sc_loc = sims[rows, part]
        idx_loc = part + s

        comb_sc = np.concatenate([best_sc, sc_loc], axis=1)
        comb_idx = np.concatenate([best_idx, idx_loc], axis=1)
        keep = np.argpartition(comb_sc, comb_sc.shape[1] - topk, axis=1)[:, -topk:]
        best_sc = comb_sc[rows, keep]
        best_idx = comb_idx[rows, keep]

    with open(args.out_tsv, "w", encoding="utf-8") as fo:
        for qi in range(n_q):
            ord_i = np.argsort(-best_sc[qi])
            qid = q_ids[qi]
            for j in ord_i:
                idx = int(best_idx[qi, j])
                if idx >= 0:
                    fo.write(f"{qid}\t{db_ids[idx]}\t{best_sc[qi, j]:.6f}\n")
    print(f"[fp32-search-1m] Wrote {n_q} x {topk} FP32 hits -> {args.out_tsv}")


def cmd_summarize_surv(args):
    vals = []
    with open(args.surv_log, "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split("\t")
            if len(p) >= 3:
                vals.append(int(p[2]))
    arr = np.array(vals, dtype=np.float64)
    c_val = float(args.cascade_c)
    out = {
        "n_queries": int(len(arr)),
        "cascade_C": int(args.cascade_c),
        "min": int(arr.min()) if len(arr) else 0,
        "p25": round(float(np.percentile(arr, 25)), 1) if len(arr) else 0.0,
        "median": round(float(np.median(arr)), 1) if len(arr) else 0.0,
        "mean": round(float(arr.mean()), 1) if len(arr) else 0.0,
        "p95": round(float(np.percentile(arr, 95)), 1) if len(arr) else 0.0,
        "max": int(arr.max()) if len(arr) else 0,
        "mean_over_C": round(float(arr.mean() / c_val), 4) if (len(arr) and c_val > 0) else 0.0,
        "max_over_C": round(float(arr.max() / c_val), 4) if (len(arr) and c_val > 0) else 0.0,
    }
    print(json.dumps(out, indent=2))


def cmd_extract_dark_qids(args):
    # Top-10 independent dark queries (exact Supp. Table 1 accessions)
    top10_accs = {
        "O83763", "O67900", "Q09245", "P29581", "O66616",
        "P29580", "O67130", "O67492", "Q45603", "Q58173",
    }
    # All 164 strict twilight-zone dark queries from Stage 3 verified alignments
    tw164_accs: Set[str] = set()
    with open_text(args.verified_gz) as f:
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 9:
                continue
            qa, ta = extract_acc(p[0]), extract_acc(p[1])
            if qa == ta:
                continue
            if float(p[2]) < 0.20 and float(p[6]) >= 0.60 and float(p[7]) >= 0.50 and float(p[8]) >= 0.50:
                tw164_accs.add(qa)

    all_need = top10_accs | tw164_accs
    acc_to_id = map_tokens_to_fs_ids(args.dark_q_db, all_need)
    top10_ids = sorted({acc_to_id[a] for a in top10_accs if a in acc_to_id})
    tw164_ids = sorted({acc_to_id[a] for a in tw164_accs if a in acc_to_id})

    with open(args.out_top10_ids, "w", encoding="utf-8") as f:
        for rid in top10_ids:
            f.write(f"{rid}\n")
    with open(args.out_164_ids, "w", encoding="utf-8") as f:
        for rid in tw164_ids:
            f.write(f"{rid}\n")
    print(json.dumps({
        "top10_requested": len(top10_accs),
        "top10_matched": len(top10_ids),
        "tw164_detected": len(tw164_accs),
        "tw164_matched": len(tw164_ids),
    }, indent=2))


def cmd_dark_overlap(args):
    # ByteFold strict twilight pairs (from 241.1M Stage 3 verified alignments)
    bf_by_q: Dict[str, Set[str]] = defaultdict(set)
    with open_text(args.bf_verified_gz) as f:
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 9:
                continue
            qa, ta = extract_acc(p[0]), extract_acc(p[1])
            if qa == ta:
                continue
            if float(p[2]) < 0.20 and float(p[6]) >= 0.60 and float(p[7]) >= 0.50 and float(p[8]) >= 0.50:
                bf_by_q[qa].add(ta)

    # Foldseek AFDB50 hits (all non-self + strict twilight subset)
    fs_any_by_q: Dict[str, Set[str]] = defaultdict(set)
    fs_tw_by_q: Dict[str, Set[str]] = defaultdict(set)
    with open_text(args.fs_tsv) as f:
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 9:
                continue
            qa, ta = extract_acc(p[0]), extract_acc(p[1])
            if qa == ta:
                continue
            try:
                fid, alntm, qtm, ttm = float(p[2]), float(p[6]), float(p[7]), float(p[8])
            except ValueError:
                continue
            if alntm >= 0.50:
                fs_any_by_q[qa].add(ta)
            if fid < 0.20 and alntm >= 0.60 and qtm >= 0.50 and ttm >= 0.50:
                fs_tw_by_q[qa].add(ta)

    eval_qs = sorted(set(args.focus_accs.split(",")) if args.focus_accs else set(bf_by_q.keys()))
    q_both_tw = sum(1 for q in eval_qs if bf_by_q.get(q) and fs_tw_by_q.get(q))
    q_bf_only_tw = sum(1 for q in eval_qs if bf_by_q.get(q) and not fs_tw_by_q.get(q))
    q_fs_any = sum(1 for q in eval_qs if fs_any_by_q.get(q))
    bf_pairs = {(q, t) for q in eval_qs for t in bf_by_q.get(q, set())}
    fs_tw_pairs = {(q, t) for q in eval_qs for t in fs_tw_by_q.get(q, set())}
    fs_any_pairs = {(q, t) for q in eval_qs for t in fs_any_by_q.get(q, set())}

    out = {
        "n_eval_queries": len(eval_qs),
        "queries_with_bf_twilight": sum(1 for q in eval_qs if bf_by_q.get(q)),
        "queries_with_fs_any_tm05": q_fs_any,
        "queries_with_fs_twilight": sum(1 for q in eval_qs if fs_tw_by_q.get(q)),
        "queries_overlap_both_twilight": q_both_tw,
        "queries_bf_incremental_twilight_not_in_fs_afdb50": q_bf_only_tw,
        "query_overlap_rate_twilight": round(q_both_tw / max(1, len(eval_qs)), 4),
        "bf_twilight_pairs_total": len(bf_pairs),
        "fs_twilight_pairs_total": len(fs_tw_pairs),
        "exact_pair_overlap_twilight": len(bf_pairs & fs_tw_pairs),
        "bf_pairs_found_in_fs_any_tm05": len(bf_pairs & fs_any_pairs),
        "bf_incremental_twilight_pairs": len(bf_pairs - fs_tw_pairs),
    }
    print(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("eval-hits")
    p1.add_argument("pred")
    p1.add_argument("truth")
    p1.add_argument("--ks", default="100,500,1000,5000")
    p1.add_argument("--max-k", type=int, default=5000)
    p1.set_defaults(func=cmd_eval_hits)

    p2 = sub.add_parser("build-pref")
    p2.add_argument("hits_tsv")
    p2.add_argument("top_n", type=int)
    p2.add_argument("q_db")
    p2.add_argument("raw_db")
    p2.add_argument("t_ids_out")
    p2.add_argument("pref_out")
    p2.set_defaults(func=cmd_build_pref)

    p3 = sub.add_parser("sample-1m-ids")
    p3.add_argument("q100_ids")
    p3.add_argument("truth")
    p3.add_argument("raw_db")
    p3.add_argument("out_ids")
    p3.add_argument("--target-n", type=int, default=1000000)
    p3.add_argument("--seed", type=int, default=42)
    p3.set_defaults(func=cmd_sample_1m_ids)

    p4 = sub.add_parser("fp32-search-1m")
    p4.add_argument("q_cbin")
    p4.add_argument("q_f32")
    p4.add_argument("db_cbin")
    p4.add_argument("db_f32")
    p4.add_argument("out_tsv")
    p4.add_argument("--anc-f32", default="")
    p4.add_argument("--dim", type=int, default=512)
    p4.add_argument("--topk", type=int, default=5000)
    p4.set_defaults(func=cmd_fp32_search_1m)

    p5 = sub.add_parser("summarize-surv")
    p5.add_argument("surv_log")
    p5.add_argument("cascade_c", type=int)
    p5.set_defaults(func=cmd_summarize_surv)

    p6 = sub.add_parser("extract-dark-qids")
    p6.add_argument("verified_gz")
    p6.add_argument("dark_q_db")
    p6.add_argument("out_top10_ids")
    p6.add_argument("out_164_ids")
    p6.set_defaults(func=cmd_extract_dark_qids)

    p7 = sub.add_parser("dark-overlap")
    p7.add_argument("bf_verified_gz")
    p7.add_argument("fs_tsv")
    p7.add_argument("--focus-accs", default="")
    p7.set_defaults(func=cmd_dark_overlap)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
