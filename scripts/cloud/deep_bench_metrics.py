#!/usr/bin/env python3
"""
Reusable publication-grade metrics and analysis helpers for Stage 4
(4_reviewer_deep_bench.sh). Zero external Python dependencies (stdlib only).

Subcommands:
  - recall          : Compute Recall@K against Foldseek truth TSV(.gz)
  - hubness         : Compute Top-K in-degree hubness (max_hub, top100_share, Gini, skewness)
  - stratified      : Compute 66.7M twilight-zone stratified Recall@K CSV (C=0 vs C=40000)
  - select-pairs    : Select balanced non-self Top-N candidate pairs for Stage 4.6 verification
"""

import argparse
import csv
import gzip
import json
import math
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

AF_ID_RE = re.compile(r"^AF-([A-Za-z0-9]+)(?:-\d+)?-F\d+")


def extract_acc(raw_id: str) -> str:
    s = raw_id.strip().lstrip(">").split()[0]
    m = AF_ID_RE.match(s)
    if m:
        return m.group(1)
    if "|" in s:
        parts = s.split("|")
        if len(parts) >= 2 and parts[1]:
            return parts[1]
    return s


def open_text(path: str):
    return gzip.open(path, "rt", encoding="utf-8", errors="ignore") if path.endswith(".gz") else open(path, "r", encoding="utf-8", errors="ignore")


def read_fasta_lengths(fa_path: str) -> Dict[str, int]:
    lens: Dict[str, int] = {}
    if not fa_path or not os.path.isfile(fa_path):
        return lens
    cur_id = None
    cur_len = 0
    with open_text(fa_path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cur_id is not None:
                    lens[cur_id] = cur_len
                    lens[cur_id[:31]] = cur_len
                    lens[extract_acc(cur_id)] = cur_len
                cur_id = s[1:].split()[0]
                cur_len = 0
            else:
                cur_len += len(s)
        if cur_id is not None:
            lens[cur_id] = cur_len
            lens[cur_id[:31]] = cur_len
            lens[extract_acc(cur_id)] = cur_len
    return lens


def load_ranked_predictions(tsv_path: str, max_k: int = 5000) -> Dict[str, List[str]]:
    """Load ranked non-self target predictions per query (preserves rank order)."""
    preds: Dict[str, List[str]] = defaultdict(list)
    seen: Dict[str, Set[str]] = defaultdict(set)
    with open_text(tsv_path) as f:
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 2:
                continue
            q, t = p[0].strip(), p[1].strip()
            if not q or not t:
                continue
            qa, ta = extract_acc(q), extract_acc(t)
            if q == t or qa == ta:
                continue
            if len(preds[q]) >= max_k:
                continue
            if ta not in seen[q]:
                seen[q].add(ta)
                preds[q].append(ta)
    return preds


def load_truth_pairs(truth_tsv: str) -> List[Dict[str, Any]]:
    """Load non-self Foldseek alignment rows with normalized fident and TM-scores."""
    rows: List[Dict[str, Any]] = []
    best: Dict[Tuple[str, str], Dict[str, Any]] = {}
    with open_text(truth_tsv) as f:
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 9:
                continue
            q, t = p[0].strip(), p[1].strip()
            qa, ta = extract_acc(q), extract_acc(t)
            if q == t or qa == ta:
                continue
            try:
                fident = float(p[2])
                if fident > 1.0:
                    fident /= 100.0
                alnlen = int(p[3])
                alntm = float(p[6])
                qtm = float(p[7])
                ttm = float(p[8])
            except ValueError:
                continue
            if not all(math.isfinite(x) for x in (fident, alntm, qtm, ttm)) or alnlen <= 0:
                continue
            rec = {
                "q_id": q,
                "t_id": t,
                "q_acc": qa,
                "t_acc": ta,
                "fident": fident,
                "alnlen": alnlen,
                "alntm": alntm,
                "qtm": qtm,
                "ttm": ttm,
            }
            key = (qa, ta)
            prev = best.get(key)
            if prev is None or rec["alntm"] > prev["alntm"]:
                best[key] = rec
    rows.extend(best.values())
    return rows


def build_pred_lookup(preds: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Index predictions by exact ID, 31-char prefix, and canonical accession."""
    idx: Dict[str, List[str]] = {}
    for q, lst in preds.items():
        idx[q] = lst
        idx[q[:31]] = lst
        qa = extract_acc(q)
        if qa not in idx:
            idx[qa] = lst
    return idx


def compute_recall_for_truth_map(
    truth_by_q: Dict[str, Set[str]],
    pred_lookup: Dict[str, List[str]],
    ks: Sequence[int],
) -> Dict[str, Any]:
    """Macro-averaged Recall@K across queries with >= 1 truth target."""
    valid_qs = [q for q, tset in truth_by_q.items() if tset]
    n_pairs = sum(len(truth_by_q[q]) for q in valid_qs)
    out: Dict[str, Any] = {
        "n_queries": len(valid_qs),
        "n_truth_pairs": n_pairs,
    }
    for k in ks:
        if not valid_qs:
            out[f"recall_at_{k}"] = 0.0
            continue
        vals = []
        for q in valid_qs:
            tset = truth_by_q[q]
            plist = pred_lookup.get(q) or pred_lookup.get(q[:31]) or pred_lookup.get(extract_acc(q)) or []
            top_k = set(plist[:k])
            vals.append(len(tset & top_k) / float(len(tset)))
        out[f"recall_at_{k}"] = round(sum(vals) / float(len(vals)), 6)
    return out


def compute_gini(counts: Sequence[int]) -> float:
    """Exact Gini coefficient over non-negative counts (0 = uniform, 1 = maximal concentration)."""
    n = len(counts)
    if n <= 1:
        return 0.0
    total = sum(counts)
    if total <= 0:
        return 0.0
    s = sorted(counts)
    weighted = 0.0
    for i, x in enumerate(s, start=1):
        weighted += (2 * i - n - 1) * x
    return float(weighted / (n * total))


def compute_skewness(counts: Sequence[int]) -> float:
    """Fisher-Pearson skewness (g1) of hit target in-degrees."""
    n = len(counts)
    if n < 3:
        return 0.0
    mean = sum(counts) / float(n)
    m2 = sum((x - mean) ** 2 for x in counts) / float(n)
    if m2 <= 1e-18:
        return 0.0
    m3 = sum((x - mean) ** 3 for x in counts) / float(n)
    return float(m3 / (m2 ** 1.5))


def compute_hubness_stats(tsv_path: str, topk: int = 500) -> Dict[str, Any]:
    per_q_count: Dict[str, int] = defaultdict(int)
    per_q_seen: Dict[str, Set[str]] = defaultdict(set)
    indeg: Counter = Counter()

    with open_text(tsv_path) as f:
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 2:
                continue
            q, t = p[0].strip(), p[1].strip()
            qa, ta = extract_acc(q), extract_acc(t)
            if q == t or qa == ta:
                continue
            if per_q_count[q] >= topk:
                continue
            if ta in per_q_seen[q]:
                continue
            per_q_seen[q].add(ta)
            per_q_count[q] += 1
            indeg[ta] += 1

    n_queries = len(per_q_count)
    total_hits = sum(indeg.values())
    freqs = sorted(indeg.values(), reverse=True)
    max_hub = freqs[0] if freqs else 0
    top100_sum = sum(freqs[:100])
    top100_share = (top100_sum / float(total_hits)) if total_hits > 0 else 0.0
    gini = compute_gini(freqs)
    skew = compute_skewness(freqs)

    return {
        "topk": topk,
        "n_queries": n_queries,
        "total_non_self_hits": total_hits,
        "unique_targets_hit": len(freqs),
        "max_hub_freq": int(max_hub),
        "max_hub_rate": round((max_hub / float(n_queries)) if n_queries > 0 else 0.0, 6),
        "top100_hub_hits": int(top100_sum),
        "top100_hub_share": round(top100_share, 6),
        "indegree_gini": round(gini, 6),
        "indegree_skewness": round(skew, 6),
        "top10_hub_freqs": [int(x) for x in freqs[:10]],
    }


def compute_stratified_recall(
    truth_tsv: str,
    q_aa_fa: str,
    modes: List[Tuple[str, int, str]],
    ks: Sequence[int] = (100, 500, 1000, 5000),
) -> List[Dict[str, Any]]:
    truth_rows = load_truth_pairs(truth_tsv)
    q_lens = read_fasta_lengths(q_aa_fa)

    # Build stratified truth_by_q maps: (axis, stratum_name) -> {q_acc -> set(t_acc)}
    strata_defs: List[Tuple[str, str, Any]] = [
        ("overall", "all_tm_ge_0.50", lambda r: r["alntm"] >= 0.50),
        ("fident", "fident_lt_0.20", lambda r: r["alntm"] >= 0.50 and r["fident"] < 0.20),
        ("fident", "fident_0.20_0.30", lambda r: r["alntm"] >= 0.50 and 0.20 <= r["fident"] <= 0.30),
        ("fident", "fident_gt_0.30", lambda r: r["alntm"] >= 0.50 and r["fident"] > 0.30),
        ("alntmscore", "alntm_ge_0.50", lambda r: r["alntm"] >= 0.50),
        ("alntmscore", "alntm_ge_0.70", lambda r: r["alntm"] >= 0.70),
        ("qlen", "qlen_lt_100", lambda r: r["alntm"] >= 0.50 and 0 < q_lens.get(r["q_acc"], q_lens.get(r["q_id"], 0)) < 100),
        ("qlen", "qlen_100_400", lambda r: r["alntm"] >= 0.50 and 100 <= q_lens.get(r["q_acc"], q_lens.get(r["q_id"], 0)) <= 400),
        ("qlen", "qlen_gt_400", lambda r: r["alntm"] >= 0.50 and q_lens.get(r["q_acc"], q_lens.get(r["q_id"], 0)) > 400),
    ]

    strata_maps: List[Tuple[str, str, Dict[str, Set[str]]]] = []
    for axis, sname, pred_fn in strata_defs:
        tmap: Dict[str, Set[str]] = defaultdict(set)
        for r in truth_rows:
            if pred_fn(r):
                tmap[r["q_acc"]].add(r["t_acc"])
        strata_maps.append((axis, sname, tmap))

    csv_rows: List[Dict[str, Any]] = []
    max_k = max(ks)
    for mode_name, cascade_c, pred_tsv in modes:
        preds = load_ranked_predictions(pred_tsv, max_k=max_k)
        plookup = build_pred_lookup(preds)
        for axis, sname, tmap in strata_maps:
            stats = compute_recall_for_truth_map(tmap, plookup, ks)
            row = {
                "mode": mode_name,
                "cascade_C": cascade_c,
                "stratum_axis": axis,
                "stratum_name": sname,
                "n_queries": stats["n_queries"],
                "n_truth_pairs": stats["n_truth_pairs"],
            }
            for k in ks:
                row[f"recall_at_{k}"] = stats[f"recall_at_{k}"]
            csv_rows.append(row)
    return csv_rows


def compute_recall_diagnostics(
    truth_tsv: str,
    modes: List[Tuple[str, int, str]],
) -> Dict[str, Any]:
    """
    Compute 4 diagnostic recall suites against Foldseek 66.7M truth (zero extra search):
      1. Global-homolog Recall@100/500/1000/5000 (qtm>=0.5 & ttm>=0.5; qtm>=0.7 & ttm>=0.7)
      2. Cap-normalized Recall@100/500: hits / min(K, |GT|)
      3. Top-10 & Top-50 strongest Foldseek homologs (sorted by alntmscore desc) coverage at K=100/500/1000/5000
      4. Query-level Hit@100/500 (>=1 truth hit) & Precision@100/500
    """
    truth_rows = load_truth_pairs(truth_tsv)
    ks_full = (100, 500, 1000, 5000)
    ks_short = (100, 500)

    by_q_all: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    gt_all: Dict[str, Set[str]] = defaultdict(set)
    gt_glob05: Dict[str, Set[str]] = defaultdict(set)
    gt_glob07: Dict[str, Set[str]] = defaultdict(set)

    for r in truth_rows:
        q, t = r["q_acc"], r["t_acc"]
        if r["alntm"] >= 0.50:
            by_q_all[q].append(r)
            gt_all[q].add(t)
        if r["qtm"] >= 0.50 and r["ttm"] >= 0.50:
            gt_glob05[q].add(t)
        if r["qtm"] >= 0.70 and r["ttm"] >= 0.70:
            gt_glob07[q].add(t)

    gt_top10: Dict[str, Set[str]] = {}
    gt_top50: Dict[str, Set[str]] = {}
    for q, lst in by_q_all.items():
        lst_sorted = sorted(lst, key=lambda x: (x["alntm"], x["qtm"], x["ttm"]), reverse=True)
        gt_top10[q] = {x["t_acc"] for x in lst_sorted[:10]}
        gt_top50[q] = {x["t_acc"] for x in lst_sorted[:50]}

    def cap_norm_hit_prec(tmap: Dict[str, Set[str]], plookup: Dict[str, List[str]], ks: Sequence[int]) -> Dict[str, Any]:
        valid_qs = [q for q, tset in tmap.items() if tset]
        out: Dict[str, Any] = {
            "n_queries": len(valid_qs),
            "n_truth_pairs": sum(len(tmap[q]) for q in valid_qs),
        }
        for k in ks:
            if not valid_qs:
                out[f"cap_norm_recall_at_{k}"] = 0.0
                out[f"hit_at_{k}"] = 0.0
                out[f"precision_at_{k}"] = 0.0
                continue
            cn_vals, hit_vals, prec_vals = [], [], []
            for q in valid_qs:
                tset = tmap[q]
                plist = plookup.get(q) or plookup.get(q[:31]) or plookup.get(extract_acc(q)) or []
                topk_list = plist[:k]
                hits = len(tset & set(topk_list))
                cn_vals.append(hits / float(min(k, len(tset))))
                hit_vals.append(1.0 if hits >= 1 else 0.0)
                denom_p = min(k, len(topk_list)) if topk_list else k
                prec_vals.append(hits / float(max(1, denom_p)))
            out[f"cap_norm_recall_at_{k}"] = round(sum(cn_vals) / float(len(valid_qs)), 6)
            out[f"hit_at_{k}"] = round(sum(hit_vals) / float(len(valid_qs)), 6)
            out[f"precision_at_{k}"] = round(sum(prec_vals) / float(len(valid_qs)), 6)
        return out

    gt_sizes = sorted(len(v) for v in gt_all.values())
    glob05_sizes = sorted(len(v) for v in gt_glob05.values())
    results: Dict[str, Any] = {
        "truth_summary": {
            "n_queries_alntm_ge_0.5": len(gt_all),
            "alntm_ge_0.5_hits_per_query_median": int(statistics.median(gt_sizes)) if gt_sizes else 0,
            "n_queries_global_0.5": len(gt_glob05),
            "global_0.5_hits_per_query_median": int(statistics.median(glob05_sizes)) if glob05_sizes else 0,
            "n_queries_global_0.7": len(gt_glob07),
        },
        "modes": {},
    }

    for mode_name, cascade_c, pred_tsv in modes:
        preds = load_ranked_predictions(pred_tsv, max_k=5000)
        plookup = build_pred_lookup(preds)
        results["modes"][mode_name] = {
            "cascade_C": cascade_c,
            "global_homolog_recall_tm05": compute_recall_for_truth_map(gt_glob05, plookup, ks_full),
            "global_homolog_recall_tm07": compute_recall_for_truth_map(gt_glob07, plookup, ks_full),
            "strongest_top10_recall": compute_recall_for_truth_map(gt_top10, plookup, ks_full),
            "strongest_top50_recall": compute_recall_for_truth_map(gt_top50, plookup, ks_full),
            "cap_norm_hit_prec_alntm05": cap_norm_hit_prec(gt_all, plookup, ks_short),
            "cap_norm_hit_prec_global05": cap_norm_hit_prec(gt_glob05, plookup, ks_short),
        }
    return results


def select_balanced_top_pairs(hits_tsv: str, max_pairs: int = 2000) -> List[Tuple[str, str, int]]:
    """
    Round-robin selection across queries (sorted by score desc within each rank tier)
    excluding self-hits, up to max_pairs total candidate pairs.
    Ensures broad dark-query coverage while prioritizing highest-scoring candidates.
    """
    by_q: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    seen_q: Dict[str, Set[str]] = defaultdict(set)
    with open_text(hits_tsv) as f:
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 3:
                continue
            q, t = p[0].strip(), p[1].strip()
            qa, ta = extract_acc(q), extract_acc(t)
            if q == t or qa == ta:
                continue
            if ta in seen_q[q]:
                continue
            seen_q[q].add(ta)
            try:
                sc = int(p[2])
            except ValueError:
                continue
            by_q[q].append((t, sc))

    selected: List[Tuple[str, str, int]] = []
    if not by_q:
        return selected
    max_depth = max(len(v) for v in by_q.values())
    for rank_idx in range(max_depth):
        tier: List[Tuple[int, str, str]] = []
        for q, lst in by_q.items():
            if rank_idx < len(lst):
                t, sc = lst[rank_idx]
                tier.append((sc, q, t))
        tier.sort(key=lambda x: (-x[0], x[1], x[2]))
        for sc, q, t in tier:
            selected.append((q, t, sc))
            if len(selected) >= max_pairs:
                return selected
    return selected


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 4 deep-bench metric utilities")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("recall")
    p_rec.add_argument("pred_tsv")
    p_rec.add_argument("truth_tsv")
    p_rec.add_argument("--ks", default="100,500,1000,5000")
    p_rec.add_argument("--min-alntm", type=float, default=0.50)

    p_hub = sub.add_parser("hubness")
    p_hub.add_argument("pred_tsv")
    p_hub.add_argument("--topk", type=int, default=500)

    p_str = sub.add_parser("stratified")
    p_str.add_argument("truth_tsv")
    p_str.add_argument("q_aa_fa")
    p_str.add_argument("exact_c0_tsv")
    p_str.add_argument("cascade_tsv")
    p_str.add_argument("cascade_c", type=int)
    p_str.add_argument("out_csv")

    p_diag = sub.add_parser("diagnostics")
    p_diag.add_argument("truth_tsv")
    p_diag.add_argument("exact_c0_tsv")
    p_diag.add_argument("cascade_tsv")
    p_diag.add_argument("cascade_c", type=int)
    p_diag.add_argument("out_json")

    p_sel = sub.add_parser("select-pairs")
    p_sel.add_argument("hits_tsv")
    p_sel.add_argument("out_tsv")
    p_sel.add_argument("--max-pairs", type=int, default=2000)

    args = ap.parse_args()

    if args.cmd == "recall":
        ks = [int(x) for x in args.ks.split(",") if x.strip()]
        trows = load_truth_pairs(args.truth_tsv)
        tmap: Dict[str, Set[str]] = defaultdict(set)
        for r in trows:
            if r["alntm"] >= args.min_alntm:
                tmap[r["q_acc"]].add(r["t_acc"])
        preds = load_ranked_predictions(args.pred_tsv, max_k=max(ks))
        res = compute_recall_for_truth_map(tmap, build_pred_lookup(preds), ks)
        print(json.dumps(res, indent=2))
    elif args.cmd == "hubness":
        res = compute_hubness_stats(args.pred_tsv, topk=args.topk)
        print(json.dumps(res, indent=2))
    elif args.cmd == "stratified":
        rows = compute_stratified_recall(
            args.truth_tsv,
            args.q_aa_fa,
            [
                ("exact_C0", 0, args.exact_c0_tsv),
                (f"cascade_C{args.cascade_c}", args.cascade_c, args.cascade_tsv),
            ],
            ks=(100, 500, 1000, 5000),
        )
        os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
        fields = [
            "mode", "cascade_C", "stratum_axis", "stratum_name",
            "n_queries", "n_truth_pairs",
            "recall_at_100", "recall_at_500", "recall_at_1000", "recall_at_5000",
        ]
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"[stratified] Wrote {len(rows)} rows -> {args.out_csv}")
    elif args.cmd == "diagnostics":
        res = compute_recall_diagnostics(
            args.truth_tsv,
            [
                ("exact_C0", 0, args.exact_c0_tsv),
                (f"cascade_C{args.cascade_c}", args.cascade_c, args.cascade_tsv),
            ],
        )
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"[diagnostics] Wrote 4-group 66.7M recall diagnostics -> {args.out_json}")
    elif args.cmd == "select-pairs":
        pairs = select_balanced_top_pairs(args.hits_tsv, max_pairs=args.max_pairs)
        os.makedirs(os.path.dirname(os.path.abspath(args.out_tsv)), exist_ok=True)
        with open(args.out_tsv, "w", encoding="utf-8") as f:
            for q, t, sc in pairs:
                f.write(f"{q}\t{t}\t{sc}\n")
        print(f"[select-pairs] Selected {len(pairs):,} balanced non-self pairs across {len({q for q,_,_ in pairs}):,} queries -> {args.out_tsv}")


if __name__ == "__main__":
    main()
