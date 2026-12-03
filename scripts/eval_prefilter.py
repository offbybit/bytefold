#!/usr/bin/env python3
"""
Frozen Stage-1 Prefilter Evaluator for biobit/exp01_3di (SCOPe40 All-vs-All).

Evaluates any ranked Top-K candidate list (TSV: query_id, target_id [, score])
against SCOPe40 domain metadata (scope40_meta.tsv).

Metrics (Foldseek SCOPe40 benchmark standard):
  - Family:
      TP = same family (excluding self)
      FP = different fold
  - Superfamily (remote):
      TP = same superfamily AND different family (strictly excluding self & same family)
      FP = different fold (same-family hits are ignored, neither TP nor FP)
  - Fold:
      TP = same fold AND different superfamily (excluding self, same family & same superfamily)
      FP = different fold (same-family and same-superfamily hits are ignored)

For each level, reports:
  - Recall@100: fraction of true positives found in Top-100 non-self candidates
  - Recall@500: fraction of true positives found in Top-500 non-self candidates
  - Sens@1stFP: fraction of true positives found strictly before the 1st different-Fold hit

Also reports the exact same metrics on the Rare Superfamily subset (superfamily size <= 5).
"""

import argparse
import csv
import math
import os
import sys
import unittest
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple


def load_metadata(meta_path: str) -> Dict[str, Dict[str, str]]:
    """Load scope40_meta.tsv into domain_id -> record dict."""
    meta: Dict[str, Dict[str, str]] = {}
    with open(meta_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = {"domain_id", "class", "fold", "superfamily", "family", "length"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"Metadata missing required columns {required}, got {reader.fieldnames}"
            )
        for row in reader:
            did = row["domain_id"].strip()
            if not did:
                continue
            meta[did] = {
                "domain_id": did,
                "class": row["class"].strip(),
                "fold": row["fold"].strip(),
                "superfamily": row["superfamily"].strip(),
                "family": row["family"].strip(),
                "length": row["length"].strip(),
            }
    return meta


def load_candidates(
    cand_path: str,
    valid_domains: Optional[set] = None,
    max_k: int = 500,
    sort_by_score: Optional[str] = None,
) -> Dict[str, List[str]]:
    """
    Load ranked candidates TSV (query_id, target_id [, score ...]).
    - Strips self-hits (query_id == target_id).
    - Deduplicates targets per query (keeping best rank / best score).
    - If sort_by_score is 'desc' or 'asc', sorts each query's hits by column 3 (float).
    - Truncates to top max_k non-self hits per query.
    """
    raw_hits: Dict[str, List[Tuple[str, float, int]]] = defaultdict(list)
    with open(cand_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            q, t = parts[0].strip(), parts[1].strip()
            # Skip header line if present
            if line_idx == 0 and q.lower() in ("query", "query_id"):
                continue
            if valid_domains is not None and (q not in valid_domains or t not in valid_domains):
                continue
            if q == t:
                continue
            score = 0.0
            if sort_by_score is not None and len(parts) >= 3:
                score = float(parts[2])
            raw_hits[q].append((t, score, line_idx))

    ranked: Dict[str, List[str]] = {}
    for q, hits in raw_hits.items():
        if sort_by_score == "desc":
            hits.sort(key=lambda x: (-x[1], x[2]))
        elif sort_by_score == "asc":
            hits.sort(key=lambda x: (x[1], x[2]))
        seen = set()
        dedup: List[str] = []
        for t, _, _ in hits:
            if t not in seen:
                seen.add(t)
                dedup.append(t)
                if len(dedup) >= max_k:
                    break
        ranked[q] = dedup
    return ranked


def evaluate_predictions(
    meta: Dict[str, Dict[str, str]],
    candidates: Dict[str, List[str]],
    rare_sf_max_size: int = 5,
) -> List[Dict[str, object]]:
    """
    Compute Family, Superfamily (remote), and Fold metrics on:
      - subset = 'all'
      - subset = 'rare_sf_le5' (queries whose superfamily has <= rare_sf_max_size members)
    Returns a list of structured metric dicts ready for CSV/Markdown output.
    """
    fam_counts = Counter(m["family"] for m in meta.values())
    sf_counts = Counter(m["superfamily"] for m in meta.values())
    fold_counts = Counter(m["fold"] for m in meta.values())

    subsets = ("all", f"rare_sf_le{rare_sf_max_size}")
    levels = ("Family", "Superfamily (remote)", "Fold")

    # accumulators[(subset, level)] = [n_queries, sum_r100, sum_r500, sum_s1fp]
    acc: Dict[Tuple[str, str], List[float]] = {
        (sub, lvl): [0, 0.0, 0.0, 0.0] for sub in subsets for lvl in levels
    }

    for qid, qm in meta.items():
        q_fam = qm["family"]
        q_sf = qm["superfamily"]
        q_fold = qm["fold"]

        n_pos_fam = fam_counts[q_fam] - 1
        n_pos_sf = sf_counts[q_sf] - fam_counts[q_fam]
        n_pos_fold = fold_counts[q_fold] - sf_counts[q_sf]

        is_rare_sf = sf_counts[q_sf] <= rare_sf_max_size
        active_subsets = ("all", f"rare_sf_le{rare_sf_max_size}") if is_rare_sf else ("all",)

        hits = candidates.get(qid, [])

        # Scan ranked non-self hits once
        tp_fam_100 = tp_fam_500 = tp_fam_1fp = 0
        tp_sf_100 = tp_sf_500 = tp_sf_1fp = 0
        tp_fold_100 = tp_fold_500 = tp_fold_1fp = 0
        seen_fp = False

        for rank_idx, tid in enumerate(hits):
            if tid == qid or tid not in meta:
                continue
            tm = meta[tid]
            t_fold = tm["fold"]
            if t_fold != q_fold:
                seen_fp = True
                continue

            t_sf = tm["superfamily"]
            t_fam = tm["family"]

            if t_fam == q_fam:
                if rank_idx < 100:
                    tp_fam_100 += 1
                if rank_idx < 500:
                    tp_fam_500 += 1
                if not seen_fp:
                    tp_fam_1fp += 1
            elif t_sf == q_sf:
                # Same superfamily, different family (remote superfamily TP)
                if rank_idx < 100:
                    tp_sf_100 += 1
                if rank_idx < 500:
                    tp_sf_500 += 1
                if not seen_fp:
                    tp_sf_1fp += 1
            else:
                # Same fold, different superfamily (fold TP)
                if rank_idx < 100:
                    tp_fold_100 += 1
                if rank_idx < 500:
                    tp_fold_500 += 1
                if not seen_fp:
                    tp_fold_1fp += 1

        for sub in active_subsets:
            if n_pos_fam > 0:
                a = acc[(sub, "Family")]
                a[0] += 1
                a[1] += tp_fam_100 / n_pos_fam
                a[2] += tp_fam_500 / n_pos_fam
                a[3] += tp_fam_1fp / n_pos_fam
            if n_pos_sf > 0:
                a = acc[(sub, "Superfamily (remote)")]
                a[0] += 1
                a[1] += tp_sf_100 / n_pos_sf
                a[2] += tp_sf_500 / n_pos_sf
                a[3] += tp_sf_1fp / n_pos_sf
            if n_pos_fold > 0:
                a = acc[(sub, "Fold")]
                a[0] += 1
                a[1] += tp_fold_100 / n_pos_fold
                a[2] += tp_fold_500 / n_pos_fold
                a[3] += tp_fold_1fp / n_pos_fold

    rows: List[Dict[str, object]] = []
    for sub in subsets:
        for lvl in levels:
            n_q, s_r100, s_r500, s_1fp = acc[(sub, lvl)]
            rows.append(
                {
                    "subset": sub,
                    "level": lvl,
                    "num_queries": int(n_q),
                    "recall_at_100": round(s_r100 / n_q, 6) if n_q > 0 else 0.0,
                    "recall_at_500": round(s_r500 / n_q, 6) if n_q > 0 else 0.0,
                    "sens_at_1st_fp": round(s_1fp / n_q, 6) if n_q > 0 else 0.0,
                }
            )
    return rows


def write_results_csv(
    out_path: str,
    rows: List[Dict[str, object]],
    method: str = "",
    wall_median_s: Optional[float] = None,
    wall_iqr_s: Optional[float] = None,
    max_rss_mb_median: Optional[float] = None,
    max_rss_mb_iqr: Optional[float] = None,
    append: bool = False,
) -> None:
    fieldnames = [
        "method",
        "subset",
        "level",
        "num_queries",
        "recall_at_100",
        "recall_at_500",
        "sens_at_1st_fp",
        "wall_median_s",
        "wall_iqr_s",
        "max_rss_mb_median",
        "max_rss_mb_iqr",
    ]
    file_exists = os.path.exists(out_path) and os.path.getsize(out_path) > 0
    mode = "a" if append else "w"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not (append and file_exists):
            writer.writeheader()
        for r in rows:
            out_row = dict(r)
            out_row["method"] = method
            out_row["wall_median_s"] = "" if wall_median_s is None else f"{wall_median_s:.4f}"
            out_row["wall_iqr_s"] = "" if wall_iqr_s is None else f"{wall_iqr_s:.4f}"
            out_row["max_rss_mb_median"] = (
                "" if max_rss_mb_median is None else f"{max_rss_mb_median:.2f}"
            )
            out_row["max_rss_mb_iqr"] = (
                "" if max_rss_mb_iqr is None else f"{max_rss_mb_iqr:.2f}"
            )
            writer.writerow(out_row)


# =============================================================================
# Unit Tests (>= 50 lines) verifying self-hit, same-family, 1st-FP, and rare SF
# =============================================================================
class TestEvalPrefilter(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic SCOPe-like hierarchy:
        # Fold a.1:
        #   SF a.1.1 (size 4 -> rare_sf_le5):
        #     Fam a.1.1.1: d1, d2
        #     Fam a.1.1.2: d3, d4
        #   SF a.1.2 (size 6 -> NOT rare_sf_le5):
        #     Fam a.1.2.1: d5, d6, d7
        #     Fam a.1.2.2: d8, d9, d10
        # Fold b.1 (different fold -> FP for a.1 queries, singleton):
        #   SF b.1.1 (size 1): Fam b.1.1.1: d_fp1
        # Fold c.1 (different fold -> FP for a.1 queries, singleton):
        #   SF c.1.1 (size 1): Fam c.1.1.1: d_fp2
        def mk(did: str, fam: str) -> Dict[str, str]:
            parts = fam.split(".")
            return {
                "domain_id": did,
                "class": parts[0],
                "fold": ".".join(parts[:2]),
                "superfamily": ".".join(parts[:3]),
                "family": fam,
                "length": "100",
            }

        self.meta = {
            "d1": mk("d1", "a.1.1.1"),
            "d2": mk("d2", "a.1.1.1"),
            "d3": mk("d3", "a.1.1.2"),
            "d4": mk("d4", "a.1.1.2"),
            "d5": mk("d5", "a.1.2.1"),
            "d6": mk("d6", "a.1.2.1"),
            "d7": mk("d7", "a.1.2.1"),
            "d8": mk("d8", "a.1.2.2"),
            "d9": mk("d9", "a.1.2.2"),
            "d10": mk("d10", "a.1.2.2"),
            "d_fp1": mk("d_fp1", "b.1.1.1"),
            "d_fp2": mk("d_fp2", "c.1.1.1"),
        }

    def _by_key(self, rows: List[Dict[str, object]]) -> Dict[Tuple[str, str], Dict[str, object]]:
        return {(str(r["subset"]), str(r["level"])): r for r in rows}

    def test_self_and_same_family_exclusion_and_1st_fp(self) -> None:
        # Focus on d1 (a.1.1.1):
        #   Family TPs: {d2} (1)
        #   Superfamily (remote) TPs: {d3, d4} (2)
        #   Fold TPs: {d5..d10} (6)
        # Ranked list for d1:
        #   d1 (self -> must be ignored!)
        #   d2 (same family -> Family TP before FP; MUST NOT trigger FP for SF/Fold!)
        #   d3 (remote SF TP before FP -> 1/2)
        #   d5 (Fold TP before FP -> 1/6)
        #   d_fp1 (different fold -> 1st FP!)
        #   d4 (remote SF TP AFTER FP -> counts for Recall@100/500, NOT Sens@1stFP)
        #   d6 (Fold TP AFTER FP -> counts for Recall@100/500, NOT Sens@1stFP)
        cands = {"d1": ["d1", "d2", "d3", "d5", "d_fp1", "d4", "d6"]}
        # Restrict meta to only check d1's exact contribution by checking rare_sf_le5
        # In rare_sf_le5, queries with positives are d1, d2, d3, d4 (4 queries).
        # Only d1 has predictions; d2, d3, d4 have 0 predictions (must NOT be dropped!).
        rows = evaluate_predictions(self.meta, cands, rare_sf_max_size=5)
        m = self._by_key(rows)

        # Rare SF (4 queries: d1, d2, d3, d4)
        fam_r = m[("rare_sf_le5", "Family")]
        self.assertEqual(fam_r["num_queries"], 4)
        self.assertAlmostEqual(fam_r["recall_at_100"], (1.0 + 0 + 0 + 0) / 4, places=6)
        self.assertAlmostEqual(fam_r["sens_at_1st_fp"], (1.0 + 0 + 0 + 0) / 4, places=6)

        sf_r = m[("rare_sf_le5", "Superfamily (remote)")]
        self.assertEqual(sf_r["num_queries"], 4)
        # d1 gets 2/2 in Recall@100, and 1/2 in Sens@1stFP (d4 is after d_fp1; d2 did NOT trigger FP)
        self.assertAlmostEqual(sf_r["recall_at_100"], (1.0 + 0 + 0 + 0) / 4, places=6)
        self.assertAlmostEqual(sf_r["sens_at_1st_fp"], (0.5 + 0 + 0 + 0) / 4, places=6)

        fold_r = m[("rare_sf_le5", "Fold")]
        self.assertEqual(fold_r["num_queries"], 4)
        # d1 gets 2/6 in Recall@100, and 1/6 in Sens@1stFP
        self.assertAlmostEqual(fold_r["recall_at_100"], (2.0 / 6.0) / 4, places=6)
        self.assertAlmostEqual(fold_r["sens_at_1st_fp"], (1.0 / 6.0) / 4, places=6)

    def test_singleton_queries_excluded_from_denominator(self) -> None:
        # d_fp1 and d_fp2 have 0 family/sf/fold positives -> excluded from num_queries.
        # Total queries with positives in 'all' = 10 (d1..d10).
        rows = evaluate_predictions(self.meta, {}, rare_sf_max_size=5)
        m = self._by_key(rows)
        self.assertEqual(m[("all", "Family")]["num_queries"], 10)
        self.assertEqual(m[("all", "Superfamily (remote)")]["num_queries"], 10)
        self.assertEqual(m[("all", "Fold")]["num_queries"], 10)
        self.assertEqual(m[("rare_sf_le5", "Superfamily (remote)")]["num_queries"], 4)

    def test_top100_vs_top500_cutoff(self) -> None:
        # Put 100 FP hits before d3 so d3 is at rank index 100 (outside Top-100, inside Top-500).
        # Using distinct synthetic domains in fold b.1.
        meta2 = dict(self.meta)
        fp_ids = []
        for i in range(105):
            did = f"fp_{i}"
            fp_ids.append(did)
            meta2[did] = {
                "domain_id": did,
                "class": "b",
                "fold": "b.99",
                "superfamily": f"b.99.{i}",
                "family": f"b.99.{i}.1",
                "length": "80",
            }
        # d1 hits: 100 FPs then d3 and d4
        cands = {"d1": fp_ids[:100] + ["d3", "d4"]}
        rows = evaluate_predictions(meta2, cands, rare_sf_max_size=5)
        m = self._by_key(rows)
        sf_r = m[("rare_sf_le5", "Superfamily (remote)")]
        self.assertAlmostEqual(sf_r["recall_at_100"], 0.0, places=6)
        self.assertAlmostEqual(sf_r["recall_at_500"], 1.0 / 4, places=6)
        self.assertAlmostEqual(sf_r["sens_at_1st_fp"], 0.0, places=6)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Stage-1 SCOPe40 prefilter candidates.")
    parser.add_argument("--meta", help="Path to scope40_meta.tsv")
    parser.add_argument("--candidates", help="Path to ranked candidates TSV (query, target[, score])")
    parser.add_argument("--out-csv", help="Output CSV path")
    parser.add_argument("--method", default="unknown", help="Method label for CSV")
    parser.add_argument(
        "--sort-score",
        choices=["none", "desc", "asc"],
        default="none",
        help="Optional sorting by 3rd column score (default: preserve file order)",
    )
    parser.add_argument("--max-k", type=int, default=500, help="Max candidates per query")
    parser.add_argument("--rare-sf-max", type=int, default=5, help="Rare superfamily max size")
    parser.add_argument("--wall-median-s", type=float, default=None)
    parser.add_argument("--wall-iqr-s", type=float, default=None)
    parser.add_argument("--max-rss-mb-median", type=float, default=None)
    parser.add_argument("--max-rss-mb-iqr", type=float, default=None)
    parser.add_argument("--append", action="store_true", help="Append to --out-csv")
    parser.add_argument("--run-tests", action="store_true", help="Run built-in unit tests and exit")
    args = parser.parse_args()

    if args.run_tests:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestEvalPrefilter)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)

    if not args.meta or not args.candidates:
        parser.error("--meta and --candidates are required unless --run-tests is set")

    meta = load_metadata(args.meta)
    sort_opt = None if args.sort_score == "none" else args.sort_score
    cands = load_candidates(
        args.candidates,
        valid_domains=set(meta.keys()),
        max_k=args.max_k,
        sort_by_score=sort_opt,
    )
    rows = evaluate_predictions(meta, cands, rare_sf_max_size=args.rare_sf_max)

    print(f"=== Evaluation Summary ({args.method}) ===")
    print(f"{'Subset':<14} {'Level':<22} {'Queries':>7} {'R@100':>9} {'R@500':>9} {'Sens@1stFP':>11}")
    for r in rows:
        print(
            f"{r['subset']:<14} {r['level']:<22} {r['num_queries']:>7d} "
            f"{r['recall_at_100']:>9.4f} {r['recall_at_500']:>9.4f} {r['sens_at_1st_fp']:>11.4f}"
        )

    if args.out_csv:
        write_results_csv(
            args.out_csv,
            rows,
            method=args.method,
            wall_median_s=args.wall_median_s,
            wall_iqr_s=args.wall_iqr_s,
            max_rss_mb_median=args.max_rss_mb_median,
            max_rss_mb_iqr=args.max_rss_mb_iqr,
            append=args.append,
        )
        print(f"Saved CSV -> {args.out_csv}")


if __name__ == "__main__":
    main()
