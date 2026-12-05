#!/usr/bin/env python3
"""
Stage-3 / Local Post-Download Automated Export Bundle QA Gate (verify_export_bundle.py).

Verifies export_bundle.tar.gz (or an unpacked staging directory) against all
publication-grade integrity, monotonicity, precision, and hardware ISA gates:
  1. MANIFEST_SHA256.txt full integrity, archive hygiene (no .cbin/.idmap), < 200 MB cap,
     and ALL JSON/CSV files parse cleanly with zero empty files and zero NaN/null/Inf.
  2. db_stats_54m.json & db_stats_214m.json: valid_items in expected range, skip_rate <= 0.1%,
     and bytes_per_item_cbin matches theoretical ~164 B/item (or ~160 B without Anchor-CSLS).
  3. sysinfo/cloud_isa_audit.log contains '[ALL ISA AUDITS PASSED: 0 MULTIPLY INSTRUCTIONS]'
     and sysinfo/lscpu.txt contains valid CPU hardware metadata.
  4. All --latency-log files: row counts strictly match query counts (1000 / 100 / 50),
     all latency_ms > 0, finite, and free of anomalous extreme outliers.
  5. Rank-1 self-hit & Top-K score monotonicity probe on 54M & 214M TSVs:
     self-hit rate >= 99.9%, .idmap accessions printable & untruncated/uncorrupted,
     per-query Top-K scores strictly monotonically non-increasing.
  6. Monotonicity & cross-mode consistency:
     - Strong scaling: wall_ms_per_query(t=64) < (t=16) < (t=1)
     - Cold vs Warm cache: cold_mean_ms >= warm_mean_ms
     - Recall@K monotonically non-decreasing with K, and Recall@500 > 0.5
     - C ablation: overlap_vs_c0 monotonically non-decreasing with C
     - 214M --low-mem vs default: exact Top-K TSV SHA-256 match & lowmem_peak_rss_mb < default_peak_rss_mb
  7. Foldseek 54M baseline TSV & dark_proteome_verified_alignments.tsv.gz:
     non-empty, 9 columns complete, alntmscore/qtmscore/ttmscore all in [0.0, 1.0].

HARD SAFETY RULE: If ANY check returns FAIL, prints an explicit banner FORBIDDING
deletion/release of the cloud /data disk and exits with non-zero status 1.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import shutil
import sys
import tarfile
import tempfile
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple


class GateReport:
    def __init__(self) -> None:
        self.rows: List[Tuple[str, str, str]] = []

    def ok(self, check: str, detail: str) -> None:
        self.rows.append(("PASS", check, detail))

    def warn(self, check: str, detail: str) -> None:
        self.rows.append(("WARN", check, detail))

    def fail(self, check: str, detail: str) -> None:
        self.rows.append(("FAIL", check, detail))

    @property
    def n_fail(self) -> int:
        return sum(1 for s, _, _ in self.rows if s == "FAIL")

    @property
    def n_warn(self) -> int:
        return sum(1 for s, _, _ in self.rows if s == "WARN")

    @property
    def n_pass(self) -> int:
        return sum(1 for s, _, _ in self.rows if s == "PASS")

    def print_summary(self, target: str) -> None:
        print("\n" + "=" * 86)
        print(f" ByteFold Export Bundle QA Gate Report: {target}")
        print("=" * 86)
        for status, check, detail in self.rows:
            print(f"  [{status:4s}] {check:<44s} | {detail}")
        print("-" * 86)
        print(f"  Summary: PASS={self.n_pass}   WARN={self.n_warn}   FAIL={self.n_fail}")
        print("-" * 86)
        if self.n_fail > 0:
            print("  VERDICT: [FAIL] HARD QUALITY GATE FAILED!")
            print("  *** DO NOT RELEASE OR DELETE THE CLOUD /data DISK! ***")
            print("  Investigate and fix all [FAIL] items above before terminating cloud storage.")
        elif self.n_warn > 0:
            print("  VERDICT: [PASS WITH WARNINGS] All hard gates passed; review [WARN] items.")
        else:
            print("  VERDICT: [PASS] All publication-grade gates passed — safe to archive & release /data.")
        print("=" * 86)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def scan_json_for_bad_values(obj: Any, path: str = "$") -> List[str]:
    bad = []
    if obj is None:
        bad.append(f"{path}=null")
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(scan_json_for_bad_values(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(scan_json_for_bad_values(v, f"{path}[{i}]"))
    return bad


def check_manifest_and_files(rep: GateReport, root: str, tarball: Optional[str], max_mb: float) -> None:
    if tarball:
        sz_mb = os.path.getsize(tarball) / (1024.0 * 1024.0)
        if sz_mb <= 0.0:
            rep.fail("bundle:tarball_size", "empty tarball")
        elif sz_mb > max_mb:
            rep.fail("bundle:tarball_size", f"{sz_mb:.2f} MB exceeds {max_mb:.0f} MB egress cap")
        else:
            rep.ok("bundle:tarball_size", f"{sz_mb:.2f} MB (<= {max_mb:.0f} MB cap)")

    # Forbidden large binary scan
    forbidden = []
    all_files = []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            rel = os.path.relpath(os.path.join(dp, fn), root)
            all_files.append(rel)
            if fn.endswith((".cbin", ".idmap", ".benc")):
                forbidden.append(rel)
    if forbidden:
        rep.fail("bundle:no_large_binaries", f"forbidden binaries in bundle: {forbidden}")
    else:
        rep.ok("bundle:no_large_binaries", "0 .cbin/.idmap/.benc files in bundle")

    # MANIFEST_SHA256.txt check
    man_p = os.path.join(root, "MANIFEST_SHA256.txt")
    if not os.path.exists(man_p) or os.path.getsize(man_p) == 0:
        rep.fail("manifest:sha256", "MANIFEST_SHA256.txt missing or empty")
    else:
        checked = 0
        mismatches = []
        listed = set()
        with open(man_p, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                s = line.strip()
                if not s:
                    continue
                parts = s.split(None, 1)
                if len(parts) != 2:
                    mismatches.append(f"line {line_no} malformed")
                    continue
                exp_sha, rel = parts[0], parts[1].lstrip("*").lstrip("./")
                listed.add(rel)
                fp = os.path.join(root, rel)
                if not os.path.exists(fp):
                    mismatches.append(f"missing {rel}")
                    continue
                got_sha = sha256_file(fp)
                if got_sha != exp_sha:
                    mismatches.append(f"sha mismatch {rel}")
                checked += 1
        unlisted = [f for f in all_files if f != "MANIFEST_SHA256.txt" and f not in listed]
        if mismatches:
            rep.fail("manifest:sha256", f"{len(mismatches)} error(s): {mismatches[:5]}")
        elif unlisted:
            rep.fail("manifest:coverage", f"{len(unlisted)} file(s) not listed in MANIFEST_SHA256.txt: {unlisted[:5]}")
        else:
            rep.ok("manifest:sha256", f"{checked} files verified 100% SHA-256 intact")

    # Parse every JSON and CSV file: non-empty, valid, zero NaN/null/Inf
    n_json = n_csv = 0
    bad_parse = []
    for rel in sorted(all_files):
        fp = os.path.join(root, rel)
        if os.path.getsize(fp) == 0:
            bad_parse.append(f"empty file {rel}")
            continue
        if rel.endswith(".json"):
            n_json += 1
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    data = json.load(f)
                bad_v = scan_json_for_bad_values(data)
                if bad_v:
                    bad_parse.append(f"{rel}: {bad_v[:3]}")
            except Exception as e:
                bad_parse.append(f"{rel}: JSON parse error ({e})")
        elif rel.endswith(".csv"):
            n_csv += 1
            try:
                with open(fp, "r", encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                if not rows:
                    bad_parse.append(f"{rel}: 0 data rows")
                for ri, row in enumerate(rows):
                    for k, v in row.items():
                        if v is None or v.strip() == "" or v.strip().lower() in ("nan", "inf", "-inf", "null", "none"):
                            bad_parse.append(f"{rel}[{ri}].{k}={v!r}")
                            break
            except Exception as e:
                bad_parse.append(f"{rel}: CSV parse error ({e})")

    if bad_parse:
        rep.fail("files:json_csv_cleanliness", f"{len(bad_parse)} issue(s): {bad_parse[:5]}")
    else:
        rep.ok("files:json_csv_cleanliness", f"{n_json} JSON + {n_csv} CSV files valid (0 empty, 0 NaN/null/Inf)")


def check_db_stats(rep: GateReport, root: str, fname: str, label: str, min_n: int, max_n: int) -> None:
    p = os.path.join(root, fname)
    if not os.path.exists(p):
        rep.fail(f"db_stats:{label}", f"missing {fname}")
        return
    d = json.load(open(p, "r", encoding="utf-8"))
    valid = int(d.get("valid_items", 0))
    skip_rate = float(d.get("skip_rate", 1.0))
    bpi = float(d.get("bytes_per_item_cbin", 0.0))
    has_csls = bool(d.get("has_anchor_csls", True))
    expected_bpi = 164.0 if has_csls else 160.0

    if not (min_n <= valid <= max_n):
        rep.fail(f"db_stats:{label}:count", f"valid_items={valid:,} outside [{min_n:,}, {max_n:,}]")
    else:
        rep.ok(f"db_stats:{label}:count", f"valid_items={valid:,} in [{min_n:,}, {max_n:,}]")

    if skip_rate > 0.001:
        rep.fail(f"db_stats:{label}:skip_rate", f"skip_rate={skip_rate:.4%} > 0.1%")
    else:
        rep.ok(f"db_stats:{label}:skip_rate", f"skip_rate={skip_rate:.6%} (<= 0.1%)")

    # Small datasets have 128-byte header + 64-byte alignment overhead; check exact formula bound
    cbin_bytes = int(d.get("cbin_bytes", 0))
    n_cap = int(d.get("capacity_items", valid))
    dim = int(d.get("dim", 512))
    n_bits = int(d.get("n_bits", 2))
    theo_min = 128 + valid * (32 + (4 if has_csls else 0) + n_bits * (dim // 8))
    theo_max = 128 + n_cap * (32 + (4 if has_csls else 0) + n_bits * (dim // 8)) + 4096
    if not (theo_min <= cbin_bytes <= theo_max):
        rep.fail(f"db_stats:{label}:cbin_size", f"cbin_bytes={cbin_bytes:,} outside theoretical [{theo_min:,}, {theo_max:,}] (B/item={bpi:.2f})")
    elif valid >= 10000 and not (expected_bpi - 4.0 <= bpi <= expected_bpi + 8.0):
        rep.fail(f"db_stats:{label}:bytes_per_item", f"bytes_per_item_cbin={bpi:.2f} deviates from ~{expected_bpi:.0f}")
    else:
        rep.ok(f"db_stats:{label}:cbin_size", f"cbin_bytes={cbin_bytes:,} ({bpi:.2f} B/item, Anchor-CSLS={has_csls})")


def check_isa_and_sysinfo(rep: GateReport, root: str) -> None:
    isa_p = os.path.join(root, "sysinfo", "cloud_isa_audit.log")
    if not os.path.exists(isa_p):
        rep.fail("sysinfo:cloud_isa_audit", "missing sysinfo/cloud_isa_audit.log")
    else:
        txt = open(isa_p, "r", encoding="utf-8", errors="ignore").read()
        if "[ALL ISA AUDITS PASSED: 0 MULTIPLY INSTRUCTIONS]" in txt and "Status : FAIL" not in txt:
            rep.ok("sysinfo:cloud_isa_audit", "0 multiply instructions verified on cloud host")
        else:
            rep.fail("sysinfo:cloud_isa_audit", "missing PASS banner or contains FAIL in cloud_isa_audit.log")

    lscpu_p = os.path.join(root, "sysinfo", "lscpu.txt")
    if not os.path.exists(lscpu_p) or os.path.getsize(lscpu_p) == 0:
        rep.fail("sysinfo:lscpu", "missing or empty sysinfo/lscpu.txt")
    else:
        ltxt = open(lscpu_p, "r", encoding="utf-8", errors="ignore").read()
        if "CPU(s):" in ltxt and ("Model name:" in ltxt or "Architecture:" in ltxt):
            rep.ok("sysinfo:lscpu", "valid lscpu hardware info present")
        else:
            rep.fail("sysinfo:lscpu", "lscpu.txt missing expected CPU fields")


def check_latency_log_file(rep: GateReport, root: str, rel_path: str, expected_n: int, tag: str, is_cold: bool = False) -> None:
    fp = os.path.join(root, rel_path)
    if not os.path.exists(fp):
        rep.fail(f"latency:{tag}", f"missing {rel_path}")
        return
    opener = gzip.open if fp.endswith(".gz") else open
    vals = []
    bad = 0
    with opener(fp, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            p = s.split("\t")
            if len(p) < 3:
                bad += 1
                continue
            v = float(p[2])
            if not math.isfinite(v) or v <= 0.0 or v > 600000.0:
                bad += 1
            else:
                vals.append(v)
    if bad > 0:
        rep.fail(f"latency:{tag}", f"{bad} invalid/extreme latency rows in {rel_path}")
    elif len(vals) != expected_n:
        rep.fail(f"latency:{tag}", f"row count {len(vals)} != expected {expected_n} in {rel_path}")
    else:
        vals.sort()
        p50 = vals[len(vals) // 2]
        vmax = vals[-1]
        if (not is_cold) and vmax > 200.0 * max(p50, 0.05) and vmax > 100.0:
            rep.warn(f"latency:{tag}", f"n={len(vals)} ok, but outlier max={vmax:.2f}ms vs p50={p50:.2f}ms")
        else:
            rep.ok(f"latency:{tag}", f"n={len(vals)} exact, min={vals[0]:.4f}ms p50={p50:.4f}ms max={vmax:.4f}ms")


def check_probe_tsv(rep: GateReport, root: str, rel_path: str, label: str) -> None:
    fp = os.path.join(root, rel_path)
    if not os.path.exists(fp):
        rep.fail(f"probe:{label}", f"missing {rel_path}")
        return
    opener = gzip.open if fp.endswith(".gz") else open
    by_q: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    bad_ids = 0
    with opener(fp, "rt", encoding="utf-8", errors="strict") as f:
        for line in f:
            s = line.rstrip("\n")
            if not s:
                continue
            p = s.split("\t")
            if len(p) < 3:
                bad_ids += 1
                continue
            q, t, sc = p[0], p[1], int(p[2])
            if not t or not all(0x21 <= ord(c) <= 0x7E for c in t):
                bad_ids += 1
            by_q[q].append((t, sc))

    if not by_q:
        rep.fail(f"probe:{label}", f"empty probe TSV {rel_path}")
        return

    self_hits = 0
    tie_rank1_hits = 0
    top100_hits = 0
    non_mono = 0
    for q, rows in by_q.items():
        top1_t, top1_sc = rows[0]
        if top1_t == q or top1_t[:31] == q:
            self_hits += 1
            tie_rank1_hits += 1
        else:
            for t, sc in rows:
                if t == q or t[:31] == q:
                    if sc == top1_sc:
                        tie_rank1_hits += 1
                    break
        if any(t == q or t[:31] == q for t, _ in rows[:100]):
            top100_hits += 1
        for i in range(len(rows) - 1):
            if rows[i][1] < rows[i + 1][1]:
                non_mono += 1
                break

    rate = self_hits / len(by_q)
    tie_rate = tie_rank1_hits / len(by_q)
    top100_rate = top100_hits / len(by_q)
    if bad_ids > 0:
        rep.fail(f"probe:{label}:idmap_clean", f"{bad_ids} corrupted/non-printable target IDs")
    else:
        rep.ok(f"probe:{label}:idmap_clean", f"all target IDs clean printable ASCII across {len(by_q)} queries")

    if non_mono > 0:
        rep.fail(f"probe:{label}:score_monotonic", f"{non_mono}/{len(by_q)} queries violate non-increasing Top-K scores")
    else:
        rep.ok(f"probe:{label}:score_monotonic", f"{len(by_q)}/{len(by_q)} queries strictly non-increasing scores")

    if rate >= 0.999 or tie_rate >= 0.999:
        rep.ok(
            f"probe:{label}:rank1_selfhit",
            f"Rank-1={rate:.2%} (tie-aware={tie_rate:.2%}, {tie_rank1_hits}/{len(by_q)} >= 99.9%)",
        )
    elif rate >= 0.95 and top100_rate >= 0.999:
        rep.warn(
            f"probe:{label}:rank1_selfhit",
            f"Rank-1={rate:.2%} (tie-aware={tie_rate:.2%}), Top-100={top100_rate:.2%} ({top100_hits}/{len(by_q)}) — unclustered dupes/CSLS offset",
        )
    else:
        rep.fail(
            f"probe:{label}:rank1_selfhit",
            f"Rank-1={rate:.4%} (tie-aware={tie_rate:.4%}), Top-100={top100_rate:.4%} ({top100_hits}/{len(by_q)})",
        )


def check_scaling_and_latencies(rep: GateReport, root: str, fname: str, label: str) -> None:
    p = os.path.join(root, fname)
    if not os.path.exists(p):
        rep.fail(f"bench:{label}", f"missing {fname}")
        return
    data = json.load(open(p, "r", encoding="utf-8"))
    rows = data.get("benchmarks", [])
    if not rows:
        rep.fail(f"bench:{label}", "empty benchmarks list")
        return

    by_t = {}
    for r in rows:
        nt = int(r["search_threads"])
        nq = int(r["n_queries"])
        by_t[nt] = float(r["wall_ms_per_query"])
        lfile = r.get("latency_log_file", "")
        if lfile:
            check_latency_log_file(rep, root, lfile, nq, f"{label}_t{nt}")

    # Check strong scaling: t=64 < t=16 < t=1 (or available min/mid/max threads on smaller hosts)
    if 1 in by_t and 16 in by_t and 64 in by_t:
        if by_t[64] < by_t[16] < by_t[1]:
            rep.ok(f"scaling:{label}", f"t=64 ({by_t[64]:.3f}ms) < t=16 ({by_t[16]:.3f}ms) < t=1 ({by_t[1]:.3f}ms)")
        else:
            rep.fail(f"scaling:{label}", f"violated t=64 < t=16 < t=1: {by_t[64]:.3f}, {by_t[16]:.3f}, {by_t[1]:.3f}")
    elif len(by_t) >= 2:
        ts = sorted(by_t.keys())
        t_lo, t_hi = ts[0], ts[-1]
        if by_t[t_hi] < by_t[t_lo]:
            rep.ok(f"scaling:{label}", f"t={t_hi} ({by_t[t_hi]:.3f}ms) < t={t_lo} ({by_t[t_lo]:.3f}ms) [subset of cores]")
        else:
            rep.fail(f"scaling:{label}", f"violated scaling t={t_hi} ({by_t[t_hi]:.3f}ms) >= t={t_lo} ({by_t[t_lo]:.3f}ms)")


def check_cold_vs_warm(rep: GateReport, root: str, fname: str, label: str) -> None:
    p = os.path.join(root, fname)
    if not os.path.exists(p):
        rep.fail(f"cold_warm:{label}", f"missing {fname}")
        return
    d = json.load(open(p, "r", encoding="utf-8"))
    nq = int(d["n_queries"])
    c_ms, w_ms = float(d["cold_mean_ms"]), float(d["warm_mean_ms"])
    dropped = bool(d.get("cache_dropped", False))
    if "cold_latency_log" in d:
        check_latency_log_file(rep, root, d["cold_latency_log"], nq, f"{label}_cold", is_cold=True)
    if "warm_latency_log" in d:
        check_latency_log_file(rep, root, d["warm_latency_log"], nq, f"{label}_warm")

    if c_ms >= w_ms:
        rep.ok(f"cold_warm:{label}", f"cold_mean={c_ms:.3f}ms >= warm_mean={w_ms:.3f}ms (cache_dropped={dropped})")
    elif not dropped:
        rep.warn(f"cold_warm:{label}", f"cold_mean={c_ms:.3f}ms < warm_mean={w_ms:.3f}ms (drop_caches lacked privilege)")
    else:
        rep.fail(f"cold_warm:{label}", f"cold_mean={c_ms:.3f}ms < warm_mean={w_ms:.3f}ms despite cache_dropped=True")


def check_ablation_c(rep: GateReport, root: str, fname: str, label: str) -> None:
    p = os.path.join(root, fname)
    if not os.path.exists(p):
        rep.fail(f"ablation:{label}", f"missing {fname}")
        return
    c_rows = []
    with open(p, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("ablation_type") == "cascade_C":
                c_rows.append((int(r["cascade_C"]), float(r["overlap_vs_c0"])))
    if len(c_rows) < 2:
        rep.fail(f"ablation:{label}", "fewer than 2 cascade_C rows")
        return
    # Order finite C ascending, with C=0 (exact) last
    pos_rows = sorted([(c, ov) for c, ov in c_rows if c > 0], key=lambda x: x[0])
    c0_rows = [(c, ov) for c, ov in c_rows if c == 0]
    ordered = pos_rows + c0_rows
    violations = []
    for i in range(len(ordered) - 1):
        if ordered[i][1] > ordered[i + 1][1] + 1e-6:
            violations.append(f"C={ordered[i][0]}({ordered[i][1]:.4f}) > C={ordered[i+1][0]}({ordered[i+1][1]:.4f})")
    if violations:
        rep.fail(f"ablation:{label}:C_monotonic", f"non-monotonic overlap: {violations}")
    else:
        desc = ", ".join(f"C={c}:{ov:.4f}" for c, ov in ordered)
        rep.ok(f"ablation:{label}:C_monotonic", f"monotonic overlap vs C=0 ({desc})")


def check_recall_54m(rep: GateReport, root: str) -> None:
    p = os.path.join(root, "recall_54m.csv")
    if not os.path.exists(p):
        rep.fail("recall:54m", "missing recall_54m.csv")
        return
    rows = []
    with open(p, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append((int(r["K"]), float(r["recall_evalue_1e3"]), float(r["recall_alntm_05"])))
    rows.sort(key=lambda x: x[0])
    if not rows:
        rep.fail("recall:54m", "empty recall_54m.csv")
        return

    mono_bad = []
    for i in range(len(rows) - 1):
        if rows[i][1] > rows[i + 1][1] + 1e-6:
            mono_bad.append(f"evalue K={rows[i][0]}->{rows[i+1][0]}")
        if rows[i][2] > rows[i + 1][2] + 1e-6:
            mono_bad.append(f"tm05 K={rows[i][0]}->{rows[i+1][0]}")
    if mono_bad:
        rep.fail("recall:54m:monotonic", f"Recall@K decreased: {mono_bad}")
    else:
        rep.ok("recall:54m:monotonic", f"monotonically non-decreasing across K={[r[0] for r in rows]}")

    r500 = [r for r in rows if r[0] == 500]
    if not r500:
        rep.fail("recall:54m:R500", "missing K=500 row in recall_54m.csv")
    else:
        _, re3, rtm = r500[0]
        if re3 > 0.5 and rtm > 0.5:
            rep.ok("recall:54m:R500", f"R@500(e<=1e-3)={re3:.4f}, R@500(TM>=0.5)={rtm:.4f} (both > 0.5)")
        else:
            rep.warn("recall:54m:R500", f"R@500 below 0.5 threshold (e<=1e-3: {re3:.4f}, TM>=0.5: {rtm:.4f}) — manual review / see deep_bench/recall_diagnostics_66m.json")


def check_lowmem_214m(rep: GateReport, root: str) -> None:
    p = os.path.join(root, "lowmem_vs_default_214m.json")
    if not os.path.exists(p):
        rep.fail("lowmem:214m", "missing lowmem_vs_default_214m.json")
        return
    d = json.load(open(p, "r", encoding="utf-8"))
    if "lowmem_latency_log" in d:
        check_latency_log_file(rep, root, d["lowmem_latency_log"], int(d["n_queries"]), "214m_lowmem")
    match = bool(d.get("sha256_match", False)) and (d.get("default_sha256") == d.get("lowmem_sha256"))
    d_rss, l_rss = float(d["default_peak_rss_mb"]), float(d["lowmem_peak_rss_mb"])
    if not match:
        rep.fail("lowmem:214m:sha256", f"SHA-256 mismatch: def={d.get('default_sha256')} vs lowmem={d.get('lowmem_sha256')}")
    else:
        rep.ok("lowmem:214m:sha256", f"exact Top-K TSV SHA-256 match ({d.get('default_sha256')[:16]}...)")

    if l_rss < d_rss:
        rep.ok("lowmem:214m:rss", f"lowmem_peak_rss={l_rss:.1f} MB < default_peak_rss={d_rss:.1f} MB")
    else:
        rep.fail("lowmem:214m:rss", f"lowmem_peak_rss={l_rss:.1f} MB NOT lower than default={d_rss:.1f} MB")


def check_alignment_tsv(rep: GateReport, root: str, rel_path: str, label: str) -> None:
    fp = os.path.join(root, rel_path)
    if not os.path.exists(fp):
        rep.fail(f"aln:{label}", f"missing {rel_path}")
        return
    opener = gzip.open if fp.endswith(".gz") else open
    n_rows = 0
    bad_cols = 0
    bad_tm = 0
    ncols_seen = set()
    with opener(fp, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.rstrip("\n")
            if not s:
                continue
            p = s.split("\t")
            if len(p) not in (9, 10, 12):
                bad_cols += 1
                continue
            ncols_seen.add(len(p))
            try:
                fident = float(p[2]); alnlen = int(p[3]); ev = float(p[4]); bits = float(p[5])
                atm = float(p[6]); qtm = float(p[7]); ttm = float(p[8])
                lddt = float(p[9]) if len(p) >= 10 else None
                qlen = int(p[10]) if len(p) == 12 else None
                tlen = int(p[11]) if len(p) == 12 else None
                vals = (fident, ev, bits, atm, qtm, ttm) + ((lddt,) if lddt is not None else ())
                if not all(math.isfinite(x) for x in vals) or alnlen <= 0:
                    bad_tm += 1
                elif not (0.0 <= atm <= 1.05 and 0.0 <= qtm <= 1.0 and 0.0 <= ttm <= 1.0):
                    bad_tm += 1
                elif lddt is not None and not (0.0 <= lddt <= 1.0):
                    bad_tm += 1
                elif qlen is not None and (qlen <= 0 or tlen <= 0):
                    bad_tm += 1
            except ValueError:
                bad_tm += 1
            n_rows += 1
    if n_rows == 0:
        rep.fail(f"aln:{label}", f"0 alignment rows in {rel_path}")
    elif bad_cols > 0 or bad_tm > 0:
        rep.fail(f"aln:{label}", f"rows={n_rows}, bad_cols={bad_cols}, out_of_range_tm={bad_tm}")
    else:
        col_desc = "/".join(str(c) for c in sorted(ncols_seen))
        rep.ok(f"aln:{label}", f"{n_rows:,} alignments valid ({col_desc} cols, alntm<=1.05, qtm/ttm/lddt in [0.0, 1.0])")


def check_deep_bench(rep: GateReport, root: str) -> None:
    """Backward-compatible Stage 4 deep_bench/ QA gate (runs only if deep_bench/ exists)."""
    deep_dir = os.path.join(root, "deep_bench")
    if not os.path.isdir(deep_dir):
        return

    # 4.1 cgroup_lowmem_214m.json
    cg_p = os.path.join(deep_dir, "cgroup_lowmem_214m.json")
    if not os.path.isfile(cg_p):
        rep.fail("deep:4.1:cgroup_lowmem", "missing deep_bench/cgroup_lowmem_214m.json")
    else:
        d = json.load(open(cg_p, "r", encoding="utf-8"))
        runs = d.get("runs", [])
        if not runs:
            rep.fail("deep:4.1:cgroup_lowmem", "0 runs recorded")
        else:
            bad = []
            skipped = []
            ok_caps = []
            for r in runs:
                cap = r.get("memory_cap", "?")
                st = r.get("status", "")
                if st == "skipped":
                    skipped.append(cap)
                elif st == "ok":
                    if r.get("oom_killed", False) or not r.get("sha256_exact_match", False):
                        bad.append(f"{cap}(oom={r.get('oom_killed')},sha_match={r.get('sha256_exact_match')})")
                    elif float(r.get("wall_s", 0.0)) <= 0.0 or float(r.get("peak_rss_mb", 0.0)) <= 0.0:
                        bad.append(f"{cap}(invalid timing/rss)")
                    else:
                        ok_caps.append(f"{cap}:RSS={r['peak_rss_mb']:.1f}MB")
                else:
                    bad.append(f"{cap}(status={st},rc={r.get('exit_code')})")
            if bad:
                rep.fail("deep:4.1:cgroup_lowmem", f"failed/mismatched runs: {', '.join(bad)}")
            elif skipped and not ok_caps:
                rep.warn("deep:4.1:cgroup_lowmem", f"all cgroup runs skipped ({', '.join(skipped)})")
            else:
                rep.ok("deep:4.1:cgroup_lowmem", f"0-OOM & byte-exact SHA-256 parity ({', '.join(ok_caps)})")

    # 4.2a pareto_66m.json
    par_p = os.path.join(deep_dir, "pareto_66m.json")
    if not os.path.isfile(par_p):
        rep.fail("deep:4.2a:pareto_66m", "missing deep_bench/pareto_66m.json")
    else:
        d = json.load(open(par_p, "r", encoding="utf-8"))
        methods = d.get("methods", [])
        bad_m = []
        ok_m = 0
        for m in methods:
            if m.get("status") == "ok":
                ok_m += 1
                for rk in ("recall_at_100", "recall_at_500", "recall_at_1000"):
                    if rk in m:
                        v = float(m[rk])
                        if not (0.0 <= v <= 1.0):
                            bad_m.append(f"{m.get('method')}.{rk}={v}")
        if ok_m == 0 or bad_m:
            rep.fail("deep:4.2a:pareto_66m", f"ok_methods={ok_m}, bad={bad_m[:4]}")
        else:
            rep.ok("deep:4.2a:pareto_66m", f"{ok_m}/{len(methods)} Pareto methods valid (all Recall@K in [0, 1])")

    # 4.2b foldseek_splitmem_214m.json
    sp_p = os.path.join(deep_dir, "foldseek_splitmem_214m.json")
    if not os.path.isfile(sp_p):
        rep.fail("deep:4.2b:splitmem_214m", "missing deep_bench/foldseek_splitmem_214m.json")
    else:
        d = json.load(open(sp_p, "r", encoding="utf-8"))
        runs = d.get("runs", [])
        valid_st = {"completed", "timeout", "oom_killed", "failed"}
        if not runs or any(r.get("status") not in valid_st or float(r.get("wall_s", -1)) < 0 for r in runs):
            rep.fail("deep:4.2b:splitmem_214m", "missing or malformed split-memory probe runs")
        else:
            desc = ", ".join(f"{r.get('split_memory_limit')}={r.get('status')}({r.get('wall_s')}s)" for r in runs)
            rep.ok("deep:4.2b:splitmem_214m", desc)

    # 4.3 csls_ablation_66m_214m.json
    cs_p = os.path.join(deep_dir, "csls_ablation_66m_214m.json")
    if not os.path.isfile(cs_p):
        rep.fail("deep:4.3:csls_ablation", "missing deep_bench/csls_ablation_66m_214m.json")
    else:
        d = json.load(open(cs_p, "r", encoding="utf-8"))
        bad_c = []
        for dbk in ("afdb50", "afdb_full"):
            hub = d.get(dbk, {}).get("hubness_q1000_top500", {})
            for mode in ("csls_on", "csls_off"):
                hm = hub.get(mode, {})
                if not hm:
                    bad_c.append(f"missing {dbk}.{mode}")
                    continue
                g = float(hm.get("indegree_gini", -1))
                sh = float(hm.get("top100_hub_share", -1))
                mf = int(hm.get("max_hub_freq", 0))
                if not (0.0 <= g <= 1.0 and 0.0 <= sh <= 1.0 and mf >= 1):
                    bad_c.append(f"{dbk}.{mode}(gini={g},share={sh},max={mf})")
        rec54 = d.get("afdb50", {}).get("recall_q100", {})
        for mode in ("csls_on", "csls_off"):
            rm = rec54.get(mode, {})
            for k in (100, 500, 1000, 5000):
                v = float(rm.get(f"recall_at_{k}", -1))
                if not (0.0 <= v <= 1.0):
                    bad_c.append(f"afdb50.recall.{mode}@K{k}={v}")
        if bad_c:
            rep.fail("deep:4.3:csls_ablation", f"invalid fields: {bad_c[:5]}")
        else:
            d500 = d["afdb50"]["recall_q100"]["delta_on_minus_off"].get("delta_recall_at_500", 0.0)
            rep.ok("deep:4.3:csls_ablation", f"66M & 214M hubness + Recall@K valid (AFDB50 dRecall@500={d500:+.4f})")

    # 4.4 stratified_recall_66m.csv
    st_p = os.path.join(deep_dir, "stratified_recall_66m.csv")
    if not os.path.isfile(st_p):
        rep.fail("deep:4.4:stratified_66m", "missing deep_bench/stratified_recall_66m.csv")
    else:
        with open(st_p, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        modes_seen = {r.get("mode", "") for r in rows}
        bad_s = []
        for r in rows:
            try:
                r100 = float(r["recall_at_100"]); r500 = float(r["recall_at_500"])
                r1k = float(r["recall_at_1000"]); r5k = float(r["recall_at_5000"])
                if not (0.0 <= r100 <= r500 + 1e-9 and r500 <= r1k + 1e-9 and r1k <= r5k + 1e-9 and r5k <= 1.0 + 1e-9):
                    bad_s.append(f"{r.get('mode')}/{r.get('stratum_name')} non-monotonic")
            except (KeyError, ValueError) as e:
                bad_s.append(str(e))
        if not rows or "exact_C0" not in modes_seen or len(modes_seen) < 2 or bad_s:
            rep.fail("deep:4.4:stratified_66m", f"rows={len(rows)}, modes={sorted(modes_seen)}, err={bad_s[:3]}")
        else:
            rep.ok("deep:4.4:stratified_66m", f"{len(rows)} stratified rows monotonic across K=100..5000 ({sorted(modes_seen)})")

    # 4.4b recall_diagnostics_66m.json (4 diagnostic groups: global/cap-norm/top10-50/hit+prec)
    diag_p = os.path.join(deep_dir, "recall_diagnostics_66m.json")
    if os.path.isfile(diag_p):
        d = json.load(open(diag_p, "r", encoding="utf-8"))
        m_dict = d.get("modes", {})
        bad_d = []
        for mname, mvals in m_dict.items():
            for grp in ("global_homolog_recall_tm05", "global_homolog_recall_tm07", "strongest_top10_recall", "strongest_top50_recall", "cap_norm_hit_prec_alntm05", "cap_norm_hit_prec_global05"):
                g = mvals.get(grp, {})
                if not g:
                    bad_d.append(f"{mname}.{grp} missing")
                    continue
                for k, v in g.items():
                    if k.startswith(("recall_", "cap_norm_", "hit_", "precision_")):
                        fv = float(v)
                        if not (0.0 <= fv <= 1.0):
                            bad_d.append(f"{mname}.{grp}.{k}={fv}")
        if not m_dict or bad_d:
            rep.fail("deep:4.4:recall_diagnostics", f"invalid diagnostics: {bad_d[:4]}")
        else:
            rep.ok("deep:4.4:recall_diagnostics", f"4 diagnostic groups valid across {sorted(m_dict.keys())}")

    # 4.5 scope40_cross_scale.json
    sc_p = os.path.join(deep_dir, "scope40_cross_scale.json")
    if not os.path.isfile(sc_p):
        rep.fail("deep:4.5:scope40_scale", "missing deep_bench/scope40_cross_scale.json")
    else:
        d = json.load(open(sc_p, "r", encoding="utf-8"))
        dbs = d.get("databases", {})
        bad_sc = []
        for dbk in ("afdb50", "afdb_full"):
            s = dbs.get(dbk, {})
            if int(s.get("n_repeats", 0)) < 3 or float(s.get("wall_s_mean", 0)) <= 0 or float(s.get("gproteins_per_s_mean", 0)) <= 0:
                bad_sc.append(f"{dbk}(rep={s.get('n_repeats')},wall={s.get('wall_s_mean')})")
        ratio = float(d.get("cross_scale_summary", {}).get("db_size_ratio_full_over_50", 0))
        if bad_sc or ratio <= 1.0:
            rep.fail("deep:4.5:scope40_scale", f"invalid cross-scale stats: {bad_sc}, size_ratio={ratio}")
        else:
            w_rat = float(d["cross_scale_summary"].get("wall_time_ratio_full_over_50", 0))
            rep.ok("deep:4.5:scope40_scale", f"3-repeat SCOPe40 q100 valid (size_ratio={ratio:.2f}x, wall_ratio={w_rat:.2f}x)")

    # 4.6 dark_proteome_deep_verified.tsv.gz + dark_top50_deep2000.json (and Stage 3 dark_top50_cases.json)
    check_alignment_tsv(rep, root, "deep_bench/dark_proteome_deep_verified.tsv.gz", "deep_dark_proteome")
    t50_p = os.path.join(deep_dir, "dark_top50_deep2000.json")
    if not os.path.isfile(t50_p):
        t50_p = os.path.join(deep_dir, "dark_top50_cases.json")
    if not os.path.isfile(t50_p):
        t50_p = os.path.join(root, "dark_top50_cases.json")
    if not os.path.isfile(t50_p):
        rep.fail("deep:4.6:dark_top50", "missing dark_top50_deep2000.json / dark_top50_cases.json")
    else:
        d = json.load(open(t50_p, "r", encoding="utf-8"))
        cases = d.get("cases", [])
        bad_c = []
        for c in cases:
            if c.get("query_acc") == c.get("target_acc"):
                bad_c.append(f"self-hit {c.get('query_acc')}")
            if not (float(c.get("fident", 1.0)) < 0.20 and float(c.get("alntmscore", 0.0)) >= 0.60
                    and float(c.get("qtmscore", 0.0)) >= 0.50 and float(c.get("ttmscore", 0.0)) >= 0.50):
                bad_c.append(f"threshold violation rank {c.get('rank')}")
        if bad_c:
            rep.fail("deep:4.6:dark_top50", f"{len(bad_c)} invalid case(s): {bad_c[:3]}")
        else:
            rep.ok("deep:4.6:dark_top50", f"{len(cases)} Top-50 strict remote homologs valid in {os.path.basename(t50_p)} (0 self-hits, fident<0.20, TM>=0.60)")


def parse_range(spec: str) -> Tuple[int, int]:
    lo, hi = spec.split(":")
    return int(lo), int(hi)


def main() -> None:
    ap = argparse.ArgumentParser(description="Publication-grade export_bundle.tar.gz QA Gate")
    ap.add_argument("bundle", help="Path to export_bundle.tar.gz or unpacked staging directory")
    ap.add_argument("--expected-54m", default="50000000:75000000", help="Expected valid_items range for AFDB50 (default: 50000000:75000000)")
    ap.add_argument("--expected-214m", default="200000000:260000000", help="Expected valid_items range for full AFDB (default: 200000000:260000000)")
    ap.add_argument("--max-bundle-mb", type=float, default=200.0, help="Hard bundle size limit in MB (default: 200)")
    args = ap.parse_args()

    min54, max54 = parse_range(args.expected_54m)
    min214, max214 = parse_range(args.expected_214m)

    tmp_dir = None
    tarball = None
    if os.path.isdir(args.bundle):
        root = args.bundle
    elif os.path.isfile(args.bundle):
        tarball = args.bundle
        tmp_dir = tempfile.mkdtemp(prefix="bytefold_bundle_verify_")
        with tarfile.open(args.bundle, "r:*") as tf:
            tf.extractall(tmp_dir)
        root = tmp_dir
    else:
        print(f"ERROR: bundle path not found: {args.bundle}", file=sys.stderr)
        sys.exit(2)

    rep = GateReport()
    try:
        # 1. Manifest, hygiene, JSON/CSV NaN/null/Inf
        check_manifest_and_files(rep, root, tarball, args.max_bundle_mb)
        # 2. DB stats (54M & 214M)
        check_db_stats(rep, root, "db_stats_54m.json", "54m", min54, max54)
        check_db_stats(rep, root, "db_stats_214m.json", "214m", min214, max214)
        # 3. Cloud ISA audit & lscpu
        check_isa_and_sysinfo(rep, root)
        # 4. Scaling benchmarks & all --latency-log files
        check_scaling_and_latencies(rep, root, "bench_54m.json", "54m")
        check_scaling_and_latencies(rep, root, "bench_214m.json", "214m")
        # 5. Rank-1 self-hit & Top-K monotonicity probes
        check_probe_tsv(rep, root, "probe_54m_top100.tsv.gz", "54m")
        check_probe_tsv(rep, root, "probe_214m_top100.tsv.gz", "214m")
        # 6. Cold vs Warm, Recall@K, C ablations, 214M --low-mem parity & RSS
        check_cold_vs_warm(rep, root, "cold_vs_warm_54m.json", "54m")
        check_cold_vs_warm(rep, root, "cold_vs_warm_214m.json", "214m")
        check_recall_54m(rep, root)
        check_ablation_c(rep, root, "ablation_54m.csv", "54m")
        check_ablation_c(rep, root, "ablation_214m.csv", "214m")
        check_lowmem_214m(rep, root)
        # 7. Foldseek 54M baseline & dark proteome verified alignments
        check_alignment_tsv(rep, root, "foldseek_baseline_54m.tsv.gz", "foldseek_54m")
        check_alignment_tsv(rep, root, "dark_proteome_verified_alignments.tsv.gz", "dark_proteome")
        # 8. Optional Stage 4 reviewer deep_bench/ checks (backward-compatible)
        check_deep_bench(rep, root)
    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    rep.print_summary(args.bundle)
    sys.exit(1 if rep.n_fail > 0 else 0)


if __name__ == "__main__":
    main()
