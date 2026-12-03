#!/usr/bin/env python3
"""
Phase 6: ~1M Real AlphaFold DB Scaling, Zero-Extra-Byte MSB Cascade,
Memory-Wall Benchmark (100k -> 250k -> 500k -> ~1M), Needle-in-a-Haystack
Proposition 2 Empirical Law, and Native AlphaFold Hit Overlap.
"""

import csv
import os
import re
import struct
import subprocess
import sys
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

DRIVE_ROOT = os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/biobit")
WORK_ROOT = os.environ.get("WORK_ROOT", "/content/work/biobit")
DRIVE_EXP = os.path.join(DRIVE_ROOT, "exp01_3di")
WORK_EXP = os.path.join(WORK_ROOT, "exp01_3di")
AFDIR = os.path.join(WORK_EXP, "afdb")

sys.path.insert(0, os.path.join(DRIVE_EXP, "src"))
import eval_prefilter as ep  # noqa: E402

FS = os.path.join(WORK_EXP, "bin", "foldseek_bin")
BIOC_MAGIC = 0x42494F43
BIOC_ID_LEN = 32


def run_cmd(cmd: str, check: bool = True, env: Optional[Dict] = None) -> subprocess.CompletedProcess:
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    return subprocess.run(cmd, shell=True, executable="/bin/bash", text=True, capture_output=True, check=check, env=full_env)


def parse_time_v(log_path: str) -> Tuple[float, float]:
    txt = open(log_path, "r", encoding="utf-8", errors="ignore").read()
    m_wall = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*([0-9:.]+)", txt)
    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*([0-9]+)", txt)
    if not m_wall or not m_rss:
        raise RuntimeError(f"Failed parsing time -v:\n{txt}")
    parts = m_wall.group(1).split(":")
    if len(parts) == 2:
        wall_s = int(parts[0]) * 60 + float(parts[1])
    elif len(parts) == 3:
        wall_s = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    else:
        wall_s = float(parts[0])
    return wall_s, int(m_rss.group(1)) / 1024.0


def iter_fasta(path: str):
    cur_id, buf = None, []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    yield cur_id, "".join(buf)
                cur_id = line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
        if cur_id is not None:
            yield cur_id, "".join(buf)


def canonical_af_id(raw_id: str) -> str:
    """Normalize AFDB header (e.g. AF-P12345-F1-model_v4) to canonical UniProt ID."""
    s = raw_id
    if s.startswith("AF-"):
        parts = s.split("-")
        if len(parts) >= 2:
            return parts[1]
    return s[:30]


def sample_cbin_random(src_path: str, dst_path: str, n_sample: int, seed: int = 42) -> None:
    """Uniformly sample n_sample items across the entire .cbin (avoids class-sorted bias!)."""
    with open(src_path, "rb") as fin:
        hdr = struct.unpack("<8I", fin.read(32))
        magic, ver, n_total, dim, n_bits, has_bias, _, _ = hdr
        assert magic == BIOC_MAGIC and n_sample <= n_total
        n_words = dim >> 6
        ids_arr = np.frombuffer(fin.read(n_total * BIOC_ID_LEN), dtype=f"S{BIOC_ID_LEN}")
        bias_arr = np.frombuffer(fin.read(n_total * 4), dtype="<i4") if has_bias else None
        planes = [
            np.frombuffer(fin.read(n_total * n_words * 8), dtype="<u8").reshape(n_total, n_words)
            for _ in range(n_bits)
        ]
    idx = np.sort(np.random.default_rng(seed).permutation(n_total)[:n_sample])
    with open(dst_path, "wb") as fout:
        fout.write(struct.pack("<8I", BIOC_MAGIC, ver, n_sample, dim, n_bits, has_bias, 0, 0))
        fout.write(ids_arr[idx].tobytes())
        if has_bias:
            fout.write(bias_arr[idx].tobytes())
        for p in planes:
            fout.write(np.ascontiguousarray(p[idx]).tobytes())


def slice_cbin(src_path: str, dst_path: str, n_keep: int) -> None:
    """Zero-re-encode exact prefix slice of a split-plane .cbin file."""
    with open(src_path, "rb") as fin:
        hdr = struct.unpack("<8I", fin.read(32))
        magic, ver, n_total, dim, n_bits, has_bias, _, _ = hdr
        assert magic == BIOC_MAGIC and n_keep <= n_total
        n_words = dim >> 6
        ids_bytes = fin.read(n_total * BIOC_ID_LEN)[: n_keep * BIOC_ID_LEN]
        bias_bytes = fin.read(n_total * 4)[: n_keep * 4] if has_bias else b""
        planes = []
        for _ in range(n_bits):
            p_bytes = fin.read(n_total * n_words * 8)
            planes.append(p_bytes[: n_keep * n_words * 8])
    with open(dst_path, "wb") as fout:
        fout.write(struct.pack("<8I", BIOC_MAGIC, ver, n_keep, dim, n_bits, has_bias, 0, 0))
        fout.write(ids_bytes)
        if has_bias:
            fout.write(bias_bytes)
        for pb in planes:
            fout.write(pb)


def eval_subset_queries(meta: Dict, query_ids: List[str], tsv_path: str) -> Dict[str, float]:
    """
    Evaluate 1,000 SCOPe40 queries against Needle-in-a-Haystack Top-500 hits.
    - Recall@500 (Remote SF, Fold, Rare SF <=5): fraction of true SCOPe40 homologs retained in Top-500.
    - Sens@1stFP (strict): non-SCOPe40 AFDB hits are ignored OR counted? We compute SCOPe-only Sens@1stFP
      (ranking among SCOPe40 needles) AND strict Needle-in-Haystack Recall@100 / Recall@500!
    """
    sf_counts = Counter(m["superfamily"] for m in meta.values())
    fam_counts = Counter(m["family"] for m in meta.values())
    fold_counts = Counter(m["fold"] for m in meta.values())

    # Load raw Top-500 hits (keep ALL hits including AFDB decoys so rank < 500 reflects true haystack competition!)
    raw_cands: Dict[str, List[str]] = defaultdict(list)
    q_set = set(query_ids)
    with open(tsv_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            q, t = parts[0], parts[1]
            if q in q_set and q != t and len(raw_cands[q]) < 500:
                raw_cands[q].append(t)

    r100_sf, r500_sf, s1fp_sf = [], [], []
    r500_fd, r500_rare = [], []
    for qid in query_ids:
        qm = meta[qid]
        q_fam, q_sf, q_fold = qm["family"], qm["superfamily"], qm["fold"]
        n_pos_sf = sf_counts[q_sf] - fam_counts[q_fam]
        n_pos_fd = fold_counts[q_fold] - sf_counts[q_sf]
        is_rare = sf_counts[q_sf] <= 5

        hits = raw_cands.get(qid, [])
        c100 = c500 = c1fp = f500 = 0
        seen_fp = False
        for rk, tid in enumerate(hits):
            if tid not in meta:
                continue  # AFDB background protein occupies a Top-500 slot (dilutes Recall@500!)
            tm = meta[tid]
            if tm["fold"] != q_fold:
                seen_fp = True
                continue
            if tm["family"] == q_fam:
                continue
            elif tm["superfamily"] == q_sf:
                if rk < 100: c100 += 1
                if rk < 500: c500 += 1
                if not seen_fp: c1fp += 1
            else:
                if rk < 500: f500 += 1

        if n_pos_sf > 0:
            r100_sf.append(c100 / n_pos_sf)
            r500_sf.append(c500 / n_pos_sf)
            s1fp_sf.append(c1fp / n_pos_sf)
            if is_rare:
                r500_rare.append(c500 / n_pos_sf)
        if n_pos_fd > 0:
            r500_fd.append(f500 / n_pos_fd)

    return {
        "sf_r100": float(np.mean(r100_sf)),
        "sf_r500": float(np.mean(r500_sf)),
        "sf_1fp": float(np.mean(s1fp_sf)),
        "fold_r500": float(np.mean(r500_fd)),
        "rare_sf_r500": float(np.mean(r500_rare)) if r500_rare else 0.0,
    }


def compute_native_af_overlap(fs_tsv: str, bb_tsv: str, scope_ids: set, query_ids: List[str]) -> Tuple[float, float]:
    """Compute fraction of Foldseek mode1's Top-50 and Top-100 native AFDB hits captured in biobit Top-500."""
    q_set = set(query_ids)
    fs_af: Dict[str, List[str]] = defaultdict(list)
    with open(fs_tsv, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2: continue
            q, t = parts[0], parts[1]
            if q in q_set and t not in scope_ids and len(fs_af[q]) < 100:
                fs_af[q].append(t)

    bb_top500: Dict[str, set] = defaultdict(set)
    with open(bb_tsv, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2: continue
            q, t = parts[0], parts[1]
            if q in q_set and len(bb_top500[q]) < 500:
                bb_top500[q].add(t)

    ov50, ov100 = [], []
    for q in query_ids:
        af_hits = fs_af.get(q, [])
        if not af_hits:
            continue
        bset = bb_top500.get(q, set())
        h50 = af_hits[:50]
        h100 = af_hits[:100]
        ov50.append(sum(1 for t in h50 if t in bset) / len(h50))
        ov100.append(sum(1 for t in h100 if t in bset) / len(h100))
    return float(np.mean(ov50)), float(np.mean(ov100))


def main() -> None:
    os.makedirs(os.path.join(WORK_EXP, "p6"), exist_ok=True)
    os.makedirs(os.path.join(DRIVE_EXP, "results"), exist_ok=True)
    p6dir = os.path.join(WORK_EXP, "p6")
    src_dir = os.path.join(DRIVE_EXP, "src")
    audit_sh = os.path.join(DRIVE_ROOT, "common", "audit_isa.sh")

    # ------------------------------------------------------------------
    # 0. Compile & Audit Phase 6 C99 Binaries on Colab Xeon
    # ------------------------------------------------------------------
    print("=== [0] Compiling & Auditing Phase 6 C99 Cascade + Batch Encoder ===", flush=True)
    cas_bin = os.path.join(WORK_EXP, "bin", "biobit_cascade_search")
    cas_test = os.path.join(WORK_EXP, "bin", "test_biobit_cascade_diff")
    enc_db_bin = os.path.join(WORK_EXP, "bin", "biobit_encode_db")

    run_cmd(f"gcc -O3 -march=native -mpopcnt -std=c99 -Wall -Wextra -Werror -o {cas_bin} {src_dir}/biobit_cascade_search.c")
    run_cmd(f"gcc -O2 -march=native -mpopcnt -std=c99 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -o {cas_test} {src_dir}/test_biobit_cascade_diff.c")
    run_cmd(f"gcc -O3 -march=native -mpopcnt -ffast-math -fopenmp -std=c99 -Wall -Wextra -Werror -o {enc_db_bin} {src_dir}/biobit_encode_db.c -lm")
    run_cmd(f"cp {cas_bin} {enc_db_bin} {DRIVE_EXP}/bin/")

    r_diff = run_cmd(cas_test)
    with open(os.path.join(DRIVE_EXP, "results", "diff_test_cascade_asan.log"), "w") as f:
        f.write(r_diff.stdout)
    print(r_diff.stdout.strip(), flush=True)

    r_isa = run_cmd(f"bash {audit_sh} {cas_bin} biobit_cascade_search_one_query")
    with open(os.path.join(DRIVE_EXP, "results", "isa_audit_phase6_cascade.log"), "w") as f:
        f.write(r_isa.stdout)
    print("[ISA PASS] biobit_cascade_search::biobit_cascade_search_one_query", flush=True)

    # ------------------------------------------------------------------
    # 1. Verify MSB Cascade on SCOPe40 (11,211 items)
    # ------------------------------------------------------------------
    print("\n=== [1] Verifying Zero-Extra-Byte MSB Cascade on SCOPe40 (11k) ===", flush=True)
    benc_path = os.path.join(WORK_EXP, "tmp", "model_128B.benc")
    s40_aa = os.path.join(WORK_EXP, "data", "scope40_aa.fasta")
    s40_di = os.path.join(WORK_EXP, "data", "scope40_3di.fasta")
    meta = ep.load_metadata(os.path.join(DRIVE_EXP, "data", "scope40_meta.tsv"))
    scope_ids = set(meta.keys())

    # Encode SCOPe40 4-bit queries, sample 1024 anchors, encode 2-bit DB with Anchor-CSLS
    s40_q4 = os.path.join(p6dir, "s40_q4.cbin")
    s40_anc = os.path.join(p6dir, "s40_anc1024.cbin")
    s40_db2 = os.path.join(p6dir, "s40_db2.cbin")
    run_cmd(f"{enc_db_bin} {benc_path} {s40_aa} {s40_di} {s40_q4} 4")
    sample_cbin_random(s40_q4, s40_anc, 1024, seed=42)
    run_cmd(f"{enc_db_bin} {benc_path} {s40_aa} {s40_di} {s40_db2} 2 {s40_anc}")

    s40_cas_rows = []
    for label, C_val in [("full_4x2", 0), ("cascade_5pct", 560), ("cascade_10pct", 1121), ("cascade_20pct", 2242)]:
        out_tsv = os.path.join(p6dir, f"s40_{label}.tsv")
        tlog = os.path.join(p6dir, "s40_time.log")
        run_cmd(f"/usr/bin/time -v -o {tlog} {cas_bin} {s40_q4} {s40_db2} {out_tsv} 500 {C_val} --skip-self")
        ws, rm = parse_time_v(tlog)
        cands = ep.load_candidates(out_tsv, valid_domains=scope_ids, max_k=500)
        rows = ep.evaluate_predictions(meta, cands, rare_sf_max_size=5)
        m = {(str(r["subset"]), str(r["level"])): r for r in rows}
        sf = m[("all", "Superfamily (remote)")]
        fd = m[("all", "Fold")]
        rsf = m[("rare_sf_le5", "Superfamily (remote)")]
        s40_cas_rows.append({
            "config": label, "cascade_C": C_val, "wall_s": f"{ws:.2f}", "rss_mb": f"{rm:.2f}",
            "sf_r100": f"{sf['recall_at_100']:.4f}", "sf_r500": f"{sf['recall_at_500']:.4f}",
            "sf_1fp": f"{sf['sens_at_1st_fp']:.4f}", "fold_r500": f"{fd['recall_at_500']:.4f}",
            "rare_sf_r500": f"{rsf['recall_at_500']:.4f}",
        })
        print(
            f"[SCOPe40 Cascade] {label:<14} C={C_val:<5} | wall={ws:5.2f}s RSS={rm:5.2f}MB | "
            f"SF R@500={sf['recall_at_500']:.4f} 1stFP={sf['sens_at_1st_fp']:.4f} | Rare R@500={rsf['recall_at_500']:.4f}",
            flush=True,
        )
    with open(os.path.join(DRIVE_EXP, "results", "phase6_cascade_scope40.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(s40_cas_rows[0].keys()))
        w.writeheader()
        w.writerows(s40_cas_rows)

    # ------------------------------------------------------------------
    # 2. Deduplicate & Merge Real AlphaFold (~1M) + SCOPe40 Needles
    # ------------------------------------------------------------------
    print("\n=== [2] Deduplicating Real AlphaFold (Swiss-Prot + Proteome) ===", flush=True)
    # AFDB download already verified complete

    merged_aa = os.path.join(p6dir, "afdb_merged_aa.fasta")
    merged_di = os.path.join(p6dir, "afdb_merged_3di.fasta")

    # Collect unique real AFDB entries (deduplicated by canonical UniProt ID)
    seen_af = set()
    af_records = []  # store (cid, aa, di)
    sp_raw = pr_raw = dup_cnt = short_cnt = 0

    for src_name, aa_p, di_p in [
        ("Swiss-Prot", os.path.join(AFDIR, "sp_aa.fasta"), os.path.join(AFDIR, "sp_3di.fasta")),
        ("Proteome", os.path.join(AFDIR, "pr_aa.fasta"), os.path.join(AFDIR, "pr_3di.fasta")),
    ]:
        if not (os.path.exists(aa_p) and os.path.exists(di_p)):
            print(f"WARNING: missing {aa_p} or {di_p}", flush=True)
            continue
        cnt = 0
        for (id_a, seq_a), (id_d, seq_d) in zip(iter_fasta(aa_p), iter_fasta(di_p)):
            cnt += 1
            if len(seq_a) != len(seq_d) or len(seq_a) < 20:
                short_cnt += 1
                continue
            cid = canonical_af_id(id_a)
            if cid in seen_af or cid in scope_ids:
                dup_cnt += 1
                continue
            seen_af.add(cid)
            af_records.append((cid, seq_a, seq_d))
        if src_name == "Swiss-Prot":
            sp_raw = cnt
        else:
            pr_raw = cnt

    n_af = len(af_records)
    print(
        f"Real AFDB Stats: Swiss-Prot raw={sp_raw:,}, Proteome raw={pr_raw:,}, "
        f"Duplicates/overlap removed={dup_cnt:,}, Short/invalid={short_cnt:,}, "
        f"Unique real AFDB N_af={n_af:,}",
        flush=True,
    )

    # Deterministic shuffle of real AFDB background so 100k/250k/500k prefixes are unbiased
    rng = np.random.default_rng(42)
    perm = rng.permutation(n_af)

    # Write unified Needle-in-a-Haystack FASTAs: [0..11210] = SCOPe40, [11211..] = shuffled real AFDB
    n_s40 = 0
    with open(merged_aa, "w") as fa, open(merged_di, "w") as fd:
        for (id_a, seq_a), (id_d, seq_d) in zip(iter_fasta(s40_aa), iter_fasta(s40_di)):
            fa.write(f">{id_a}\n{seq_a}\n")
            fd.write(f">{id_d}\n{seq_d}\n")
            n_s40 += 1
        for idx in perm:
            cid, sa, sd = af_records[idx]
            fa.write(f">{cid}\n{sa}\n")
            fd.write(f">{cid}\n{sd}\n")
    n_max = n_s40 + n_af
    print(f"Unified Needle-in-a-Haystack DB: N_max={n_max:,} ({n_s40:,} SCOPe40 + {n_af:,} real AFDB)", flush=True)

    # Free Python list memory before C99 encoding!
    del af_records, seen_af, perm

    # Encode full ~1M DB in C99 (OpenMP 2 vCPUs) using frozen SCOPe40 .benc + 1024 anchors (ZERO SVD re-fit!)
    db_full_cbin = os.path.join(p6dir, "db_full_128B.cbin")
    enc_tlog = os.path.join(p6dir, "enc_1m_time.log")
    print(f"C99 stream-encoding N={n_max:,} proteins to 128B 2-bit .cbin + Anchor-CSLS (M=1024)...", flush=True)
    run_cmd(f"/usr/bin/time -v -o {enc_tlog} {enc_db_bin} {benc_path} {merged_aa} {merged_di} {db_full_cbin} 2 {s40_anc}")
    enc_1m_wall, enc_1m_rss = parse_time_v(enc_tlog)
    cbin_mb = os.path.getsize(db_full_cbin) / (1024.0 * 1024.0)
    print(
        f"[1M C99 Offline Encode] N={n_max:,} | wall={enc_1m_wall:.1f}s (2 vCPUs) | "
        f"Max RSS={enc_1m_rss:.1f} MB | .cbin size={cbin_mb:.2f} MB ({os.path.getsize(db_full_cbin)/n_max:.1f} B/prot incl. ID+bias)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. Stratified 1,000 SCOPe40 Queries + 1-Core C99 Query Encode
    # ------------------------------------------------------------------
    sf_counts = Counter(m["superfamily"] for m in meta.values())
    fam_counts = Counter(m["family"] for m in meta.values())
    rare_qs = [did for did, m in meta.items() if sf_counts[m["superfamily"]] <= 5 and (sf_counts[m["superfamily"]] - fam_counts[m["family"]]) > 0]
    comm_qs = [did for did, m in meta.items() if sf_counts[m["superfamily"]] > 5 and (sf_counts[m["superfamily"]] - fam_counts[m["family"]]) > 0]
    rng_q = np.random.default_rng(42)
    sel_rare = sorted(rng_q.choice(rare_qs, size=min(200, len(rare_qs)), replace=False).tolist())
    sel_comm = sorted(rng_q.choice(comm_qs, size=1000 - len(sel_rare), replace=False).tolist())
    q1000_ids = sel_rare + sel_comm
    q1000_set = set(q1000_ids)

    q1000_aa = os.path.join(p6dir, "q1000_aa.fasta")
    q1000_di = os.path.join(p6dir, "q1000_3di.fasta")
    with open(q1000_aa, "w") as fa, open(q1000_di, "w") as fd:
        for (id_a, sa), (id_d, sd) in zip(iter_fasta(s40_aa), iter_fasta(s40_di)):
            if id_a in q1000_set:
                fa.write(f">{id_a}\n{sa}\n")
                fd.write(f">{id_d}\n{sd}\n")

    q1000_cbin = os.path.join(p6dir, "q1000_4b.cbin")
    q_enc_log = os.path.join(p6dir, "q1000_enc.log")
    run_cmd(f"/usr/bin/time -v -o {q_enc_log} {enc_db_bin} {benc_path} {q1000_aa} {q1000_di} {q1000_cbin} 4", env={"OMP_NUM_THREADS": "1"})
    q1000_enc_s, q1000_enc_rss = parse_time_v(q_enc_log)
    print(f"[1,000 Queries 1-Core C99 Encode] wall={q1000_enc_s:.2f}s ({q1000_enc_s:.3f} ms/q) RSS={q1000_enc_rss:.1f} MB", flush=True)

    # Create Foldseek query DB for 1,000 queries
    fs_q_db = os.path.join(p6dir, "fs_q1000_ss")
    run_cmd(f"rm -f {fs_q_db}* && {FS} base:createdb {q1000_di} {fs_q_db} -v 0")

    # ------------------------------------------------------------------
    # 4. Scaling & Memory-Wall + Needle-in-a-Haystack Benchmark
    # ------------------------------------------------------------------
    scales = [100000, 250000, 500000, n_max]
    scaling_rows = []
    recall_rows = []

    # First log N=11,211 (SCOPe40 baseline for the 1,000 stratified queries)
    s40_q1000_tsv = os.path.join(p6dir, "s40_q1000_full.tsv")
    run_cmd(f"{cas_bin} {q1000_cbin} {s40_db2} {s40_q1000_tsv} 500 0")
    r_11k = eval_subset_queries(meta, q1000_ids, s40_q1000_tsv)
    recall_rows.append({"N": n_s40, "method": "biobit_128B_full4x2", "cascade_C": 0, **{k: f"{v:.4f}" for k, v in r_11k.items()}, "af_ov50": "", "af_ov100": ""})
    print(f"[N={n_s40:,}] biobit_full4x2 | SF R@500={r_11k['sf_r500']:.4f} 1stFP={r_11k['sf_1fp']:.4f} Fold={r_11k['fold_r500']:.4f} Rare={r_11k['rare_sf_r500']:.4f}", flush=True)

    # Helper to extract first N sequences from merged_di for Foldseek DB
    def build_fs_db_prefix(n_keep: int, db_out: str) -> float:
        fa_sub = db_out + ".fa"
        with open(fa_sub, "w") as fout:
            for idx, (did, seq) in enumerate(iter_fasta(merged_di)):
                if idx >= n_keep:
                    break
                fout.write(f">{did}\n{seq}\n")
        run_cmd(f"rm -f {db_out}* && {FS} base:createdb {fa_sub} {db_out} -v 0")
        os.remove(fa_sub)
        tot_b = sum(os.path.getsize(os.path.join(p6dir, fn)) for fn in os.listdir(p6dir) if fn.startswith(os.path.basename(db_out)))
        return tot_b / (1024.0 * 1024.0)

    for N_cur in scales:
        print(f"\n================ SCALE N = {N_cur:,} ================", flush=True)
        db_sub_cbin = db_full_cbin if N_cur == n_max else os.path.join(p6dir, f"db_{N_cur}.cbin")
        if N_cur < n_max:
            slice_cbin(db_full_cbin, db_sub_cbin, N_cur)
        db_cbin_mb = os.path.getsize(db_sub_cbin) / (1024.0 * 1024.0)

        # 4A. Biobit Full 4x2 (C=0)
        out_full = os.path.join(p6dir, f"bb_full_{N_cur}.tsv")
        tlog = os.path.join(p6dir, "t.log")
        run_cmd(f"/usr/bin/time -v -o {tlog} {cas_bin} {q1000_cbin} {db_sub_cbin} {out_full} 500 0")
        w_full, r_full = parse_time_v(tlog)
        rec_full = eval_subset_queries(meta, q1000_ids, out_full)
        scaling_rows.append({
            "N": N_cur, "method": "biobit_128B_full4x2", "cascade_C": 0,
            "index_mb": f"{db_cbin_mb:.2f}", "max_rss_mb": f"{r_full:.2f}",
            "search_1000q_s": f"{w_full:.2f}", "ms_per_query": f"{w_full:.3f}",
            "q_encode_ms": f"{q1000_enc_s:.3f}", "notes": "128B/prot split-plane",
        })
        print(f"[N={N_cur:,}] biobit_full4x2   | idx={db_cbin_mb:6.1f}MB RSS={r_full:6.1f}MB | 1000q={w_full:6.2f}s ({w_full:6.2f}ms/q) | SF R@500={rec_full['sf_r500']:.4f} Rare={rec_full['rare_sf_r500']:.4f}", flush=True)

        # 4B. Biobit MSB Cascade (C=20000 for all scales; also C=10000 & C=50000 at N_max)
        c_list = [10000, 20000, 50000] if N_cur == n_max else [20000]
        cas_out_map = {}
        for C_val in c_list:
            out_cas = os.path.join(p6dir, f"bb_cas{C_val}_{N_cur}.tsv")
            run_cmd(f"/usr/bin/time -v -o {tlog} {cas_bin} {q1000_cbin} {db_sub_cbin} {out_cas} 500 {C_val}")
            w_cas, r_cas = parse_time_v(tlog)
            rec_cas = eval_subset_queries(meta, q1000_ids, out_cas)
            cas_out_map[C_val] = (out_cas, rec_cas)
            scaling_rows.append({
                "N": N_cur, "method": f"biobit_128B_cascade_C{C_val}", "cascade_C": C_val,
                "index_mb": f"{db_cbin_mb:.2f}", "max_rss_mb": f"{r_cas:.2f}",
                "search_1000q_s": f"{w_cas:.2f}", "ms_per_query": f"{w_cas:.3f}",
                "q_encode_ms": f"{q1000_enc_s:.3f}", "notes": f"0 extra bytes, {w_full/max(w_cas,1e-6):.2f}x vs full4x2",
            })
            print(f"[N={N_cur:,}] biobit_cas C={C_val:<5}| idx={db_cbin_mb:6.1f}MB RSS={r_cas:6.1f}MB | 1000q={w_cas:6.2f}s ({w_cas:6.2f}ms/q) | SF R@500={rec_cas['sf_r500']:.4f} Rare={rec_cas['rare_sf_r500']:.4f}", flush=True)

        # 4C. Foldseek mode1 (ungappedprefilter) & mode0 (k-mer prefilter)
        fs_db_sub = os.path.join(p6dir, f"fs_db_{N_cur}")
        fs_idx_mb = build_fs_db_prefix(N_cur, fs_db_sub)

        # Foldseek mode1
        fs_m1_pref = os.path.join(p6dir, f"fs_m1_{N_cur}")
        fs_m1_tsv = os.path.join(p6dir, f"fs_m1_{N_cur}.tsv")
        run_cmd(f"rm -f {fs_m1_pref}* {fs_m1_tsv}")
        r_m1 = run_cmd(
            f"/usr/bin/time -v -o {tlog} {FS} ungappedprefilter {fs_q_db} {fs_db_sub} {fs_m1_pref} "
            f"-c 0 -e 1.79769e+308 --cov-mode 0 --comp-bias-corr 1 --comp-bias-corr-scale 0.15 "
            f"--min-ungapped-score 30 --mask-n-repeat 6 --max-seqs 500 --db-load-mode 0 --gpu 0 "
            f"--prefilter-mode 1 --threads 1 --compressed 0 -v 1",
            check=False,
        )
        ov50_full = ov100_full = ov50_cas = ov100_cas = ""
        if r_m1.returncode == 0:
            w_m1, r_m1_rss = parse_time_v(tlog)
            run_cmd(f"{FS} createtsv {fs_q_db} {fs_db_sub} {fs_m1_pref} {fs_m1_tsv} -v 0")
            rec_m1 = eval_subset_queries(meta, q1000_ids, fs_m1_tsv)
            o50f, o100f = compute_native_af_overlap(fs_m1_tsv, out_full, scope_ids, q1000_ids)
            o50c, o100c = compute_native_af_overlap(fs_m1_tsv, cas_out_map[20000][0], scope_ids, q1000_ids)
            ov50_full, ov100_full = f"{o50f:.4f}", f"{o100f:.4f}"
            ov50_cas, ov100_cas = f"{o50c:.4f}", f"{o100c:.4f}"
            scaling_rows.append({
                "N": N_cur, "method": "foldseek_mode1_ungapped", "cascade_C": "",
                "index_mb": f"{fs_idx_mb:.2f}", "max_rss_mb": f"{r_m1_rss:.2f}",
                "search_1000q_s": f"{w_m1:.2f}", "ms_per_query": f"{w_m1:.3f}",
                "q_encode_ms": "0.000", "notes": "native 3Di ungapped",
            })
            recall_rows.append({"N": N_cur, "method": "foldseek_mode1_ungapped", "cascade_C": "", **{k: f"{v:.4f}" for k, v in rec_m1.items()}, "af_ov50": "1.0000", "af_ov100": "1.0000"})
            print(f"[N={N_cur:,}] foldseek_mode1   | idx={fs_idx_mb:6.1f}MB RSS={r_m1_rss:6.1f}MB | 1000q={w_m1:6.2f}s ({w_m1:6.2f}ms/q) | SF R@500={rec_m1['sf_r500']:.4f} Rare={rec_m1['rare_sf_r500']:.4f} | AFov50(full/cas)={ov50_full}/{ov50_cas}", flush=True)
        else:
            scaling_rows.append({"N": N_cur, "method": "foldseek_mode1_ungapped", "cascade_C": "", "index_mb": f"{fs_idx_mb:.2f}", "max_rss_mb": "ERR", "search_1000q_s": "ERR", "ms_per_query": "ERR", "q_encode_ms": "0", "notes": f"RC={r_m1.returncode}"})

        recall_rows.append({"N": N_cur, "method": "biobit_128B_full4x2", "cascade_C": 0, **{k: f"{v:.4f}" for k, v in rec_full.items()}, "af_ov50": ov50_full, "af_ov100": ov100_full})
        for C_val, (_, rc) in cas_out_map.items():
            recall_rows.append({"N": N_cur, "method": f"biobit_128B_cascade_C{C_val}", "cascade_C": C_val, **{k: f"{v:.4f}" for k, v in rc.items()}, "af_ov50": ov50_cas if C_val == 20000 else "", "af_ov100": ov100_cas if C_val == 20000 else ""})

        # Foldseek mode0 (k-mer prefilter — explicitly capture --split behavior & Max RSS on 12 GB RAM!)
        fs_m0_pref = os.path.join(p6dir, f"fs_m0_{N_cur}")
        run_cmd(f"rm -f {fs_m0_pref}*")
        r_m0 = run_cmd(
            f"/usr/bin/time -v -o {tlog} {FS} prefilter {fs_q_db} {fs_db_sub} {fs_m0_pref} "
            f"-s 9.5 -k 0 --target-search-mode 0 --max-seq-len 65535 --max-seqs 500 "
            f"--split 0 --split-mode 2 --split-memory-limit 0 -c 0 --cov-mode 0 "
            f"--comp-bias-corr 1 --comp-bias-corr-scale 0.15 --diag-score 1 --exact-kmer-matching 0 "
            f"--mask 0 --mask-prob 0.999995 --mask-lower-case 1 --mask-n-repeat 6 "
            f"--min-ungapped-score 30 --add-self-matches 0 --spaced-kmer-mode 1 "
            f"--db-load-mode 0 --threads 1 --compressed 0 -v 3",
            check=False,
        )
        m_sp = re.search(r"Split database into (\d+) chunks|k-mer table.*|Index table:.*", r_m0.stdout + "\n" + r_m0.stderr)
        split_note = m_sp.group(0).strip()[:60] if m_sp else f"RC={r_m0.returncode}"
        if r_m0.returncode == 0:
            w_m0, r_m0_rss = parse_time_v(tlog)
            scaling_rows.append({
                "N": N_cur, "method": "foldseek_mode0_kmer", "cascade_C": "",
                "index_mb": f"{fs_idx_mb:.2f}", "max_rss_mb": f"{r_m0_rss:.2f}",
                "search_1000q_s": f"{w_m0:.2f}", "ms_per_query": f"{w_m0:.3f}",
                "q_encode_ms": "0.000", "notes": split_note,
            })
            print(f"[N={N_cur:,}] foldseek_mode0   | idx={fs_idx_mb:6.1f}MB RSS={r_m0_rss:6.1f}MB | 1000q={w_m0:6.2f}s ({w_m0:6.2f}ms/q) | {split_note}", flush=True)
        else:
            scaling_rows.append({
                "N": N_cur, "method": "foldseek_mode0_kmer", "cascade_C": "",
                "index_mb": f"{fs_idx_mb:.2f}", "max_rss_mb": "OOM/ERR",
                "search_1000q_s": "OOM/ERR", "ms_per_query": "OOM/ERR",
                "q_encode_ms": "0.000", "notes": f"RC={r_m0.returncode} {split_note}",
            })
            print(f"[N={N_cur:,}] foldseek_mode0   | FAILED RC={r_m0.returncode} ({split_note})", flush=True)

        # Clean up large temporary Foldseek pref files to keep disk tidy
        run_cmd(f"rm -f {fs_m0_pref}* {fs_m1_pref}* {fs_m1_tsv} {fs_db_sub}* {out_full}")
        for cv in c_list:
            run_cmd(f"rm -f {cas_out_map[cv][0]}")
        if N_cur < n_max:
            run_cmd(f"rm -f {db_sub_cbin}")

        # Flush CSVs after every scale checkpoint so partial results are always saved!
        with open(os.path.join(DRIVE_EXP, "results", "phase6_scaling_1m.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(scaling_rows[0].keys()))
            w.writeheader()
            w.writerows(scaling_rows)
        with open(os.path.join(DRIVE_EXP, "results", "phase6_recall_1m.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(recall_rows[0].keys()))
            w.writeheader()
            w.writerows(recall_rows)

    print("\nALL PHASE 6 1M BENCHMARKS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
