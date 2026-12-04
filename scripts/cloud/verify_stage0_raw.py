#!/usr/bin/env python3
"""
Stage-0 Automated Raw Foldseek DB Quality Gate (verify_stage0_raw.py).

Strictly validates AFDB50 (50M-58M) and full AFDB (210M-220M) before burning
64-core cloud hours:
  1. AA / _ss / _h .index line counts within expected range & mutually consistent
  2. Strict monotonic increasing uint64_t IDs & 64-bit offset bounds across shards (.0, .1, ...)
  3. .dbtype non-compressed flag check (bit 31 & bit 16 MUST be 0)
  4. _ca and _ca.index existence & non-empty (required for Stage-3 TM-score)
  5. Random 20-record deep payload check: printable AA & 3Di with strictly equal length > 0,
     and valid non-empty printable _h protein ID.

Exits non-zero on ANY FAIL (never silently passes).
"""

import argparse
import os
import random
import struct
import sys
from typing import List, Tuple


class GateReport:
    def __init__(self) -> None:
        self.rows: List[Tuple[str, str, str]] = []  # (status, check, detail)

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

    def print_summary(self, title: str) -> None:
        print("\n" + "=" * 78)
        print(f" {title}")
        print("=" * 78)
        for status, check, detail in self.rows:
            print(f"  [{status:4s}] {check:<42s} | {detail}")
        print("-" * 78)
        print(f"  Summary: PASS={self.n_pass}  WARN={self.n_warn}  FAIL={self.n_fail}")
        if self.n_fail > 0:
            print("  VERDICT: FAIL — DO NOT PROCEED TO STAGE 1/2 BUILD UNTIL FIXED!")
        else:
            print("  VERDICT: PASS — Stage-0 Raw Foldseek DBs verified clean.")
        print("=" * 78)


def discover_shards(base: str) -> List[Tuple[int, int, str]]:
    """Return list of (start_off, size, path) in strict numeric shard order (.0, .1, ..., .10)."""
    shards = []
    if os.path.exists(f"{base}.0") and (not os.path.exists(base) or os.path.getsize(base) == 0):
        k = 0
        cum = 0
        while os.path.exists(f"{base}.{k}"):
            p = f"{base}.{k}"
            sz = os.path.getsize(p)
            shards.append((cum, sz, p))
            cum += sz
            k += 1
    elif os.path.exists(base):
        shards.append((0, os.path.getsize(base), base))
    return shards


def read_from_shards(shards: List[Tuple[int, int, str]], off: int, length: int) -> bytes:
    rem, cur = length, off
    out = bytearray()
    for start, sz, path in shards:
        if cur < start + sz:
            l_off = cur - start
            take = min(rem, sz - l_off)
            with open(path, "rb") as f:
                f.seek(l_off)
                out.extend(f.read(take))
            cur += take
            rem -= take
            if rem == 0:
                break
    return bytes(out)


def check_dbtype_uncompressed(base: str) -> Tuple[bool, str]:
    dt = base + ".dbtype"
    if not os.path.exists(dt):
        return True, "no .dbtype file (treated as uncompressed)"
    if os.path.getsize(dt) < 4:
        return False, f"{dt} truncated (<4 bytes)"
    with open(dt, "rb") as f:
        raw = struct.unpack("<I", f.read(4))[0]
    if (raw & 0x80000000) != 0 or ((raw >> 16) & 1) != 0:
        return False, f"compressed flag set in {dt} (raw=0x{raw:08x}); run foldseek decompressdb"
    return True, f"uncompressed (raw=0x{raw:08x})"


def scan_index_strict(idx_path: str, total_bytes: int) -> Tuple[bool, int, int, str]:
    """Verify strict monotonic uint64_t IDs & offset+len <= total_bytes."""
    if not os.path.exists(idx_path) or os.path.getsize(idx_path) == 0:
        return False, 0, 0, f"missing or empty index {idx_path}"
    n_lines = 0
    prev_id = -1
    max_end = 0
    with open(idx_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            parts = s.split()
            if len(parts) < 3:
                return False, n_lines, max_end, f"malformed line {line_no} in {idx_path}"
            try:
                rid = int(parts[0])
                off = int(parts[1])
                ln = int(parts[2])
            except ValueError:
                return False, n_lines, max_end, f"non-integer field at line {line_no} in {idx_path}"
            if rid < 0 or off < 0 or ln < 0:
                return False, n_lines, max_end, f"negative value at line {line_no} in {idx_path}"
            if rid <= prev_id:
                return False, n_lines, max_end, f"non-monotonic ID at line {line_no}: {prev_id} -> {rid}"
            prev_id = rid
            if off + ln > max_end:
                max_end = off + ln
            n_lines += 1
    if max_end > total_bytes:
        return False, n_lines, max_end, f"max_end ({max_end}) > total_shard_bytes ({total_bytes})"
    return True, n_lines, max_end, f"monotonic OK, entries={n_lines:,}, max_end={max_end:,} B"


def is_printable_seq(b: bytes) -> bool:
    if not b:
        return False
    return all(0x21 <= c <= 0x7E for c in b)


def verify_one_db(
    rep: GateReport,
    tag: str,
    prefix: str,
    min_n: int,
    max_n: int,
    sample_n: int,
    seed: int,
) -> None:
    # 1. Stream shards, .dbtype, .index monotonicity & counts
    counts = {}
    shards_map = {}
    for suffix, name in (("", "aa"), ("_ss", "3di"), ("_h", "header")):
        base = prefix + suffix
        idx_p = base + ".index"

        shards = discover_shards(base)
        if not shards:
            rep.fail(f"{tag}:{name}:data_files", f"missing data file/shards for {base}")
            continue
        tot_b = sum(sz for _, sz, _ in shards)
        if tot_b == 0:
            rep.fail(f"{tag}:{name}:data_files", f"0-byte data stream for {base}")
            continue
        shards_map[name] = shards
        rep.ok(f"{tag}:{name}:shards", f"{len(shards)} shard(s), total={tot_b / 1e9:.3f} GB")

        ok_dt, dt_msg = check_dbtype_uncompressed(base)
        if ok_dt:
            rep.ok(f"{tag}:{name}:dbtype", dt_msg)
        else:
            rep.fail(f"{tag}:{name}:dbtype", dt_msg)

        ok_idx, n_lines, _, idx_msg = scan_index_strict(idx_p, tot_b)
        counts[name] = n_lines
        if not ok_idx:
            rep.fail(f"{tag}:{name}:index", idx_msg)
        elif not (min_n <= n_lines <= max_n):
            rep.fail(f"{tag}:{name}:count_range", f"entries={n_lines:,} outside [{min_n:,}, {max_n:,}]")
        else:
            rep.ok(f"{tag}:{name}:index", f"{idx_msg} (in [{min_n:,}, {max_n:,}])")

    # Mutual count agreement across AA, 3Di, header
    if all(k in counts and counts[k] > 0 for k in ("aa", "3di", "header")):
        na, ns, nh = counts["aa"], counts["3di"], counts["header"]
        diff_frac = max(abs(na - ns), abs(na - nh)) / max(1, na)
        if diff_frac > 0.001:
            rep.fail(f"{tag}:count_consistency", f"AA={na:,}, 3Di={ns:,}, H={nh:,} differ by {diff_frac:.4%}")
        else:
            rep.ok(f"{tag}:count_consistency", f"AA={na:,}, 3Di={ns:,}, H={nh:,} (max diff {diff_frac:.6%})")

    # 2. Check _ca & _ca.index existence and non-empty (required for Stage 3 TM-score)
    ca_base = prefix + "_ca"
    ca_idx = ca_base + ".index"
    ca_shards = discover_shards(ca_base)
    ca_tot = sum(sz for _, sz, _ in ca_shards)
    if ca_shards and ca_tot > 0 and os.path.exists(ca_idx) and os.path.getsize(ca_idx) > 0:
        rep.ok(f"{tag}:ca_coords", f"present ({len(ca_shards)} shard(s), {ca_tot / 1e9:.3f} GB, _ca.index={os.path.getsize(ca_idx):,} B)")
    else:
        rep.fail(f"{tag}:ca_coords", f"missing or empty _ca / _ca.index at {ca_base} (required for TM-score)")

    # 3. Random sample_n records deep payload check
    if not all(k in shards_map and counts.get(k, 0) > 0 for k in ("aa", "3di", "header")):
        rep.fail(f"{tag}:sample_payload", "skipped due to missing streams above")
        return

    n_total = counts["aa"]
    rng = random.Random(seed)
    k_pick = min(sample_n, n_total)
    picked_lines = set(rng.sample(range(n_total), k_pick))

    aa_picks = {}
    with open(prefix + ".index", "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in picked_lines:
                p = line.split()
                aa_picks[int(p[0])] = (int(p[1]), int(p[2]))
                if len(aa_picks) == k_pick:
                    break

    needed_ids = set(aa_picks.keys())
    ss_picks, h_picks = {}, {}
    with open(prefix + "_ss.index", "r", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            rid = int(p[0])
            if rid in needed_ids:
                ss_picks[rid] = (int(p[1]), int(p[2]))
                if len(ss_picks) == len(needed_ids):
                    break
    with open(prefix + "_h.index", "r", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            rid = int(p[0])
            if rid in needed_ids:
                h_picks[rid] = (int(p[1]), int(p[2]))
                if len(h_picks) == len(needed_ids):
                    break

    bad_records = []
    good = 0
    for rid in sorted(needed_ids):
        if rid not in ss_picks or rid not in h_picks:
            bad_records.append(f"id={rid}: missing in _ss or _h")
            continue
        ba = read_from_shards(shards_map["aa"], *aa_picks[rid]).rstrip(b"\x00\r\n ")
        bs = read_from_shards(shards_map["3di"], *ss_picks[rid]).rstrip(b"\x00\r\n ")
        bh = read_from_shards(shards_map["header"], *h_picks[rid]).rstrip(b"\x00\r\n ").lstrip(b">")
        acc = bh.split()[0] if bh.split() else b""
        if not is_printable_seq(ba) or not is_printable_seq(bs):
            bad_records.append(f"id={rid}: non-printable AA/3Di bytes")
        elif len(ba) != len(bs):
            bad_records.append(f"id={rid}: len(AA)={len(ba)} != len(3Di)={len(bs)}")
        elif not is_printable_seq(acc):
            bad_records.append(f"id={rid}: invalid/empty header accession")
        else:
            good += 1

    if bad_records:
        rep.fail(f"{tag}:sample_payload", f"{len(bad_records)}/{k_pick} bad: {bad_records[:3]}")
    else:
        rep.ok(f"{tag}:sample_payload", f"{good}/{k_pick} random records verified (printable AA==3Di len, valid ID)")


def resolve_db_prefix(data_dir: str, name: str) -> str:
    candidates = [
        os.path.join(data_dir, "raw", name, name),
        os.path.join(data_dir, "raw", "afdb", "afdb") if name == "afdb214m" else "",
    ]
    for c in candidates:
        if c and os.path.exists(c + ".index"):
            return c
    return candidates[0]


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-0 automated raw Foldseek DB QA gate")
    ap.add_argument("--data-dir", default="/data", help="Cloud disk mount root (default: /data)")
    ap.add_argument("--db", choices=("all", "afdb50", "afdb214m"), default="all", help="Which DB(s) to verify")
    ap.add_argument("--afdb50-prefix", default="", help="Optional explicit afdb50 prefix override")
    ap.add_argument("--afdb214m-prefix", default="", help="Optional explicit afdb214m prefix override")
    ap.add_argument("--sample-n", type=int, default=20, help="Number of random records to deep-check (default: 20)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    ap.add_argument("--min-54m", type=int, default=50_000_000)
    ap.add_argument("--max-54m", type=int, default=75_000_000)
    ap.add_argument("--min-214m", type=int, default=200_000_000)
    ap.add_argument("--max-214m", type=int, default=260_000_000)
    args = ap.parse_args()

    rep = GateReport()
    if args.db in ("all", "afdb50"):
        p54 = args.afdb50_prefix or resolve_db_prefix(args.data_dir, "afdb50")
        verify_one_db(rep, "afdb50", p54, args.min_54m, args.max_54m, args.sample_n, args.seed)
    if args.db in ("all", "afdb214m"):
        p214 = args.afdb214m_prefix or resolve_db_prefix(args.data_dir, "afdb214m")
        verify_one_db(rep, "afdb214m", p214, args.min_214m, args.max_214m, args.sample_n, args.seed + 1)

    rep.print_summary("ByteFold Stage-0 Raw Foldseek DB Verification Gate")
    sys.exit(1 if rep.n_fail > 0 else 0)


if __name__ == "__main__":
    main()
