#!/usr/bin/env python3
"""
End-to-end compiled-binary oracle test for bin/bytefold_cascade_search.
Generates random 2-bit DB + 4-bit Query .cbin v2 files, computes exact integer
inner products + Anchor-CSLS subtraction directly from the scalar formula
s_q[d] * s_t[d] - bias[t], executes the compiled production binary (default,
--low-mem, and --disable-csls), and asserts exact top-K IDs and exact integer
scores match 100% (so any mutation in production C99 scoring fails immediately).
"""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path
import random

BIN_PATH = Path(__file__).resolve().parent.parent / "bin" / "bytefold_cascade_search"


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def pack_u64_planes(qvals, n_bits: int, dim: int):
    n_words = dim // 64
    planes = [[0] * (len(qvals) * n_words) for _ in range(n_bits)]
    for i, row in enumerate(qvals):
        base = i * n_words
        for d, v in enumerate(row):
            w = d >> 6
            bit = d & 63
            for p in range(n_bits):
                if (v >> p) & 1:
                    planes[p][base + w] |= (1 << bit)
    return planes


def write_cbin_v2(path: Path, ids, planes, dim: int, n_bits: int, bias=None):
    N = len(ids)
    n_words = dim // 64
    has_bias = 1 if bias is not None else 0
    ids_offset = 128
    ids_bytes = N * 32
    bias_offset = align_up(ids_offset + ids_bytes, 8) if has_bias else 0
    bias_end = (bias_offset + N * 4) if has_bias else (ids_offset + ids_bytes)
    planes_offset = align_up(bias_end, 64)
    plane_stride_bytes = align_up(N * n_words * 8, 64)
    total_bytes = planes_offset + n_bits * plane_stride_bytes

    hdr = bytearray(128)
    struct.pack_into(
        "<6I7Q", hdr, 0,
        0x42494F43, 2, dim, n_bits, has_bias, 32,
        N, N, total_bytes, ids_offset, bias_offset, planes_offset, plane_stride_bytes,
    )
    with open(path, "wb") as f:
        f.write(hdr)
        for s in ids:
            b = s.encode("ascii")[:31]
            f.write(b + b"\x00" * (32 - len(b)))
        if has_bias:
            pad1 = bias_offset - (ids_offset + ids_bytes)
            if pad1:
                f.write(b"\x00" * pad1)
            for bv in bias:
                f.write(struct.pack("<i", bv))
        pad2 = planes_offset - bias_end
        if pad2:
            f.write(b"\x00" * pad2)
        stride_pad = plane_stride_bytes - N * n_words * 8
        for p in range(n_bits):
            for wval in planes[p]:
                f.write(struct.pack("<Q", wval))
            if stride_pad:
                f.write(b"\x00" * stride_pad)


def main():
    rng = random.Random(20261206)
    N_db, N_q, D, topk, cascade_C = 200, 12, 512, 20, 40
    db_vals = [[rng.randrange(4) for _ in range(D)] for _ in range(N_db)]
    # Inject deliberate MSB ties (entries 50..79 share identical MSB plane with entry 50)
    for ti in range(51, 80):
        for d in range(D):
            db_vals[ti][d] = (db_vals[50][d] & 2) | (db_vals[ti][d] & 1)
    q_vals = [[rng.randrange(16) for _ in range(D)] for _ in range(N_q)]
    bias = [rng.randint(-500, 500) for _ in range(N_db)]
    db_ids = [f"T{i:05d}" for i in range(N_db)]
    q_ids = [f"Q{i:04d}" for i in range(N_q)]

    # Exact naive scalar oracle: s_q = 2*qv - 15, s_t = 2*tv - 3
    oracle_csls = {}
    oracle_raw = {}
    oracle_cascade = {}
    for qi in range(N_q):
        sq = [2 * v - 15 for v in q_vals[qi]]
        q_msb = [(v >> 3) & 1 for v in q_vals[qi]]
        scored_csls, scored_raw = [], []
        hds = []
        hist = [0] * (D + 1)
        for ti in range(N_db):
            st = [2 * v - 3 for v in db_vals[ti]]
            dot = sum(a * b for a, b in zip(sq, st))
            scored_raw.append((-dot, ti, dot))
            scored_csls.append((-(dot - bias[ti]), ti, dot - bias[ti]))
            hd = sum(1 for a, b in zip(q_msb, db_vals[ti]) if a != ((b >> 1) & 1))
            hds.append(hd)
            hist[hd] += 1
        scored_raw.sort()
        scored_csls.sort()
        oracle_raw[q_ids[qi]] = [(db_ids[t], sc) for _, t, sc in scored_raw[:topk]]
        oracle_csls[q_ids[qi]] = [(db_ids[t], sc) for _, t, sc in scored_csls[:topk]]

        # Independent Stage-1a histogram + boundary tau step-down + Stage-1b exact oracle
        cum = 0
        tau = D
        for d_bin in range(D + 1):
            cum += hist[d_bin]
            if cum >= cascade_C:
                tau = d_bin
                break
        surv_scored = []
        survivors = 0
        for ti in range(N_db):
            hd = hds[ti]
            if hd <= tau:
                st = [2 * v - 3 for v in db_vals[ti]]
                sc = sum(a * b for a, b in zip(sq, st)) - bias[ti]
                surv_scored.append((-sc, ti, sc))
                survivors += 1
                if survivors >= cascade_C and hd == tau:
                    if tau > 0:
                        tau -= 1
        surv_scored.sort()
        oracle_cascade[q_ids[qi]] = [(db_ids[t], sc) for _, t, sc in surv_scored[:topk]]

    with tempfile.TemporaryDirectory(prefix="bf_oracle_") as td:
        td_p = Path(td)
        db_p = td_p / "db.cbin"
        q_p = td_p / "q.cbin"
        write_cbin_v2(db_p, db_ids, pack_u64_planes(db_vals, 2, D), D, 2, bias=bias)
        write_cbin_v2(q_p, q_ids, pack_u64_planes(q_vals, 4, D), D, 4, bias=None)

        for label, c_arg, extra_flags, oracle in [
            ("linear-default+CSLS", "0", ["-t", "4"], oracle_csls),
            ("linear-noCSLS", "0", ["-t", "4", "--disable-csls"], oracle_raw),
            ("cascade-C40-default", str(cascade_C), ["-t", "4"], oracle_cascade),
            ("cascade-C40-lowmem", str(cascade_C), ["-t", "4", "--low-mem"], oracle_cascade),
        ]:
            out_p = td_p / f"{label}.tsv"
            subprocess.run(
                [str(BIN_PATH), str(q_p), str(db_p), str(out_p), str(topk), c_arg] + extra_flags,
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            got = {}
            with open(out_p, "r") as f:
                for line in f:
                    p = line.rstrip("\n").split("\t")
                    got.setdefault(p[0], []).append((p[1], int(p[2])))
            for qid, exp_list in oracle.items():
                if got.get(qid) != exp_list:
                    print(f"[FAIL] {label} mismatch on {qid}:", file=sys.stderr)
                    print("  expected:", exp_list[:5], file=sys.stderr)
                    print("  got     :", got.get(qid, [])[:5], file=sys.stderr)
                    return 1
            print(f"[PASS] E2E Compiled Binary Oracle ({label}): {N_q}x{topk} exact IDs & integer scores matched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
