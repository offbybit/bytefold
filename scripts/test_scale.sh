#!/usr/bin/env bash
# Automated pre-cloud scale, equivalence, 64-bit >4GB offset, and ASan+UBSan test suite.
# Invoked by: make test_scale

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENC_BIN="${ROOT_DIR}/bin/bytefold_encode_db"
SRC_BIN="${ROOT_DIR}/bin/bytefold_cascade_search"
ENC_ASAN="${ROOT_DIR}/bin/bytefold_encode_db_asan"
SRC_ASAN="${ROOT_DIR}/bin/bytefold_cascade_search_asan"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/bytefold_scale_test.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "================================================================"
echo " ByteFold Pre-Cloud 214M Scale Verification Suite"
echo " Workspace: ${TMP_DIR}"
echo "================================================================"

# ------------------------------------------------------------------
# Step 0: Generate deterministic .benc model + realistic test fixtures
# ------------------------------------------------------------------
python3 - "$TMP_DIR" <<'PYEOF'
import os
import random
import struct
import sys
import numpy as np

out_dir = sys.argv[1]
rng = np.random.default_rng(20260401)
py_rng = random.Random(20260401)

# 1. Generate deterministic .benc model (real production dimensions: dim=512)
n_sp = 8992 + 17584 + 4496  # 31072
r_aa = 8
r_di = 8
n_dn = r_di + 5 * (r_di ** 2) + r_aa + 3 * (r_aa ** 2) + r_aa * r_di  # 592
dim = 512

idf = rng.uniform(0.5, 4.0, size=n_sp).astype(np.float32)
e_aa_w = rng.normal(0.0, 0.3, size=(20, r_aa)).astype(np.float32)
e_di_w = rng.normal(0.0, 0.3, size=(20, r_di)).astype(np.float32)
W_sp = rng.normal(0.0, 0.02, size=(n_sp, dim)).astype(np.float32)
W_dn = rng.normal(0.0, 0.05, size=(n_dn, dim)).astype(np.float32)
mu = rng.normal(0.0, 0.01, size=dim).astype(np.float32)
# Orthogonal Q_rot via QR on small blocks (fast & well-conditioned)
Q_rot = np.zeros((dim, dim), dtype=np.float32)
for b in range(0, dim, 32):
    q, _ = np.linalg.qr(rng.normal(size=(32, 32)))
    Q_rot[b:b+32, b:b+32] = q.astype(np.float32)

benc_path = os.path.join(out_dir, "test_model.benc")
with open(benc_path, "wb") as f:
    f.write(struct.pack("<6I", 0x42454E43, n_sp, n_dn, dim, r_aa, r_di))
    for arr in (idf, e_aa_w, e_di_w, W_sp, W_dn, mu, Q_rot):
        f.write(arr.tobytes())

# 2. Generate 200 synthetic proteins (including duplicates for exact tie tests + long accessions)
ALPH = "ACDEFGHIKLMNPQRSTVWY"
records = []
for i in range(200):
    if i in (25, 26, 27):
        # Exact duplicates to stress score tie-breaking & cascade tau boundary tie cap
        aa, di = records[10][1], records[10][2]
    else:
        L = py_rng.randint(60, 220)
        aa = "".join(py_rng.choice(ALPH) for _ in range(L))
        di = "".join(py_rng.choice(ALPH) for _ in range(L))
    # Include accessions longer than 31 chars to test .idmap full recovery
    if i % 10 == 0:
        acc = f"AF-A0A000LONGACCESSION{i:04d}-F1-model_v4_extra_tag"
    else:
        acc = f"AF-P{i:05d}-F1-model_v4"
    records.append((acc, aa, di))

def write_fasta(prefix, recs):
    with open(prefix + "_aa.fa", "w") as fa, open(prefix + "_3di.fa", "w") as fd:
        for acc, aa, di in recs:
            fa.write(f">{acc} synthetic description\n{aa}\n")
            fd.write(f">{acc} synthetic description\n{di}\n")

def write_foldseek_single(prefix, recs, start_id=0):
    aa_f = open(prefix, "wb")
    ss_f = open(prefix + "_ss", "wb")
    h_f  = open(prefix + "_h", "wb")
    aa_i = open(prefix + ".index", "w")
    ss_i = open(prefix + "_ss.index", "w")
    h_i  = open(prefix + "_h.index", "w")

    for path, dbtype in ((prefix + ".dbtype", 0), (prefix + "_ss.dbtype", 12), (prefix + "_h.dbtype", 11)):
        with open(path, "wb") as df:
            df.write(struct.pack("<I", dbtype))

    off_a = off_s = off_h = 0
    for k, (acc, aa, di) in enumerate(recs):
        rid = start_id + k
        ba = (aa + "\n\x00").encode("ascii")
        bs = (di + "\n\x00").encode("ascii")
        bh = (f"{acc} synthetic description\n\x00").encode("ascii")
        aa_f.write(ba); ss_f.write(bs); h_f.write(bh)
        aa_i.write(f"{rid}\t{off_a}\t{len(ba)}\n")
        ss_i.write(f"{rid}\t{off_s}\t{len(bs)}\n")
        h_i.write(f"{rid}\t{off_h}\t{len(bh)}\n")
        off_a += len(ba); off_s += len(bs); off_h += len(bh)

    for f in (aa_f, ss_f, h_f, aa_i, ss_i, h_i):
        f.close()

def write_foldseek_sharded(prefix, recs, n_shards_aa=11, n_shards_ss=12, n_shards_h=11):
    """Create independent multi-shard Foldseek DBs (.0 .. .10 / .11) to test numeric ordering."""
    for path, dbtype in ((prefix + ".dbtype", 0), (prefix + "_ss.dbtype", 12), (prefix + "_h.dbtype", 11)):
        with open(path, "wb") as df:
            df.write(struct.pack("<I", dbtype))

    def dump_stream(base, payloads, n_shards):
        chunks = [[] for _ in range(n_shards)]
        for idx, b in enumerate(payloads):
            # Preserve global sequential order across shards .0, .1, ..., .10
            s = min(n_shards - 1, (idx * n_shards) // len(payloads))
            chunks[s].append((idx, b))
        cum_off = 0
        with open(base + ".index", "w") as idxf:
            for s in range(n_shards):
                with open(f"{base}.{s}", "wb") as sf:
                    for rid, b in chunks[s]:
                        sf.write(b)
                        idxf.write(f"{rid}\t{cum_off}\t{len(b)}\n")
                        cum_off += len(b)

    dump_stream(prefix, [(aa + "\n\x00").encode("ascii") for _, aa, _ in recs], n_shards_aa)
    dump_stream(prefix + "_ss", [(di + "\n\x00").encode("ascii") for _, _, di in recs], n_shards_ss)
    dump_stream(prefix + "_h", [(f"{acc} desc\n\x00").encode("ascii") for acc, _, _ in recs], n_shards_h)

# Clean full set (200 proteins) & anchors/queries subset (32 proteins)
write_fasta(os.path.join(out_dir, "clean"), records)
write_fasta(os.path.join(out_dir, "anc"), records[:32])
write_foldseek_single(os.path.join(out_dir, "fs_clean"), records)
write_foldseek_sharded(os.path.join(out_dir, "fs_sharded"), records, 11, 12, 11)

# 3. Malformed Foldseek DB (missing IDs in _ss/_h + empty + AA/3Di length mismatches)
bad_prefix = os.path.join(out_dir, "fs_bad")
valid_subset = []
aa_f = open(bad_prefix, "wb")
ss_f = open(bad_prefix + "_ss", "wb")
h_f  = open(bad_prefix + "_h", "wb")
aa_i = open(bad_prefix + ".index", "w")
ss_i = open(bad_prefix + "_ss.index", "w")
h_i  = open(bad_prefix + "_h.index", "w")
off_a = off_s = off_h = 0
for k, (acc, aa, di) in enumerate(records[:60]):
    rid = k * 3 + 1  # non-contiguous monotonic IDs
    if k == 5:
        # Missing in _ss
        ba = (aa + "\n\x00").encode(); bh = (acc + "\n\x00").encode()
        aa_f.write(ba); h_f.write(bh)
        aa_i.write(f"{rid}\t{off_a}\t{len(ba)}\n"); h_i.write(f"{rid}\t{off_h}\t{len(bh)}\n")
        off_a += len(ba); off_h += len(bh)
        continue
    if k == 12:
        # Missing in _h
        ba = (aa + "\n\x00").encode(); bs = (di + "\n\x00").encode()
        aa_f.write(ba); ss_f.write(bs)
        aa_i.write(f"{rid}\t{off_a}\t{len(ba)}\n"); ss_i.write(f"{rid}\t{off_s}\t{len(bs)}\n")
        off_a += len(ba); off_s += len(bs)
        continue
    if k == 20:
        # AA/3Di length mismatch
        ba = (aa + "\n\x00").encode(); bs = (di[:-5] + "\n\x00").encode(); bh = (acc + "\n\x00").encode()
        aa_f.write(ba); ss_f.write(bs); h_f.write(bh)
        aa_i.write(f"{rid}\t{off_a}\t{len(ba)}\n"); ss_i.write(f"{rid}\t{off_s}\t{len(bs)}\n"); h_i.write(f"{rid}\t{off_h}\t{len(bh)}\n")
        off_a += len(ba); off_s += len(bs); off_h += len(bh)
        continue
    if k == 33:
        # Empty 3Di sequence (just newline+NUL)
        ba = (aa + "\n\x00").encode(); bs = b"\n\x00"; bh = (acc + "\n\x00").encode()
        aa_f.write(ba); ss_f.write(bs); h_f.write(bh)
        aa_i.write(f"{rid}\t{off_a}\t{len(ba)}\n"); ss_i.write(f"{rid}\t{off_s}\t{len(bs)}\n"); h_i.write(f"{rid}\t{off_h}\t{len(bh)}\n")
        off_a += len(ba); off_s += len(bs); off_h += len(bh)
        continue
    ba = (aa + "\n\x00").encode(); bs = (di + "\n\x00").encode(); bh = (acc + "\n\x00").encode()
    aa_f.write(ba); ss_f.write(bs); h_f.write(bh)
    aa_i.write(f"{rid}\t{off_a}\t{len(ba)}\n"); ss_i.write(f"{rid}\t{off_s}\t{len(bs)}\n"); h_i.write(f"{rid}\t{off_h}\t{len(bh)}\n")
    off_a += len(ba); off_s += len(bs); off_h += len(bh)
    valid_subset.append((acc, aa, di))
for f in (aa_f, ss_f, h_f, aa_i, ss_i, h_i):
    f.close()
write_fasta(os.path.join(out_dir, "valid_expected"), valid_subset)

# 4. Unsorted .index negative test fixture
unsorted_prefix = os.path.join(out_dir, "fs_unsorted")
write_foldseek_single(unsorted_prefix, records[:10])
with open(unsorted_prefix + ".index", "r") as f:
    lines = f.readlines()
lines[3], lines[4] = lines[4], lines[3]  # break monotonic ID order
with open(unsorted_prefix + ".index", "w") as f:
    f.writelines(lines)

# 5. Compressed .dbtype negative test fixtures (bit 31 & bit 16)
comp31_prefix = os.path.join(out_dir, "fs_comp31")
write_foldseek_single(comp31_prefix, records[:5])
with open(comp31_prefix + ".dbtype", "wb") as f:
    f.write(struct.pack("<I", 0x80000000 | 0))

comp16_prefix = os.path.join(out_dir, "fs_comp16")
write_foldseek_single(comp16_prefix, records[:5])
with open(comp16_prefix + "_ss.dbtype", "wb") as f:
    f.write(struct.pack("<I", 0x00010000 | 12))

# 6. >4 GB SPARSE FILE 64-bit offset boundary test fixture (logical > 5.0 GB, real disk < 1 MB)
sparse_prefix = os.path.join(out_dir, "fs_sparse5g")
sparse_recs = records[40:70]  # 30 strictly distinct proteins (no duplicate sequences)
# Place first 20 near offset 0, next 5 past 4.5 GiB (4,831,838,208), last 5 past 5.0 GiB (5,368,709,120)
OFF_4_5G = 4831838208  # > 2^32 (4,294,967,296)
OFF_5_0G = 5368709120
LOGICAL_END = 5400000000

aa_f = open(sparse_prefix, "wb")
ss_f = open(sparse_prefix + "_ss", "wb")
h_f  = open(sparse_prefix + "_h", "wb")
aa_i = open(sparse_prefix + ".index", "w")
ss_i = open(sparse_prefix + "_ss.index", "w")
h_i  = open(sparse_prefix + "_h.index", "w")

off_a = off_s = off_h = 0
for k, (acc, aa, di) in enumerate(sparse_recs):
    if k == 20:
        off_a = OFF_4_5G + 123
        off_s = OFF_4_5G + 4567
        off_h = OFF_4_5G + 891
    elif k == 25:
        off_a = OFF_5_0G + 77
        off_s = OFF_5_0G + 999
        off_h = OFF_5_0G + 333
    ba = (aa + "\n\x00").encode("ascii")
    bs = (di + "\n\x00").encode("ascii")
    bh = (f"{acc} sparse_high_offset\n\x00").encode("ascii")
    aa_f.seek(off_a); aa_f.write(ba)
    ss_f.seek(off_s); ss_f.write(bs)
    h_f.seek(off_h);  h_f.write(bh)
    aa_i.write(f"{k}\t{off_a}\t{len(ba)}\n")
    ss_i.write(f"{k}\t{off_s}\t{len(bs)}\n")
    h_i.write(f"{k}\t{off_h}\t{len(bh)}\n")
    off_a += len(ba); off_s += len(bs); off_h += len(bh)

for f in (aa_f, ss_f, h_f):
    f.flush()
    os.ftruncate(f.fileno(), LOGICAL_END)
    f.close()
for f in (aa_i, ss_i, h_i):
    f.close()

write_fasta(os.path.join(out_dir, "sparse_expected"), sparse_recs)
write_fasta(os.path.join(out_dir, "sparse_queries"), sparse_recs[20:])  # the 10 >4.5GB targets

print("[Fixture] Generated .benc, clean/sharded/malformed/negative/5GB-sparse fixtures OK.")
PYEOF

MODEL="${TMP_DIR}/test_model.benc"

# ------------------------------------------------------------------
# Test 1: Equivalence (FASTA == Foldseek single == Foldseek 11-shard, -t 1 == -t 8)
# ------------------------------------------------------------------
echo ""
echo "=== [Test 1] Equivalence & Multi-Thread Determinism (FASTA vs Foldseek, -t 1 vs -t 8) ==="
"$ENC_BIN" "$MODEL" "${TMP_DIR}/anc_aa.fa" "${TMP_DIR}/anc_3di.fa" "${TMP_DIR}/anc_4b.cbin" 4 -t 1 >/dev/null 2>&1

# Without anchors
"$ENC_BIN" "$MODEL" "${TMP_DIR}/clean_aa.fa" "${TMP_DIR}/clean_3di.fa" "${TMP_DIR}/fa_t1.cbin" 2 -t 1 --idmap "${TMP_DIR}/fa_t1.idmap" --batch 37 2>/dev/null
"$ENC_BIN" "$MODEL" --foldseek-db "${TMP_DIR}/fs_clean" "${TMP_DIR}/fs_t1.cbin" 2 -t 1 --idmap "${TMP_DIR}/fs_t1.idmap" --batch 37 2>/dev/null
"$ENC_BIN" "$MODEL" --foldseek-db "${TMP_DIR}/fs_clean" "${TMP_DIR}/fs_t8.cbin" 2 -t 8 --idmap "${TMP_DIR}/fs_t8.idmap" --batch 37 2>/dev/null
"$ENC_BIN" "$MODEL" --foldseek-db "${TMP_DIR}/fs_sharded" "${TMP_DIR}/fs_sh_t4.cbin" 2 -t 4 --idmap "${TMP_DIR}/fs_sh_t4.idmap" --batch 37 2>/dev/null

# With Anchor-CSLS 4-bit anchors
"$ENC_BIN" "$MODEL" "${TMP_DIR}/clean_aa.fa" "${TMP_DIR}/clean_3di.fa" "${TMP_DIR}/fa_anc_t1.cbin" 2 "${TMP_DIR}/anc_4b.cbin" -t 1 2>/dev/null
"$ENC_BIN" "$MODEL" --foldseek-db "${TMP_DIR}/fs_clean" "${TMP_DIR}/fs_anc_t1.cbin" 2 "${TMP_DIR}/anc_4b.cbin" -t 1 2>/dev/null
"$ENC_BIN" "$MODEL" --foldseek-db "${TMP_DIR}/fs_clean" "${TMP_DIR}/fs_anc_t8.cbin" 2 "${TMP_DIR}/anc_4b.cbin" -t 8 2>/dev/null

sha_eq() {
    local a="$1" b="$2" label="$3"
    local ha hb
    ha="$(sha256sum "$a" | awk '{print $1}')"
    hb="$(sha256sum "$b" | awk '{print $1}')"
    if [[ "$ha" != "$hb" ]]; then
        echo "[FAIL] ${label}: SHA-256 mismatch (${ha} vs ${hb})" >&2
        exit 1
    fi
    echo "  [PASS] ${label}: SHA-256 = ${ha}"
}

sha_eq "${TMP_DIR}/fa_t1.cbin"     "${TMP_DIR}/fs_t1.cbin"     "FASTA vs Foldseek DB (.cbin)"
sha_eq "${TMP_DIR}/fa_t1.idmap"    "${TMP_DIR}/fs_t1.idmap"    "FASTA vs Foldseek DB (.idmap)"
sha_eq "${TMP_DIR}/fs_t1.cbin"     "${TMP_DIR}/fs_t8.cbin"     "Foldseek DB -t 1 vs -t 8 (.cbin)"
sha_eq "${TMP_DIR}/fs_t1.idmap"    "${TMP_DIR}/fs_t8.idmap"    "Foldseek DB -t 1 vs -t 8 (.idmap)"
sha_eq "${TMP_DIR}/fs_t1.cbin"     "${TMP_DIR}/fs_sh_t4.cbin"  "Single-file vs 11-Shard (.0..10) numeric order (.cbin)"
sha_eq "${TMP_DIR}/fs_t1.idmap"    "${TMP_DIR}/fs_sh_t4.idmap" "Single-file vs 11-Shard (.0..10) numeric order (.idmap)"
sha_eq "${TMP_DIR}/fa_anc_t1.cbin" "${TMP_DIR}/fs_anc_t1.cbin" "FASTA vs Foldseek DB with Anchor-CSLS (.cbin)"
sha_eq "${TMP_DIR}/fs_anc_t1.cbin" "${TMP_DIR}/fs_anc_t8.cbin" "Anchor-CSLS -t 1 vs -t 8 (.cbin)"

# ------------------------------------------------------------------
# Test 2: Search Determinism (-t 1 vs -t 8, --low-mem == default, v1 == v2)
# ------------------------------------------------------------------
echo ""
echo "=== [Test 2] Cascade Search Determinism (-t 1 vs -t 8, --low-mem vs default, v1 vs v2) ==="
"$SRC_BIN" "${TMP_DIR}/anc_4b.cbin" "${TMP_DIR}/fs_anc_t1.cbin" "${TMP_DIR}/res_c40_t1.tsv" 20 40 -t 1 --idmap "${TMP_DIR}/fs_t1.idmap" --latency-log "${TMP_DIR}/lat_t1.tsv"
"$SRC_BIN" "${TMP_DIR}/anc_4b.cbin" "${TMP_DIR}/fs_anc_t1.cbin" "${TMP_DIR}/res_c40_t8.tsv" 20 40 -t 8 --idmap "${TMP_DIR}/fs_t1.idmap" --latency-log "${TMP_DIR}/lat_t8.tsv"
"$SRC_BIN" "${TMP_DIR}/anc_4b.cbin" "${TMP_DIR}/fs_anc_t1.cbin" "${TMP_DIR}/res_c40_lowmem_t1.tsv" 20 40 -t 1 --low-mem --idmap "${TMP_DIR}/fs_t1.idmap"
"$SRC_BIN" "${TMP_DIR}/anc_4b.cbin" "${TMP_DIR}/fs_anc_t1.cbin" "${TMP_DIR}/res_c40_lowmem_t8.tsv" 20 40 -t 8 --low-mem --idmap "${TMP_DIR}/fs_t1.idmap"
"$SRC_BIN" "${TMP_DIR}/anc_4b.cbin" "${TMP_DIR}/fs_anc_t1.cbin" "${TMP_DIR}/res_c0_def.tsv" 20 0 -t 1
"$SRC_BIN" "${TMP_DIR}/anc_4b.cbin" "${TMP_DIR}/fs_anc_t1.cbin" "${TMP_DIR}/res_c0_lowmem.tsv" 20 0 -t 4 --low-mem

python3 - "${TMP_DIR}/lat_t1.tsv" "${TMP_DIR}/lat_t8.tsv" <<'PYEOF'
import math, sys
for p in sys.argv[1:]:
    rows = [l.strip().split("\t") for l in open(p) if l.strip()]
    assert len(rows) == 32, f"{p}: expected 32 latency rows, got {len(rows)}"
    for i, r in enumerate(rows):
        assert int(r[0]) == i and math.isfinite(float(r[2])) and float(r[2]) > 0.0
print("  [PASS] --latency-log verified: 32/32 deterministic query-order positive latency rows (-t 1 & -t 8)")
PYEOF

sha_eq "${TMP_DIR}/res_c40_t1.tsv" "${TMP_DIR}/res_c40_t8.tsv"        "Cascade C=40: -t 1 vs -t 8 TSV"
sha_eq "${TMP_DIR}/res_c40_t1.tsv" "${TMP_DIR}/res_c40_lowmem_t1.tsv" "Cascade C=40: default vs --low-mem (-t 1) exact tie order"
sha_eq "${TMP_DIR}/res_c40_t1.tsv" "${TMP_DIR}/res_c40_lowmem_t8.tsv" "Cascade C=40: default vs --low-mem (-t 8) exact tie order"
sha_eq "${TMP_DIR}/res_c0_def.tsv" "${TMP_DIR}/res_c0_lowmem.tsv"     "Cascade C=0: default vs --low-mem (-t 4) TSV"

# Legacy .cbin v1 backward-compatibility check
python3 - "${TMP_DIR}/fs_anc_t1.cbin" "${TMP_DIR}/fs_anc_v1.cbin" <<'PYEOF'
import struct, sys
with open(sys.argv[1], "rb") as f:
    raw = f.read()
magic, ver, dim, n_bits, has_bias, id_len = struct.unpack_from("<6I", raw, 0)
n_items, cap_items, total_b, ids_off, bias_off, planes_off, stride_b = struct.unpack_from("<7Q", raw, 24)
assert magic == 0x42494F43 and ver == 2
n_words = dim >> 6
p_bytes = n_items * n_words * 8
with open(sys.argv[2], "wb") as o:
    o.write(struct.pack("<8I", magic, 1, n_items, dim, n_bits, has_bias, 0, 0))
    o.write(raw[ids_off:ids_off + n_items * 32])
    if has_bias:
        o.write(raw[bias_off:bias_off + n_items * 4])
    for p in range(n_bits):
        po = planes_off + p * stride_b
        o.write(raw[po:po + p_bytes])
PYEOF
"$SRC_BIN" "${TMP_DIR}/anc_4b.cbin" "${TMP_DIR}/fs_anc_v1.cbin" "${TMP_DIR}/res_v1.tsv" 20 40 -t 1
"$SRC_BIN" "${TMP_DIR}/anc_4b.cbin" "${TMP_DIR}/fs_anc_t1.cbin" "${TMP_DIR}/res_v2.tsv" 20 40 -t 1
sha_eq "${TMP_DIR}/res_v1.tsv" "${TMP_DIR}/res_v2.tsv" "Legacy .cbin v1 vs v2 search output"

# ------------------------------------------------------------------
# Test 3: Boundary Defenses (Skip-offset decoupling, unsorted .index, compressed .dbtype)
# ------------------------------------------------------------------
echo ""
echo "=== [Test 3] Boundary Defenses (Skip decoupling, unsorted .index, compressed .dbtype) ==="
"$ENC_BIN" "$MODEL" --foldseek-db "${TMP_DIR}/fs_bad" "${TMP_DIR}/bad_out.cbin" 2 "${TMP_DIR}/anc_4b.cbin" -t 4 --idmap "${TMP_DIR}/bad_out.idmap" --batch 11 2>"${TMP_DIR}/bad_enc.log"
"$ENC_BIN" "$MODEL" "${TMP_DIR}/valid_expected_aa.fa" "${TMP_DIR}/valid_expected_3di.fa" "${TMP_DIR}/valid_exp.cbin" 2 "${TMP_DIR}/anc_4b.cbin" -t 1 --idmap "${TMP_DIR}/valid_exp.idmap" 2>/dev/null
"$ENC_BIN" "$MODEL" "${TMP_DIR}/valid_expected_aa.fa" "${TMP_DIR}/valid_expected_3di.fa" "${TMP_DIR}/valid_exp_q4.cbin" 4 -t 1 2>/dev/null

# Verify n_items < capacity_items decoupling AND identical search results with --idmap!
python3 - "${TMP_DIR}/bad_out.cbin" "${TMP_DIR}/bad_out.idmap" <<'PYEOF'
import struct, sys
with open(sys.argv[1], "rb") as f:
    hdr = f.read(128)
magic, ver, dim, n_bits, has_bias, id_len = struct.unpack_from("<6I", hdr, 0)
n_items, cap_items, total_b, ids_off, bias_off, planes_off, stride_b = struct.unpack_from("<7Q", hdr, 24)
assert n_items == 56 and cap_items == 58, f"Expected n_items=56 cap=58, got n={n_items} cap={cap_items}"
with open(sys.argv[2], "rb") as f:
    ihdr = f.read(64)
imagic, iver, n_rec, cap_rec, off_off, str_off, str_b = struct.unpack_from("<2I5Q", ihdr, 0)
assert imagic == 0x42464944 and n_rec == 56 and cap_rec == 58, f"idmap mismatch n={n_rec} cap={cap_rec}"
print(f"  [PASS] Decoupled v2 header verified: n_items={n_items} < capacity_items={cap_items}, plane_stride_bytes={stride_b}")
PYEOF

"$SRC_BIN" "${TMP_DIR}/valid_exp_q4.cbin" "${TMP_DIR}/bad_out.cbin" "${TMP_DIR}/bad_search.tsv" 10 25 -t 2 --idmap "${TMP_DIR}/bad_out.idmap"
"$SRC_BIN" "${TMP_DIR}/valid_exp_q4.cbin" "${TMP_DIR}/valid_exp.cbin" "${TMP_DIR}/exp_search.tsv" 10 25 -t 2 --idmap "${TMP_DIR}/valid_exp.idmap"
sha_eq "${TMP_DIR}/bad_search.tsv" "${TMP_DIR}/exp_search.tsv" "Skipped-record DB (.cbin + .idmap) vs Clean DB search TSV"

if "$ENC_BIN" "$MODEL" --foldseek-db "${TMP_DIR}/fs_unsorted" "${TMP_DIR}/u.cbin" 2 -t 1 2>"${TMP_DIR}/unsorted.err"; then
    echo "[FAIL] Unsorted .index should have been rejected!" >&2
    exit 1
fi
grep -qi "monotonically" "${TMP_DIR}/unsorted.err"
echo "  [PASS] Unsorted .index rejected cleanly: $(head -n 1 "${TMP_DIR}/unsorted.err")"

if "$ENC_BIN" "$MODEL" --foldseek-db "${TMP_DIR}/fs_comp31" "${TMP_DIR}/c31.cbin" 2 -t 1 2>"${TMP_DIR}/comp31.err"; then
    echo "[FAIL] Compressed .dbtype (bit 31) should have been rejected!" >&2
    exit 1
fi
grep -qi "decompressdb" "${TMP_DIR}/comp31.err"
echo "  [PASS] Compressed .dbtype (bit 31) rejected cleanly: $(head -n 1 "${TMP_DIR}/comp31.err")"

if "$ENC_BIN" "$MODEL" --foldseek-db "${TMP_DIR}/fs_comp16" "${TMP_DIR}/c16.cbin" 2 -t 1 2>"${TMP_DIR}/comp16.err"; then
    echo "[FAIL] Compressed .dbtype (bit 16) should have been rejected!" >&2
    exit 1
fi
grep -qi "decompressdb" "${TMP_DIR}/comp16.err"
echo "  [PASS] Compressed .dbtype (bit 16) rejected cleanly: $(head -n 1 "${TMP_DIR}/comp16.err")"

# ------------------------------------------------------------------
# Test 4: >4 GB Sparse-File 64-bit Offset Boundary Test (logical > 5.0 GB)
# ------------------------------------------------------------------
echo ""
echo "=== [Test 4] >4 GB Sparse-File 64-bit Offset Boundary Test (>5.0 GB logical, records >4.5 GB) ==="
LOGICAL_BYTES="$(stat -c %s "${TMP_DIR}/fs_sparse5g")"
DISK_KB="$(du -sk "${TMP_DIR}/fs_sparse5g" "${TMP_DIR}/fs_sparse5g_ss" "${TMP_DIR}/fs_sparse5g_h" | awk '{s+=$1} END{print s}')"
echo "  Sparse DB logical size: ${LOGICAL_BYTES} bytes (>5.0 GB); actual disk usage: ${DISK_KB} KB"
if [[ "$LOGICAL_BYTES" -le 5000000000 ]]; then
    echo "[FAIL] Sparse file logical size <= 5 GB!" >&2
    exit 1
fi

"$ENC_BIN" "$MODEL" --foldseek-db "${TMP_DIR}/fs_sparse5g" "${TMP_DIR}/sparse_db.cbin" 2 -t 4 --idmap "${TMP_DIR}/sparse_db.idmap" 2>/dev/null
"$ENC_BIN" "$MODEL" "${TMP_DIR}/sparse_expected_aa.fa" "${TMP_DIR}/sparse_expected_3di.fa" "${TMP_DIR}/sparse_ref.cbin" 2 -t 1 --idmap "${TMP_DIR}/sparse_ref.idmap" 2>/dev/null
sha_eq "${TMP_DIR}/sparse_db.cbin"  "${TMP_DIR}/sparse_ref.cbin"  ">5GB sparse Foldseek DB vs FASTA (.cbin)"
sha_eq "${TMP_DIR}/sparse_db.idmap" "${TMP_DIR}/sparse_ref.idmap" ">5GB sparse Foldseek DB vs FASTA (.idmap)"

"$ENC_BIN" "$MODEL" "${TMP_DIR}/sparse_queries_aa.fa" "${TMP_DIR}/sparse_queries_3di.fa" "${TMP_DIR}/sparse_q4.cbin" 4 -t 1 2>/dev/null
"$SRC_BIN" "${TMP_DIR}/sparse_q4.cbin" "${TMP_DIR}/sparse_db.cbin" "${TMP_DIR}/sparse_hits_def.tsv" 5 15 -t 2 --idmap "${TMP_DIR}/sparse_db.idmap"
"$SRC_BIN" "${TMP_DIR}/sparse_q4.cbin" "${TMP_DIR}/sparse_db.cbin" "${TMP_DIR}/sparse_hits_lm.tsv"  5 15 -t 2 --low-mem --idmap "${TMP_DIR}/sparse_db.idmap"
sha_eq "${TMP_DIR}/sparse_hits_def.tsv" "${TMP_DIR}/sparse_hits_lm.tsv" ">4.5GB offset retrieval default vs --low-mem"

python3 - "${TMP_DIR}/sparse_hits_def.tsv" "${TMP_DIR}/sparse_queries_aa.fa" <<'PYEOF'
import sys
expected = []
with open(sys.argv[2]) as f:
    for line in f:
        if line.startswith(">"):
            expected.append(line[1:].split()[0])
top1 = {}
with open(sys.argv[1]) as f:
    for line in f:
        q, t, sc = line.strip().split("\t")
        if q not in top1:
            top1[q] = (t, int(sc))
assert len(expected) == 10
for acc in expected:
    q31 = acc[:31]
    assert q31 in top1, f"Missing query {q31} in output"
    hit_acc, sc = top1[q31]
    assert hit_acc == acc, f"Rank-1 mismatch for >4.5GB target: expected {acc}, got {hit_acc}"
    assert sc > 0, f"Unexpected non-positive self score {sc}"
print(f"  [PASS] All 10/10 targets placed past 4.5 GB & 5.0 GB hit Rank-1 exact full accession (e.g. {expected[0]} -> score={top1[expected[0][:31]][1]})")
PYEOF

# ------------------------------------------------------------------
# Test 5: ASan + UBSan Multi-Threaded Encode & Search Verification
# ------------------------------------------------------------------
echo ""
echo "=== [Test 5] ASan + UBSan Multi-Threaded Build & Search (0 errors required) ==="
export ASAN_OPTIONS="detect_leaks=1:halt_on_error=1"
export UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1"

"$ENC_ASAN" "$MODEL" --foldseek-db "${TMP_DIR}/fs_sharded" "${TMP_DIR}/asan_db.cbin" 2 "${TMP_DIR}/anc_4b.cbin" -t 4 --idmap "${TMP_DIR}/asan_db.idmap" --batch 29 2>/dev/null
"$ENC_ASAN" "$MODEL" --foldseek-db "${TMP_DIR}/fs_bad" "${TMP_DIR}/asan_bad.cbin" 2 -t 4 --idmap "${TMP_DIR}/asan_bad.idmap" --batch 13 2>/dev/null
"$SRC_ASAN" "${TMP_DIR}/anc_4b.cbin" "${TMP_DIR}/asan_db.cbin" "${TMP_DIR}/asan_s1.tsv" 20 40 -t 4 --idmap "${TMP_DIR}/asan_db.idmap"
"$SRC_ASAN" "${TMP_DIR}/anc_4b.cbin" "${TMP_DIR}/asan_db.cbin" "${TMP_DIR}/asan_s2.tsv" 20 40 -t 4 --low-mem --idmap "${TMP_DIR}/asan_db.idmap"
"$SRC_ASAN" "${TMP_DIR}/anc_4b.cbin" "${TMP_DIR}/asan_db.cbin" "${TMP_DIR}/asan_s3.tsv" 20 0  -t 4
sha_eq "${TMP_DIR}/asan_s1.tsv" "${TMP_DIR}/asan_s2.tsv" "ASan+UBSan default vs --low-mem TSV"
echo "  [PASS] ASan + UBSan multi-threaded build (sharded + skip-bad) & search (default + --low-mem + C=0): 0 errors, 0 leaks"

echo ""
echo "================================================================"
echo " [ALL SCALE TESTS PASSED]"
echo "================================================================"
