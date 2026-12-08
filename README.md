# ByteFold (v1.4.0)

**Memory-bounded zero-multiplication bit-serial retrieval across hundred-million-scale scientific archives**

ByteFold is a pure-C99, zero-training, memory-bounded retrieval framework for arbitrary $L_2$-normalized scientific vectors on $\mathbb{S}^{D-1}$. By combining Haar-orthogonal rotation, split two-bit planar storage (`128 B` bit-planes + `4 B` offline Anchor-CSLS hubness bias + `32 B` ID = `164.0 B/record` at $D=512$ in `.cbin v2`), asymmetric $4\times 2$-bit bit-serial scoring, and a zero-extra-byte MSB Hamming cascade, ByteFold executes online search strictly using `XOR`, `POPCNT`/`VPOPCNT`, bit-shift, and integer add/sub instructions—disassembly-verified across all 9 compiled online search symbols with **`MUL=0`, `FP=0`, `DIV=0`, and zero `malloc`**.

---

## Key Verified Benchmarks (`v1.4.0`)

| Benchmark | ByteFold (`unmodified C99 binary`) | Baseline Comparison |
| :--- | :--- | :--- |
| **Full AFDB (241.1M structures, swap-free 8 GiB cgroup)** | **7.94 GiB peak RSS**, 24.7 min cold E2E (`rc=0`, all 12 subprocesses; 36.82 GiB `.cbin v2`), **3.05 G-prot/s** warm (`11.6×` strong scaling) | Foldseek default / `--split-memory-limit 128G/64G`: **TIMEOUT** @ 1,800 s; Foldseek combined low-mem: **159.7 GiB RSS** |
| **AFDB50 (66.7M structures, $q=100$)** | Stage-1: **4.72 s / 18.0 GiB**; warm S1+S2: **18.03 s** (**58.3×** vs Foldseek `-s 9.5` search; 139.5 GiB S2); **91.9%/93.5% Glob0.5 Hit@500** (vs 9.7%/10.2% pooled local R@500) | Foldseek `-s 9.5`: 1,051.36 s / 231.5 GiB; combined low-mem: 278.21 s / 37.1 GiB (41.1% Glob0.7 vs ByteFold 49.4%/51.3%) |
| **Real 590,183 Swiss-Prot 512-d ANN (16T)** | `4×2+CSLS` (132 B, **93.1–111.4 MiB RSS**, 0 s train): **82.71% Glob0.5**, **88.29% Glob0.7**, **51.26% Loc** | Beats trained FAISS `PQ128x8` (**+4.31 pp** Glob0.5, $P<10^{-4}$), `IVFPQFastScan` (**+4.57 pp**), `RaBitQ` 1-bit (**+2.03 pp**), uncompressed `FlatIP` (**+1.11 pp**), and Foldseek `-s 5.5` on Global (**+4.15 pp**, 24× less RAM, 89× faster) |
| **572,619 Swiss-Prot ESM-2 650M (1,280-d)** | `1280-d C=40k+CSLS` (324 B, **15.8× smaller**, 0 s train): **68.08% Glob0.5 / 45.63% LocAll** (**99.5%** of `FP32+CSLS`) | `FP32+CSLS` (5,124 B): 68.39% / 45.88%; beats `SQ4`, `PQ320x8`, `IVFPQFastScan`, `RaBitQ` 1-bit |
| **5,000,000 Real PubMed Abstracts (`BAAI/bge-m3`, 1,024-d)** | `C=40k --low-mem` (256 B, 0.00 s train): **1.343 GiB standalone OS Peak RSS** (**14.2× below 19.07 GiB FP32**), **100.0% R10@100**, **0.00 pp** cascade loss (`83.44%` R@10, `0.8737` MRR@10) | `BinaryFlat` 1-bit collapses −19.0 pp (`64.44%`); `RaBitQ` 1-bit `74.78%`; trained `PQ512x4` `85.62%` (8.5 s) & `IVFPQ` 0.315 s (`94.78%` R10@100) |
| **590K Multi-Domain TED v5 Boundary Diagnosis** | TED v5 (1,118,226 domains, 95.47% cov.): `Q-OracleTED 4×2` **54.15%** vs exact `FP32+CSLS` **54.64%** (`0.49 pp` quant. gap) | Isolates order-agnostic bag-of-domains geometry vs Foldseek `-s 5.5` (`62.61%`) |
| **241.1M Dark-Proteome Screening (1,666 queries)** | **127.91 s (2.1 min)** full-archive scan → 1,399 twilight-zone pairs across 164 dark proteins (incl. 5 241.1M-only queries) | Atomic auditing nominates `O83763`, `O67900`, `Q09245` and flags inactive pseudo-nuclease `P29581` |

---

## Quick Start (Build, Tests, Strict ISA Audit & Docker)

### Prerequisites
- Linux `x86_64` with `gcc >= 11` (`-std=c99 -mpopcnt`), GNU `objdump` (`binutils`), `make`, and `python3` (`numpy` for `make test_scale`).

### 1. Build, Differential/Oracle Tests & Strict ISA Audit (`< 20 s`)
```bash
make clean && make all && make test && make audit
```
- **`make test`**: Runs 900,000 ASan+UBSan differential test cases (`test_biobit_diff`, `test_biobit_mw_diff`, `test_biobit_cascade_diff`), compiled-binary exact scalar oracle tests (`tests/test_binary_e2e_oracle.py`: linear `C=0` + tied MSB cascade `C=40`, default & `--low-mem`), and frozen evaluator unit tests.
- **`make audit`**: Runs self-tested `scripts/audit_isa.sh` across all 9 online search symbols and compiler clones, verifying **`MUL=0, FP=0, DIV=0, CALL_ALLOWLIST=OK`**.

### 2. Full Scale, `>5 GB` 64-bit Offset & Multi-Threaded ASan/UBSan Suite
```bash
make test_scale
```
Verifies FASTA vs. 11-shard Foldseek DB SHA-256 parity, `-t 1` vs. `-t 8` determinism, `--low-mem` tie-order parity, malformed/compressed DB rejection, `>5.0 GB` sparse 64-bit offsets, and zero-error/zero-leak multi-threaded ASan+UBSan encoding & search.

### 3. Reproducible Docker Capsule
```bash
docker build -t bytefold:v1.4.0 .
```

---

## Repository Structure
- `src/` — Pure-C99 encoders (`biobit_encode_db.c`, `biobit_encode_query.c`, `foldseek_db.c`), search engines (`biobit_cascade_search.c`, `biobit_search.c`, `biobit_mw_search.c`), single-source-of-truth bit-serial kernel header (`biobit_core.h`), and 64-bit `.cbin v2` format spec (`bytefold_format.h`).
- `tests/` — 900,000-case ASan/UBSan differential tests and compiled-binary exact scalar oracle.
- `scripts/` — Strict ISA audit (`audit_isa.sh`), scale verification (`test_scale.sh`), benchmarking pipelines, figure/table generators (`make_fig*.py`, `make_supp_tables_v14_multimodal.py`, `export_source_data.py`), and manuscript audit (`audit_manuscript.py`).
- `results/` — Verified local, cloud, ANN, cross-modal (590K Swiss-Prot, 572K ESM-2 650M, 5M PubMed, TED v5, BeIR, MoleculeNet), and checksummed supplementary archives.
- `paper/` — *Nature Computational Science* manuscript (`main.tex`/`main.pdf`), Supplementary Information (`supplementary.tex`/`supplementary.pdf`, Supplementary Note 1 + Tables 1–13), `cover_letter.tex`, `source_data/`, and `NCS_REPORTING_SUMMARY_FILLED.md`.

## License & Citation
Released under the **MIT License** (`LICENSE`). See `CITATION.cff` for citation metadata.
