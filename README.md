# ByteFold

**Pure-CPU, Zero-Multiplication, Ultra-Low-Bit (`64 B / 128 B`) Multi-View Protein Remote Homology & Structure Stage-1 Prefiltering**

ByteFold is an unsupervised, pure-C99 bit-serial structural prefiltering engine designed for million-scale protein databases (such as SCOPe40 and AlphaFold DB). By combining three-view positive-semidefinite (PSD) substitution-lag kernels over amino acid (AA) and Foldseek `3Di` structural alphabets with frozen unsupervised SVD projection, $O(N)$ Anchor-CSLS `int32_t` hubness calibration, asymmetric `4×2` bit-plane quantization, and a **zero-extra-byte split-plane MSB Cascade (`1×1 → 4×2`)**, ByteFold executes exact integer bit-serial retrieval using strictly `XOR`, `POPCNT`, bit-shift, and integer addition/subtraction—with **zero `malloc`, zero floating-point arithmetic, and zero multiply instructions** inside its $O(N)$ search hot loops.

---

## Highlights (Frozen Benchmarks)

| Benchmark | ByteFold (`128 B 4×2`, single-core CPU) | Baseline Comparison |
| :--- | :--- | :--- |
| **SCOPe40 Stage-1 (11,211 domains)** | Remote SF R@500 = **0.7656**, 6.00 MB RSS, 8.91 s search (23.37 s incl. C99 encoding) | Foldseek `mode1`: 0.6984 (**+6.72 pp**), 63.84 MB, 188.08 s<br>ESM-2 650M FP16 (2,560 B): 0.4192 (**+34.64 pp**), 217.0 MB |
| **SCOPe40 End-to-End (`→ structurealign`)** | Remote SF `Sens@1stFP` = **0.5453**, Rare SF = **0.6743**, Total wall = **878.9 s** (892.0 s incl. C99 enc.) | Foldseek `mode1 → S2`: 0.5221 (**+2.32 pp**), 1,089.3 s<br>Foldseek `mode0 → S2`: 0.5183 (**+2.70 pp**), 1,320.3 s |
| **50/50 Unseen-Fold Inductive (597 unseen Folds)** | Remote SF R@500 = **0.8335** (`-2.39 pp` vs full-fit) | Foldseek `mode1` (same 5,378-domain split): 0.7221 (**+11.14 pp**) |
| **Multi-Domain Real PDB Chains (1,595 chains, avg. 411.5 aa)** | `mw_W160_max6`: Remote SF R@500 = **0.8762**, Fold R@500 = **0.7840**, 0.49 s, 3.00 MB RSS | Foldseek `mode1`: SF 0.8810, Fold 0.7543 (**+2.97 pp**), 6.10 s (**12.4× faster**), 34.77 MB (**11.6× less RAM**) |
| **1,000,176 Real AlphaFold Proteins (1,000 queries, 1-core)** | MSB Cascade (`C=20k`, 0 extra bytes): **18.12 s** (18.12 ms/q; 20.48 ms/q incl. enc.), **160.1 MB** RSS, SF R@500 = **0.2251**, `Sens@1stFP` = **0.1588** | Foldseek `mode1`: 3,081.8 s (**170× faster**, **150× incl. enc.**), 433.8 MB, SF R@500 = 0.1781 (**+26.4% rel.**), `1stFP` = 0.1584<br>Foldseek `mode0`: 1,156.3 s (**63.8× faster**), **2,900.0 MB** (**18.1× less RAM**) |
| **1,000 ByteFold-Unique 1M AFDB Hits (Exact TM-align)** | **`maxTM ≥ 0.5`: 70.9%** (median 0.6956), `qTM ≥ 0.5`: **67.8%**, `maxTM ≥ 0.4`: **81.9%** | Verified via `foldseek tmalign -a 1 --tmalign-fast 0` across 50 uniform queries × Top-20 unique hits |

---

## Quick Start (Build, Differential Tests & ISA Audit)

### Target Platform & Prerequisites
- **Target platform**: **Linux x86_64 with GCC (`POPCNT`/`AVX2`)**
- Tools: `gcc` (C99; optional OpenMP via `OPENMP=1`), `objdump` (`binutils`), and `python3` (`numpy`, plus `pycairo` for regenerating figures).

### Arithmetic & Complexity Boundary
- **Frontend projection encoders (`bytefold_encode_query`, `bytefold_encode_db`, linked with `-lm`)**: perform $O(1)/O(L)$ per-protein FP32 lag-kernel projection and bit-plane packing into the `.cbin` binary format (`128 B` split bit-planes + `4 B` `int32_t db_bias` + `32 B` ASCII ID = `164 B/protein`).
- **Database retrieval hot loops (`bytefold_search`, `bytefold_mw_search`, `bytefold_cascade_search`)**: all 9 $O(N)$ scoring and candidate-maintenance functions audited by `scripts/audit_isa.sh` strictly satisfy **zero multiply instructions (`mul`/`imul`/`fmul`/`vfmadd`), zero floating-point operations, and zero heap allocation (`malloc`)**.

### 1. Build all C99 binaries (zero-warning `-Wall -Wextra -Werror`)
```bash
make clean && make all
```
To build `bytefold_encode_db` without OpenMP (single-threaded fallback):
```bash
make clean && make all OPENMP=0
```

### 2. Run all 900,000 ASan + UBSan differential tests and frozen evaluator unit tests
```bash
make test
```
This compiles and runs:
- `test_biobit_diff`: 500,000 randomized & boundary tests (`1×1`, `2×2`, `4×2`, general bit-serial vs. 20-line naive scalar reference)
- `test_biobit_mw_diff`: 200,000 multi-window max-pool differential tests
- `test_biobit_cascade_diff`: 200,000 split-plane MSB Cascade (`1×1 → 4×2`) equivalence tests
- `eval_prefilter.py --run-tests`: frozen SCOPe40 benchmark evaluator unit tests

### 3. Verify zero-multiplication hot-loop ISA compliance (`objdump -d`)
```bash
make audit
```
Runs `scripts/audit_isa.sh` across all 9 hot-loop scoring and retrieval symbols in `bin/bytefold_search`, `bin/bytefold_mw_search`, and `bin/bytefold_cascade_search`, verifying **0** integer/floating-point multiply or FMA instructions.

### 4. Regenerate all publication figures from frozen CSVs
```bash
make figures
```
Reads exclusively from `results/*.csv` (fingerprinted in `results/FINAL_EXPERIMENT_LEDGER.md`) and writes both vector `.pdf` and 300 DPI `.png` figures to `figures/`.

---

## Repository Structure

```text
.
├── Makefile                      # Build (OPENMP?=1), ASan+UBSan tests, ISA audit, figures
├── LICENSE                       # MIT License (Copyright (c) 2026 Jie Liu)
├── CITATION.cff                  # Citation metadata (GitHub / Zenodo)
├── src/
│   ├── biobit_core.h             # Scalar reference + zero-multiply bit-serial kernels (1x1/2x2/4x2)
│   ├── biobit_search.c           # -> bin/bytefold_search (batch & streaming fixed-heap engine)
│   ├── biobit_mw_search.c        # -> bin/bytefold_mw_search (multi-scale sliding-window engine)
│   ├── biobit_cascade_search.c   # -> bin/bytefold_cascade_search (zero-extra-byte MSB Cascade)
│   ├── biobit_encode_query.c     # -> bin/bytefold_encode_query (1.17 ms/q online query encoder)
│   └── biobit_encode_db.c        # -> bin/bytefold_encode_db (streaming DB & Anchor-CSLS builder)
├── tests/
│   ├── test_biobit_diff.c        # 500k ASan+UBSan differential tests
│   ├── test_biobit_mw_diff.c     # 200k multi-window differential tests
│   └── test_biobit_cascade_diff.c# 200k MSB Cascade differential tests
├── scripts/
│   ├── audit_isa.sh              # objdump -d zero-multiply disassembly verifier
│   ├── eval_prefilter.py         # Frozen SCOPe40 / Foldseek homology benchmark evaluator
│   ├── build_features.py         # Unsupervised 3-view PSD lag-kernel & SVD pipeline
│   ├── make_figures.py           # Vector PDF + 300 DPI PNG generator (strict CSV source)
│   ├── setup_scope40.sh          # SCOPe40 dataset preparation script
│   ├── run_baseline_foldseek.sh  # Foldseek mode0/mode1 baseline runner
│   ├── run_phase3.py             # Iterative v0-v3 ablation & bit-width inflection runner
│   ├── run_phase4.py             # Anchor-CSLS, 50/50 inductive, view ablation & E2E relay
│   ├── run_phase5.py             # Timing ledger, multi-window SCOPe40 & 1,595 PDB chain benchmark
│   ├── run_phase6.py             # 1M AlphaFold scaling, MSB Cascade & unique-hit TM-align runner
│   └── bench_esm2_baseline.py    # ESM-2 650M FP16 vs ByteFold 128B 4x2 benchmark
└── results/
    ├── FINAL_EXPERIMENT_LEDGER.md# Frozen sha256 manifest & result mapping
    └── *.csv                     # All frozen experimental result tables
```

---

## License & Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for BibTeX/CFF citation details.

## Contact

- **Author**: Jie Liu
- **Email**: jie.liu.research@gmail.com
- **ORCID**: https://orcid.org/0009-0003-1386-8036
- **Repository**: https://github.com/offbybit/bytefold
