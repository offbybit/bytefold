# *Nature Computational Science* — Filled Reporting Summary & Software Checklist (ByteFold v1.4)

> **Ready for portal copy-paste & PDF completion** (aligned 100% with `paper/main.pdf`, `paper/supplementary.pdf`, `paper/source_data/`, and `CITATION.cff`, updated **2026-12-08**).

## 1. Header Metadata
- **Corresponding author:** Jie Liu (`lingbulingtu@gmail.com`, ORCID: `0009-0003-1386-8036`)
- **Affiliation:** Independent Researcher, Shanghai, China
- **Last updated:** 2026-12-08
- **Manuscript title:** Memory-bounded zero-multiplication bit-serial retrieval across hundred-million-scale scientific archives
- **Submission track:** *Nature Computational Science* — Subscription / Hybrid (`$0` APC)

## 2. Statistics & Sample Sizes
- **Exact sample sizes ($n$):** **Confirmed**
  - **SCOPe40 2.01:** $N=11{,}211$ domains; 8,636 remote superfamily queries; 80/20 Superfamily-isolated split (1,568 train [9,029 domains] vs. 392 held-out test superfamilies [2,182 domains, 1,734 queries]).
  - **AFDB50 (Oct 2025):** $N=66{,}725{,}340$ proteins ($N_q=100$ Pareto/sensitivity: $n=83$ local $\mathrm{alnTM}\ge 0.50$, $n=62$ global $\mathrm{TM}\ge 0.50$, $n=47$ global $\mathrm{TM}\ge 0.70$; $N_q=1{,}000$ warm throughput & hubness).
  - **Full AFDB (Oct 2025):** $N=241{,}070{,}489$ proteins ($N_q=10$ Foldseek memory-wall probes; $N_q=20$ swap-free 8G/16G cgroup E2E; $N_q=1{,}000$ warm throughput & hubness; 1,666 curated dark-proteome queries).
  - **Real 590K Swiss-Prot ANN & TED v5 Multi-Domain Diagnosis:** $N=590{,}183$ reviewed Swiss-Prot chains ($N_q=100$, 10,000 paired bootstrap resamples for 95% CIs & two-sided $P$-values); TED v5 catalog of 1,118,226 structural domains (95.47% coverage + 4.53% whole-chain fallback; 0 test-query overlap in `TED.benc`).
  - **572K Swiss-Prot ESM-2 650M (1,280-d):** $N=572{,}619$ proteins ($N_q=100$ matched against exact Foldseek `-s 9.5` Swiss-Prot truth: 46,890 local, 32,943 global $\ge 0.50$, 28,101 global $\ge 0.70$, 13,947 local-only pairs).
  - **5M Real PubMed Abstracts (`BAAI/bge-m3`, 1,024-d):** $N=5{,}000{,}000$ abstracts (years 1794–2026), $N_q=500$ held-out queries evaluated against exact FP32 cosine.
  - **Additional Benchmarks:** 1,000,000-ID (999,994 encoded) AFDB50 multi-domain quantization subset; synthetic 1,000,000-vector 512-d Gaussian-clustered ANN benchmark ($N_q=100$); 1,595 multi-domain RCSB PDB chains; `BeIR/NFCorpus` (3,633 abstracts, 323 queries); `BeIR/SciFact` (5,183 abstracts, 300 queries); `MoleculeNet/HIV` (41,127 molecules, 1,443 active queries).
- **Replication & Uncertainty:** **Confirmed**
  - Unified cross-scale SCOPe40 $q=100$ cloud timings repeated $n=3$ (mean $\pm$ s.d.); local laptop latency sweeps repeated $n=5$ (median); 590K Swiss-Prot ANN deltas evaluated via 10,000 paired query-level bootstrap resamples (95% CIs & two-sided $P$-values); 900,000 ASan+UBSan differential test cases + compiled-binary exact scalar oracle (`C=0` and tied `C=40`, default and `--low-mem`).

## 3. Software and Code
- **Repository & License:** MIT License at `https://github.com/offbybit/bytefold` and Zenodo (`https://doi.org/10.5281/zenodo.24964346`).
- **One-Command Reproducibility:** `make all && make test && make audit` (and standalone `Dockerfile`) compiles all C99 engines with `gcc 13.3.0 -std=c99 -O3 -Wall -Wextra -Wconversion -Wsign-conversion -Werror`, executes 900,000 ASan+UBSan + compiled-binary oracle tests, and runs self-tested `objdump -d` ISA verification confirming `MUL=0, FP=0, DIV=0, CALL_ALLOWLIST=OK` across all 9 online search symbols and compiler clones in `< 20 s`.
- **Third-Party Versions:** Foldseek commit `13c1b673fe77be2c7a7c26c317318ba1eb762962`, GCC `13.3.0`, Python `3.12`, FAISS `1.9.0`, `hnswlib`, NumPy, SciPy, scikit-learn, PyTorch `2.5.1`, Transformers `4.57.6`, Matplotlib, open-source PyMOL `2.5`.

## 4. Data Availability & Exclusions
- **Zero restricted / human-subjects / clinical data.** All public sources listed in `main.tex` Data Availability (`AlphaFold DB`, `SCOPe 2.01`, `UniProt/Swiss-Prot`, `RCSB PDB`, `TED v5`, `BEIR`, `MoleculeNet`, Hugging Face `BAAI/bge-small-en-v1.5`, `BAAI/bge-m3`, `facebook/esm2_t33_650M_UR50D`, `pitagoras-alves/swissprot_protein_embeddings-esm2`, `aaekay/pubmed-embeddings`).
- **Source Data:** Exported for all 5 main figures in `paper/source_data/Source_Data_Fig{1..5}*`.
- **Pre-Specified Data Exclusions:**
  1. Non-self filtering (`query != target`) in all retrieval benchmarks.
  2. On 572K `ESM-2 650M`, **3,884 upstream parquet rows (0.68%)** containing non-finite values were sanitized to zero prior to L2 normalization identically across all compared methods.
  3. On Stage 5.4 (1M AFDB50), 999,994 of 1,000,000 sampled IDs were encoded after `createsubdb` (all 60,054/60,054 reference targets retained).
  4. On 241.1M dark-proteome screening, 1,666 of 2,000 curated Swiss-Prot uncharacterized accessions matched entries in full AFDB.

## 5. Hardware Disclosure
- **Cloud Server:** Alibaba Cloud `ecs.r9i.16xlarge` (Intel Xeon 6982P-C, 32 physical cores / 64 vCPUs, 495 GiB RAM, 2 TiB ext4 NVMe sustaining 189.2–189.8 MiB/s cold sequential read, Ubuntu 24.04 / Linux 6.8.0).
- **Local Workstation:** AMD Ryzen 7 PRO 5850U (8 physical cores / 16 threads, AVX2+POPCNT, 30 GiB RAM, Linux).
- **Cross-Modal Cloud CPU/GPU:** Google Colab Pro+ Intel Xeon (12 vCPUs, 51 GiB RAM) for 572K ESM-2 & 5M PubMed benchmarks; NVIDIA Tesla T4 (15,360 MiB VRAM) for SCOPe40 ESM-2 encoding.
