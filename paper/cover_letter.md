**Date:** December 6, 2026  
**To:** The Editors, *Nature Computational Science*  
**Subject:** Submission — *ByteFold: memory-bounded bit-serial retrieval across 241 million protein structures*

Dear Editors,

I am pleased to submit my Article, **"ByteFold: memory-bounded bit-serial retrieval across 241 million protein structures,"** for consideration in *Nature Computational Science*.

Hundred-million-scale scientific retrieval is widely assumed to require either full-index RAM residency or GPU clusters. In structural biology, where deep-learning structure prediction has expanded public archives past 241 million entries, inverted-index engines such as Foldseek require 231.5 GiB of RAM on 66.7M clustered AlphaFold DB (AFDB50) entries and still consume 159.7 GiB on full 241.1M AFDB even with official low-memory flags (`--sort-by-structure-bits 0 --prefilter-mode 1`), whereas neural embeddings demand graphics hardware and multi-kilobyte vectors. Here I introduce **ByteFold**, demonstrating that co-designing representation compression (164 bytes per protein in split two-bit planes), asymmetric bit-serial arithmetic (strictly zero multiplications or floating-point operations in pure C99), planar storage, and bounded-RAM streaming executes full-archive global structural retrieval across 241.1 million structures inside a swap-free hard 8 GiB memory cap.

Four verified hundred-million-scale findings substantiate this advance on the October 2025 AFDB releases (66.7M and 241.1M structures):

1. **True end-to-end 241.1M retrieval inside an 8 GiB swap-free ceiling:** Under kernel-enforced `systemd-run` cgroup v2 caps with swap disabled (`MemorySwapMax=0`), ByteFold executes the full pipeline—Stage-1 `--low-mem` screening, `createsubdb` extraction, and Stage-2 Foldseek `structurealign`—across all 241.1M structures inside **7.94 GiB peak RSS** (`MemoryMax=8G`, zero OOM kills, bit-identical Stage-1 outputs via SHA-256), whereas Foldseek official low-memory modes either time out after climbing to 413.5 GiB live RSS or still require 159.7 GiB.
2. **Zero-multiplication scaling compatible with commodity CPU architectures:** Disassembly (`objdump -d`) verifies zero multiply or FMA instructions across all 9 compiled online search symbols on both AVX-512 and pure-AVX2 builds. ByteFold sustains **3.05 G-proteins s⁻¹** on 1,000-query warm batches (99.3% throughput retention across 3.61× archive growth), accelerates 66.7M warm search-and-align **60.2-fold** over Foldseek `-s 9.5` (58.3-fold versus search alone), **15.4-fold** over combined low-memory mode, and **5.1-fold** over matched-Hit@500 `-s 5.5`, and runs cleanly on 8 pinned logical CPUs (pure AVX2) and laptop CPUs.
3. **Near-lossless retrieval under two-bit quantization and Superfamily-isolated evaluation:** Controlled ablations on SCOPe40 (including an 80/20 Superfamily-isolated split demonstrating generalization to held-out superfamilies) and a 1,000,000-protein multi-domain AFDB subset confirm that 4×2-bit compression loses 0.69–0.81 pp on global/superfamily Recall@500 versus `float32`, while a 4-byte offline Anchor-CSLS bias from 1,024 frozen SCOPe40 anchors cuts conditional in-degree Gini by **44.7%** (66.7M) and **37.0%** (241.1M) and lifts 164-byte retrieval +1.08 to +3.56 pp above raw 2,048-byte `float32` cosine search.
4. **Two-minute full-archive candidate screening with Foldseek and atomic cross-auditing:** Scanning 1,666 uncharacterized Swiss-Prot proteins across 241.1M structures in 2.1 min identifies 1,399 twilight-zone candidate matches across 164 dark proteins—97.0% overlap with Foldseek on 66.7M AFDB50 plus 5 additional dark proteins and 1,150 additional twilight-zone pairs enabled by full-archive (241.1M) coverage beyond AFDB50 representatives—distinguishing putative non-LPS LptC (`O83763`), candidate PilM (`O67900`), and putative FkbM (`Q09245`) from a predicted catalytically inactive PD-(D/E)XK pseudo-nuclease (`P29581`).

Bridging computer architecture, high-dimensional retrieval theory, and structural biology, this manuscript aligns closely with *Nature Computational Science*. I confirm that this work is original, not under consideration elsewhere, and free of competing interests; my MIT-licensed C99 codebase, PyMOL 3D assets, and both cryptographically checksummed benchmark bundles are ready for peer review.

**Suggested neutral reviewer expertise areas** *(names/emails to be confirmed at submission)*: (1) scalable protein structure search and domain segmentation; (2) hardware-efficient binary quantization and vector search systems; (3) high-dimensional hubness and metric-space indexing; and (4) dark-proteome structural annotation and pseudo-enzyme evolution.

Sincerely,

**Jie Liu** — Independent Researcher, Shanghai, China  
ORCID: [0009-0003-1386-8036](https://orcid.org/0009-0003-1386-8036) | Email: `lingbulingtu@gmail.com` | Code: https://github.com/offbybit/bytefold
