# `biobit/exp01_3di` 最终冻结实验总账（FINAL EXPERIMENT LEDGER）

- **封版时间**：2026-12-03
- **项目定位**：Pure-CPU, Zero-Multiplication, Ultra-Low-Bit (`64B / 128B`) Multi-View Protein Remote Homology & Structure Stage-1 Prefiltering
- **核心硬件口径**：
  - 主体 CPU 实验（Phase 1–6）：Google Colab 纯 CPU 实例（`Intel(R) Xeon(R) CPU @ 2.20GHz`，`avx2` + `popcnt`，`gcc 13.3.0`，12 GiB RAM，单核 `--threads 1`）
  - 神经基线对照（ESM-2 650M）：临时 Google Colab `Tesla T4`（15,360 MiB VRAM，PyTorch 2.14.1+cu130，Transformers 5.22.1；跑完已立即销毁释放）
- **核心合规红线**：全流程 100% 无监督（零标签泄漏）；全部 C99 检索引擎零警告编译（`-O3 -march=native -mpopcnt -std=c99 -Wall -Wextra -Werror`）；累计 **900,000 次** ASan+UBSan 随机与边界差分测试逐位等价；全部热循环符号经 `objdump -d` 审计确认 **0 条乘法 / 浮点乘法指令**。

---

## 一、论文主表与消融表 → 精确原始数据文件映射

| 论文图表编号 / 内容 | 精确数据来源文件 | 关键锚点数字摘要 |
| :--- | :--- | :--- |
| **Table 1（SCOPe40 11,211 端到端 & Stage-1 主表）** | `baseline_foldseek.csv`<br>`phase3_ablation.csv`<br>`phase4_audits.csv`<br>`phase5_missing_baselines.csv`<br>`phase5_timing_ledger.csv`<br>`phase6_esm2_baseline.csv`<br>`streaming_rss_bench.csv` | **Stage-1**：`biobit 128B 4×2 (Anchor M=1024)` Remote SF R@500 = **0.7656**（vs Foldseek `mode1` `0.6984` **+6.72%**、ESM-2 650M FP16 `0.4192` **+34.64%**）；流式 Max RSS = **6.00 MB**（vs `mode1` 63.84 MB、ESM-2 217.0 MB）；单核检索 **8.91s**（含 C99 编码 23.37s，快于 `mode1` 8.0×–21.1×）。<br>**End-to-End（→ `structurealign`）**：`biobit 128B 4×2` 总耗时 **878.86s**（vs `mode1` 1,089.30s、`mode0` 1,320.31s），Remote SF **Sens@1stFP = 0.5453**（+2.32% vs `mode1` / +2.70% vs `mode0`），Rare SF **Sens@1stFP = 0.6743**（+2.71%），Fold R@500 = **0.3934**（+6.52%）。 |
| **Table 2（v0→v1→v2→v3 递进消融 + FP32 上限拆解）** | `phase3_ablation.csv` | 64B 2-bit Remote SF R@500：`v0_aa` `0.1480` → `v0_3di` `0.5975` → `v0_multi` `0.6015` → `v1_psd` `0.6889`（+8.74%）→ `v2_hub` `0.7547`（+6.58%）→ `v3_64B_4x2` **`0.7629`**（仅距 FP32 上限 `0.7703` 差 **-0.74%**）。64B 预算下 `4×2` 非对称全面击败 `1-bit`（0.7149）、`2-bit 对称`（0.7547）与 `4-bit 对称`（0.7596，慢 1.48×）。 |
| **Table 3（ESM-2 650M 稠密 vs 同字节 128B 压测）** | `phase6_esm2_baseline.csv` | ESM-2 650M T4 编码 11,211 条需 **241.47s**（21.54 ms/seq）。FP16（2,560 B）：SF R@500 = `0.4192`（+CSLS `0.4445`），CPU 单核 13.48s / 217.0 MB RSS；压入 `biobit` **128B 4×2 C99**（20× 压缩）：SF R@500 = **`0.4433`**（仅损 **-0.12%**），7.79s / **6.12 MB RSS（省 35.5×）**。 |
| **Table 4（审计 A Anchor-CSLS & 审计 B 50/50 归纳泛化 & 视图消融）** | `phase4_audits.csv`<br>`phase5_missing_baselines.csv` | **Anchor-CSLS ($O(N)$)**：$M=512$ 将偏置耗时降 37×（6.37s→0.17s），`Sens@1stFP` 反向提升 +1.58%（0.1862→0.2020）。<br>**50/50 未见 Fold（597 Fit→597 Test，5,378 条）**：`biobit` 严格归纳 SF R@500 = **`0.8335`**（仅距全量拟合 -2.39%），大幅领先同子集 `foldseek_mode1`（`0.7221`，**+11.14%**）。<br>**视图消融（128B）**：多视图 `0.7666` > 纯 3Di PSD `0.7462`（+2.04%） > 纯 AA PSD `0.2646`。 |
| **Table 5（多尺度滑窗：SCOPe40 截断修复 & 真实多结构域 PDB 链）** | `phase5_mw_scope40.csv`<br>`phase5_multidomain_pdb.csv`<br>`error_attribution_4d.txt`<br>`error_top50_fn.tsv`<br>`error_top50_fp.tsv` | **场景 A（SCOPe40）**：`mw_W128_max4` 将 Phase 4 Top-50 长度失配 FN 恢复率从 4/50 提至 **18/50（4.5×）**。<br>**场景 B（1,000 单域 → 1,595 条真实 RCSB 全长多域链，均值 411.5 aa）**：单全局签名 `0.8080` → **`mw_W160_max6` `0.8762`（+6.82%，距 `mode1` `0.8810` 仅 0.48%，Fold R@500 `0.7840` 反超 +2.97%）**，耗时 0.49s（快 12.4×），RSS 3.00 MB（省 11.6×）。 |
| **Table 6 & Fig. 4（100k → 1,000,176 真实 AlphaFold 扩展律 + 零额外字节 MSB Cascade + 独有命中 TM-score）** | `phase6_scaling_1m.csv`<br>`phase6_recall_1m.csv`<br>`phase6_cascade_scope40.csv`<br>`phase6_afdb_unique_tmscore.csv` | **$N=1,000,176$（1,000 查询，单核）**：`biobit_cas C=20k` 耗时 **18.12s（18.12 ms/q，+2.36 ms 编码）**、Max RSS **160.1 MB**；较 `foldseek_mode1`（3,081.8s / 433.8 MB）**快 170×（含编码 150×）、省 2.7× 内存**；较 `foldseek_mode0`（1,156.3s / **2,900.0 MB**）**快 63.8×、省 18.1× 内存**。Remote SF R@500 = **0.2251**（vs `mode1` `0.1781` **+26.4% 相对增益**），`Sens@1stFP` = **0.1588**（反超 `mode1` `0.1584`）。<br>**1,000 对独有 AFDB 命中精确 TM-align**：**`maxTM ≥ 0.5` 占 70.9%（709/1,000，中位数 0.6956，均值 0.6682）**，`maxTM ≥ 0.4` 占 **81.9%**（`qTM ≥ 0.5` 占 67.8%，`alnTM ≥ 0.5` 占 76.8%）。 |

> **注（诚实标注）**：`phase6_recall_1m.csv` 中 `foldseek_mode0` 在 100k–1M 的 Needle-in-a-Haystack 召回未写入（因 Phase 6 为省磁盘清理了 `mode0` 临时库，且 1M 单点重跑超 20 分钟并在重连时发生临时文件覆盖）；论文中以全量精确可复现的 `foldseek_mode1`（已知在 SCOPe40 上召回严格高于 `mode0` +1.6%–3.3%）作为 100k–1M 召回对照，`foldseek_mode0` 汇报完整的 100k–1M 真实内存墙与耗时扩展曲线。

---

## 二、C99 源文件、ISA 零乘法审计与 ASan 差分测试完整性清单

| 类别 | 文件路径 | 审计 / 验证状态 |
| :--- | :--- | :--- |
| 通用审计脚本 | `common/audit_isa.sh` | 已通过全部 C99 检索引擎反汇编审计 |
| C99 核心头文件 | `exp01_3di/src/biobit_core.h` | 含 20 行朴素标量参考函数 + 零乘法 `1x1/2x2/4x2/general` 内核 |
| C99 检索引擎（单签/流式） | `exp01_3di/src/biobit_search.c` | `-Wall -Wextra -Werror` 0 警告；ISA PASS（`isa_audit.log`、`isa_audit_phase4.log`：6 符号 0 乘法） |
| C99 检索引擎（多尺度滑窗） | `exp01_3di/src/biobit_mw_search.c` | `-Wall -Wextra -Werror` 0 警告；ISA PASS（`isa_audit_phase5_mw.log`：2 符号 0 乘法） |
| C99 检索引擎（零额外字节级联） | `exp01_3di/src/biobit_cascade_search.c` | `-Wall -Wextra -Werror` 0 警告；ISA PASS（`isa_audit_phase6_cascade.log`：773 指令 17 `popcnt` 0 乘法） |
| C99 在线查询编码器 | `exp01_3di/src/biobit_encode_query.c` | `-Wall -Wextra -Werror` 0 警告（1.171 ms/q 单核） |
| C99 1M 批量流式建库编码器 | `exp01_3di/src/biobit_encode_db.c` | `-Wall -Wextra -Werror` 0 警告（1,000,176 条 235.4 MB RSS） |
| ASan+UBSan 差分测试（基础） | `exp01_3di/src/test_biobit_diff.c` | **500,000 / 500,000 PASS**（`diff_test_asan.log`） |
| ASan+UBSan 差分测试（多窗） | `exp01_3di/src/test_biobit_mw_diff.c` | **200,000 / 200,000 PASS**（`diff_test_mw_asan.log`） |
| ASan+UBSan 差分测试（级联） | `exp01_3di/src/test_biobit_cascade_diff.c` | **200,000 / 200,000 PASS**（`diff_test_cascade_asan.log`） |
| 冻结评测器 | `exp01_3di/src/eval_prefilter.py` | 含 3 组单元测试全通过，Phase 1–6 全程未改 |

---

## 三、全部结果 CSV / TSV / 日志 `sha256sum` 校验指纹

```text
c66e34f1148096613bb2827d82ef97d2879ea2f62caf1fa07c7af339815e0c94  exp01_3di/results/baseline_foldseek.csv
47c8fe0d017d54f4c62862dd94a47d660c6cf7b84e55f715d2a95faaec1626ff  exp01_3di/results/phase3_ablation.csv
33af4b5201022c2b21bb63dfcc87e683ca95096963eca2b5feb8aac06b43d436  exp01_3di/results/phase4_audits.csv
5f03b1cba6474af56c7af6c7c785de423738a71ddcc99fd569b54f17dfdc8560  exp01_3di/results/phase5_missing_baselines.csv
3ee8706e5a779e00e7f080f4403842c4b05d169e15d6282206bb44218e9eb1d6  exp01_3di/results/phase5_multidomain_pdb.csv
042c2277828d114acdd786008ab98f57ed59d39232df5d53a92739c0e4557c7c  exp01_3di/results/phase5_mw_scope40.csv
232fab62a26090f9a393b96b49eca5153f462004f3516b8f9c70a4a44bedcdb1  exp01_3di/results/phase5_timing_ledger.csv
7bd65da472b8a7c9532aa8234a5e007f0d0fde6e946c52268475de56b0538a63  exp01_3di/results/phase6_afdb_unique_tmscore.csv
aabd258ba751e86e864ea003e2596752bd6f899ab0b8d944172c248a36531229  exp01_3di/results/phase6_cascade_scope40.csv
3049d66898544463cab4a417952481200464f45e0eb47f210a183dfec4f33b61  exp01_3di/results/phase6_esm2_baseline.csv
c3c0506c498f26c7826d5bab0bd3007ea42b713ad92fae68cfa5a040beb63c73  exp01_3di/results/phase6_recall_1m.csv
ec9cfa29c1fa26850a621f042f9552d040d772138a7d6d7d5ea19c4a7fd9ce8f  exp01_3di/results/phase6_scaling_1m.csv
296dadbc337830edd94c4a5185d3a9986fed9f2f27598e31fbe435217fda28da  exp01_3di/results/streaming_rss_bench.csv
b4a344b8bcbf52b3696aa3057a540e965e9108c01de30857c4daba69003658aa  exp01_3di/results/baseline_foldseek_runs.tsv
0bb8d0dc369aa04c0ce9eb8deaff9ab8841397a3cca20288acec64d462108257  exp01_3di/results/error_top50_fn.tsv
43df2394e7b1d2e77cdcf067a9f2aacde5d6c8c13d15785312c6725b809fe94c  exp01_3di/results/error_top50_fp.tsv
187c306da4311fe163294d96f06b7668b70acfbe43b4ec3e4fd46f1364a59d8c  exp01_3di/results/diff_test_asan.log
972e29d4d4c8c71447ca01568230c3310d5d0ea8e719873cb86098f2a215c731  exp01_3di/results/diff_test_cascade_asan.log
2a231fd857ee2e794c3640a12f0bfc61bdcbfc2441df686126bae95685e4eaa7  exp01_3di/results/diff_test_mw_asan.log
069b947ccb2504bd6770b1127e0779b92164376a2b74b7410e306d9dc593d6d0  exp01_3di/results/isa_audit.log
ded35774594c743f8c44907ecf8a302490704647e799435ec101f4648c4dbe4e  exp01_3di/results/isa_audit_phase4.log
abb6ab53e16c2a8f87e5488b239f07e3bab56d7d979dda40afb0da38abe6741b  exp01_3di/results/isa_audit_phase5_mw.log
0eb3349dd82c19399f816a55a034e2d458481d80fa3de6537f4b806f22015151  exp01_3di/results/isa_audit_phase6_cascade.log
```
