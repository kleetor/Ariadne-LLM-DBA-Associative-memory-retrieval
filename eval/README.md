# 评测复现说明

本目录是论文 **Purpose-Driven Associative Retrieval: Building a User-Modeling Context from a
Memory Graph**（最新归档 v0.5.8，2027-01-01；上一版归档 v0.5.7，2026-12-25）的评测代码与归档产物。论文把评测对象定义为“系统喂给下游
模型的结构化记忆上下文块”，主指标是三个 LLM judge 的同题并排四维 1–5 分，检索侧指标只作机制诊断。

> 最新归档：v0.5.8（2027-01-01）：预印本 DOI [10.5281/zenodo.25869450](https://doi.org/10.5281/zenodo.25869450)
> （concept DOI [10.5281/zenodo.24372784](https://doi.org/10.5281/zenodo.24372784)）；
> 本仓库代码/数据 DOI [10.5281/zenodo.25869500](https://doi.org/10.5281/zenodo.25869500)
> （concept DOI [10.5281/zenodo.24372786](https://doi.org/10.5281/zenodo.24372786)）；v0.5.8 为 artifact 补充：
> E16 统计/判分层产物入库，并补等规模 abs τ=.499 第四臂、绝对 τ↔分位点多点映射、逐跳 vs 语料级
> 分位点对照与全 70 题生成稳定性复核（主结论不变）。
> 上一版 v0.5.7（2026-12-25）：预印本 DOI 10.5281/zenodo.25632829、代码/数据 DOI 10.5281/zenodo.25632841。
> 更早 v0.5.6（2026-12-15）：预印本 DOI 10.5281/zenodo.25227976、代码/数据 DOI
> 10.5281/zenodo.25228048。
> 历史版本：v0.5.5 预印本 [10.5281/zenodo.25145607](https://doi.org/10.5281/zenodo.25145607)、
> 仓库 [10.5281/zenodo.25145615](https://doi.org/10.5281/zenodo.25145615)；
> v0.5.4 预印本 [10.5281/zenodo.25127607](https://doi.org/10.5281/zenodo.25127607)、
> 仓库 [10.5281/zenodo.25127631](https://doi.org/10.5281/zenodo.25127631)；
> v0.5.3 预印本 [10.5281/zenodo.24783967](https://doi.org/10.5281/zenodo.24783967)、
> 仓库 [10.5281/zenodo.24783980](https://doi.org/10.5281/zenodo.24783980)；
> v0.5.2 预印本 [10.5281/zenodo.24781087](https://doi.org/10.5281/zenodo.24781087)、
> 仓库 [10.5281/zenodo.24781174](https://doi.org/10.5281/zenodo.24781174)；
> v0.5.1 预印本 [10.5281/zenodo.24373015](https://doi.org/10.5281/zenodo.24373015)、
> 仓库 [10.5281/zenodo.24373025](https://doi.org/10.5281/zenodo.24373025)。
> 中文稿：[PAR-paper-zh.md](../docs/paper/PAR-paper-zh.md)。

## 1. 环境

- Python >= 3.10（见仓库根目录 `pyproject.toml`）
- 核心包安装：`pip install -c constraints.txt -e .`
- 评测额外依赖：`pip install -r eval/requirements.txt`
- 环境变量：复制仓库根目录 `.env.example` 为 `.env`，至少填 `OPENAI_*`（检索侧 LLM）、
  `EMBEDDING_*`（默认 `BAAI/bge-m3`）、`JUDGE_*`（判分模型）。
- 所有命令在**仓库根目录**执行（脚本用 `python -m eval.<name>`，依赖 `dba_pipeline`）。

模型与版本（论文正文一致）：

| 角色 | 模型 |
|---|---|
| 主 judge | `qwen3.8-flash` |
| 交叉 judge | `deepseek-v4-flash`、`gpt-5.6-luna` |
| 默认向量 | `BAAI/bge-m3` |
| 换向量对照（E15c / zh15） | `BAAI/bge-large-zh-v1.5` |

## 2. 数据（`data/dba_eval/`）

| 文件 | 内容 |
|---|---|
| `comprehensive_gold.yaml` | 主图：163 节点 / 237 边，人工构建 |
| `comprehensive_dialogs.yaml` | 26 批对话，覆盖 7 个场景 |
| `comprehensive_queries.yaml` | 76 条第一人称查询：`category`（9 类）、`purposes`、`gold_expected` |
| `intent_queries.yaml` | E5 / E11 的 10 情景 × 3 意图 |
| `e10_L.yaml` / `e10_M.yaml` / `e10_H.yaml` | E10 三规模图（163 / 253 / 343 节点） |
| `e12a_del30.yaml` / `e12a_rewire30.yaml` | E12a 结构扰动图（seed 20261119） |
| `e12b_auto.yaml` | E12b 由 DBA 管线自动构建的同数据图 |
| `abstain_probe_queries.yaml` | 弃权阈值探测 |

`gold_expected` 是“语义期望”，不是严格对齐的 golden set；论文 §5.2 说明了为什么不用
P@K / R@all 作主指标。

## 3. 实验与命令

通用三步：**组装上下文 → judge 判分 → 统计汇总**。

```bash
# 判分（--ctx 指向上下文块 JSON；--model 覆盖 judge 模型做交叉验证）
python -m eval.judge_comprehensive --ctx <ctx.json> --out <judge.json>
# 统计（bootstrap CI + Wilcoxon + κ/ICC/Spearman；同时输出四维分列与阶梯效用 utility）
python -m eval.stats_report --judge <judge1.json> <judge2.json> ... --out <stats.json>
# 逐维报表（E1/E3/E4/E5/E16 的逐维 CI、配对检验、逐维信度）：
python -m eval.dim_report   # -> eval/outputs/dim_report.json
```

> `utility` 使用 `U = 0.40×丰富度 + 0.30×建模度 + 0.20×相关性 + 0.10×易理解性`，仅作
> **快速评判**；结论仍按四维分列，禁止只报 U。

| 实验 | 命令 | 归档产物 |
|---|---|---|
| E1 系统级（Ariadne / Mem0 / Graphiti） | `python -m eval.build_e1_context`（当前链路重建 Ariadne 块，Mem0/Graphiti 沿用归档）→ `judge_comprehensive.py` | `outputs/e1/context_e1_current_v2.json` |
| E2 judge 可靠性 | `python -m eval.cross_model_consistency`；或 `stats_report.py` 直接汇总多 judge | `outputs/e1/stats_e1.json`、`outputs/e3/stats_e3_v2.json` |
| E3 同图隔离（PAR+story / PAR+raw / 向量） | `python -m eval.e3_par_vs_vector`（默认三臂、`--anon-order shuffle`） | `outputs/e3/context_e3_current_20261201.json`（主表批次）、`judge_e3_v2_*.json`、`stats_e3_v2.json` |
| E4 机制消融 | `python -m eval.e4_ablation`（purpose / structure 两批，`full` 为共用锚点） | `outputs/e4/` |
| E5 意图条件 | `python -m eval.e5_intent`；判分 `python -m eval.judge_e5_intent`；阈值扫描 `python -m eval.e5_tau_sweep` | `outputs/e5/` |
| E7 输出稳定性 | `python -m eval.e7_stability --reps 3` | `outputs/e7/` |
| E9 失败类型 | `python -m eval.e9_failure_taxonomy`（LLM 辅助编码，非人工双标） | `outputs/e9/failure_taxonomy.json` |
| E10 分化度与阈值 | `python -m eval.e10_build_graphs` → `python -m eval.e10_probe` | `outputs/e10/` |
| E11 结构化目的（已退役） | `python -m eval.e11_purpose_frame`；过滤对照 `python -m eval.e11_filter_ab` | `outputs/e11/purpose_frame*.json`、`filter_ab_*.json` |
| E12a 结构扰动 | `python -m eval.e12a_perturb` → 在两张扰动图上重跑 E3 + judge → `python -m eval.e12a_report --del ... --rewire ...` | `outputs/e12a/stats.json`、`manifest.json` |
| E12b 自动图 | `python -m eval.e3_par_vs_vector --yaml data/dba_eval/e12b_auto.yaml --vector-cache-key e12b_auto --out eval/outputs/e12b/context_auto_v2.json` → judge → stats | `outputs/e12b/stats_e3_auto_v2.json` |
| E13 pAUC / 分位阈值 | `python -m eval.e13_quantile`（加 `--cache-suffix zh15` 换向量） | `outputs/e13/quantile*.json` |
| E14 AUC 置信区间 | `python -m eval.e14_auc_ci`（pair bootstrap + node bootstrap） | `outputs/e14/auc_ci*.json` |
| E15c 换 embedding | `EMBEDDING_MODEL=BAAI/bge-large-zh-v1.5 python -m eval.e3_par_vs_vector --vector-cache-key comprehensive_zh15 --out eval/outputs/e15c/context_e3_zh15_v2.json` → judge → stats | `outputs/e15c/stats_e3_zh15_v2.json` |
| E16 阈值细网格 / 分位点 mc=1（无 judge 阶段） | `python -m eval.e16_fine_grid`（zh15：`EMBEDDING_MODEL=BAAI/bge-large-zh-v1.5` + `--vector-cache-key comprehensive_zh15`）→ `eval.e16_cross_embedding` → `eval.e16_filtered_analysis` → `eval.e16_percentile_sweep` → `python -m eval.plot_e16_fine`；补充：`python -m eval.e16_quantile_compare`、`python -m eval.e16_tau_pct_mapping` | `outputs/e16_fine/`（统计层/判分层已入库；`context_*.json`、`_query_cache*.pkl`、`grid_node_stats*.json` 仍 gitignored，可由脚本重建） |
| E16 分位点 mc=1 judge 与复核 | `python -m eval.e16_mc1_context` → `judge_comprehensive --relevance` → `stats_report`；等规模 `eval.e16_mc1_equal_size`（补 abs τ=.499：`eval.e16_eqsize_abs` → judge → `stats_report` → `eval.e16_dim_pairs`）；多用户 `eval.e16_multiuser_mc1` → `judge_multiuser`；zh15 加 `--model BAAI/bge-large-zh-v1.5 --vector-cache-key comprehensive_zh15 --cache eval/outputs/e16_fine/_query_cache_zh15.pkl --regen-base`；稳定性 `eval.e16_mc1_stability`（全 70 题：`--reps 3 --gen-n 70 --out eval/outputs/e16_fine/stability_e16_mc1_full.json`） | `outputs/e16_fine/context_e16_mc1*.json`（不入库）、`judge_e16_mc1*.json`、`stats_e16_mc1*.json`、`judge_e16_eqsize4_*.json`、`stats_e16_eqsize4.json`、`multiuser_mc1_report.json`、`stability_e16_mc1.json`、`stability_e16_mc1_full.json` |
| E16 绝对 τ 六臂 judge / 阈值谱 / 总汇 | `python -m eval.e16_abs_fine_context` → `judge_comprehensive --relevance` → `stats_report`；`python -m eval.e16_threshold_spectrum`；`python -m eval.e16_fine_report` | `outputs/e16_fine/context_e16_abs_fine.json`（不入库）、`judge_e16_abs_fine_*.json`、`stats_e16_abs_fine.json`、`e16_threshold_behavior.json/.md`、`e16_fine_equivalence.json`、`e16_fine_summary.json`、`e16_quantile_compare.json/.md`、`e16_tau_pct_mapping.json/.md` |
| 0828 附录 D | `python -m eval.e0828_stress_rall` | `outputs/audit/0828_stress_rall.json` |
| 论文图 1–3 | `python -m eval.make_figures` | `docs/paper/figs/` |

## 4. 归档产物与可重跑范围

本仓库只跟踪**统计层/判分层**产物（`stats_*.json`、`dim_pairs_*.json`、`score_*.json`、`quantile*.json`、`auc_ci*.json`、
`failure_taxonomy.json`、`filter_ab_*.json`，以及 E16 的逐题 judge JSON 与汇总/对照 JSON、MD）。完整上下文块（`context_*.json`，单份 100–600 KB）、
向量缓存（`eval/.cache/`）与逐题大网格（`grid_node_stats*.json`，约 1.7 MB/份）不入库：可由上述命令重跑生成。
自 v0.5.8 起，E16 的 `eval/outputs/e16_fine/` 统计与判分层产物已入库（`e16_fine_summary.json`、
`e16_fine_equivalence.json`、`stats_e16_*.json`、`dim_pairs_e16_*.json`、`judge_e16_*.json`、`judge_multiuser_*.json`、
`e16_threshold_behavior.*`、`percentile_sweep.*`、`cross_embedding.*`、`multiuser_mc1_report.*`、
`stability_e16_mc1*.json`、`e16_quantile_compare.*`、`e16_tau_pct_mapping.*`、`abs_fine_dim_pairs.md` 等），
旧 `eval/outputs/e16/` 的 `stats_e16_tau_2judge.json`、`report_2judge.json` 同步入库。

`outputs/e1`、`outputs/e3` 里的原始 judge 输出保留了逐题打分与 `label_map`（匿名映射），可用于
复核匿名化协议（逐题固定种子打乱，judge 只看“系统A/B/C”）。

E6-lite（人类问卷试评）已搁置：`e6_lite_build.py` 与 `e6_lite_analyze.py` 只保留脚本，没有对应
结果，也不在论文证据链中。

## 5. 复现时的口径注意

- **默认目的过滤阈值 0.30 在主图上不删任何候选**（0/163），等价于未开启；有效工作点在
  0.45–0.55，且以输出规模换精度。E4/E5 的负面结果来自目的种子与加权，不来自过滤。
- **E3 主表批次是 `_v2`**（`context_e3_current_20261201.json` → `judge_e3_v2_*.json` →
  `stats_e3_v2.json`），C−D = 1.045 / 1.086 / 1.239（qwen / deepseek / gpt）。更早的
  `bandfix` 批次（C−D = 1.633）与存档批次（1.296）仅作历史参考，不要与主表绝对值混比。
- **默认 δ=0.10 下峰值带接近全收**：E3 中 `band_ratio` 均值 0.990（67/70 题 =1.0）；E4
  structure 批次的 `no_peak_band`（δ=10）与 `full` 在 68/70 题输出相同，是空对照，不能作为
  “峰值带无贡献”的证据；δ 扫描与解释见论文 6.8 / 7.3。等规模结构对照的统计文件为
  `outputs/e4/stats_e4_structure_equal_size.json`。
- **E12a 的所有比较都用同批原图基线**，不与存档数字混比。
- **E12b 自动图的绝对分不能与人工图跨图比较**，只用于确认机制排序方向不变。
- **E13 分位阈值只对齐跨主体混入率，不对齐输出预算**；pAUC 的局部可分性是零和的。
- **E9 的 92.1% 出自严格服务标准**（要求覆盖全部期望侧面）；放宽标准后为 0%，两种口径都
  在附录中报告。
- 自动图的抽取层数字（节点召回 81.6%、边精确率 10.6%）只用于图来源替换，不作为检索结果。

### 5.1 代码版本与重跑状态（2026-12-02）

`adf02d5`（11/22）改变了**默认检索行为**，而论文归档产物生成于 11/17–11/19：

- 种子：旧代码一半来自 query、一半来自目的向量；新代码**只用 query 向量**。
- 每跳前沿：旧代码默认截到 `seed_k`（5 条）；新代码让过滤后的**全部候选**进入下一跳，
  `expand_k` 仅在显式 >0 时截断。

因此 11/22 之前生成的检索类产物不能与当前 HEAD 直接比较。重跑优先级与状态：

| 优先级 | 实验 | 原因 | 状态 |
|---|---|---|---|
| P0 | E3 选择机制隔离 | 种子/前沿直接定义 PAR 臂 | 已完成（三 judge、四维）：C−D = 1.045 / 1.086 / 1.239 |
| P0 | E4 机制消融 | 目的种子/前沿正是消融对象 | 已完成两批：purpose 的 full≈random>no_purpose；structure 的 no_jump_axis 更长且分更高（长度混淆），no_peak_band≈full |
| P0 | E5 / E11 目的通道 | 目的种子与帧路径均受影响 | E11 已重跑并判为**负结果，帧方向退役**；E5 已完成：PAR 意图分化崩塌（Jaccard 0.981，向量 0.345） |
| P1 | E1 系统级 | 仅 Ariadne 臂变化，但需确认领先幅度 | 已完成：Ariadne 4.554/4.535/4.443，领先 Graphiti +0.90/+1.11/+0.79 |
| P1 | E10 分化度/污染 | 选择变化影响跨主体混入与输出规模 | 已完成：AUC 0.717/0.744/0.767，与旧归档一致 |
| P2 | E12a / E12b / E15c | 复用 E3 协议，结论是方向性稳健性 | 已完成：del30 通过、rewire30 三 judge 均未过 60%；E12b/E15c 排序不变 |
| P2 | E7 / E9 / mechanism | 诊断项；依赖 E1/E3 产物 | 延后 |
| — | E13 / E14 | 只用 embedding 余弦与缓存，不走检索选择 | **不受影响，不重跑** |
| — | E2 | 由 E1/E3 的 judge 结果派生 | 已由 `stats_e1_v2.json` / `stats_e3_v2.json` 重算（ICC 0.888 / 0.926） |
| — | E6 / E8 | 不在论文证据链 / 正文已不单独报告 | 不重跑 |
| — | 0828 附录 D | 附录压力测试，非核心结论 | 延后并注明代码版本 |

> 首轮重跑读数（当前 HEAD，**只按四维分列；total 仅参考**）：
> - **E1**（Ariadne−Graphiti，三 judge 范围）：记忆丰富度 +0.63~+0.77、易理解性
>   +0.91~+1.40、用户建模度 +0.67~+1.20、相关性 +0.26~+0.83；Ariadne−Mem0 四维分别为
>   +0.96~+1.39、+0.81~+1.80、+1.14~+1.83、+0.34~+0.96。四维全正，领先不是单纯篇幅。
> - **E3**：`par_raw−vector_raw` 四维全正（丰富度 +0.91~+1.20、易理解性 +0.49~+0.89、
>   建模度 +1.46~+1.67、相关性 +0.73~+1.04）；`par_story−vector_raw` 也四维全正。
> - **E11**：本实验**没有四维 judge**，只能报表示层指标，不能回答质量优劣；且结果为
>   **负结果——帧机制已退役**（后续方向见计划 C1.7/C2 的 τ 过滤曲线）。手写帧
>   τ=0.40 TVD 0.122→0.279、pooled 0.072→0.305、recall 0.203→0.236；τ=0.45
>   TVD 0.192→0.188、recall 0.203→0.186。模型帧 τ=0.40 TVD 0.116→0.239、
>   recall 0.197→0.217；τ=0.45 TVD 0.185→0.190、recall 0.211→0.186。
> - **E10**：L/M/H AUC 0.7167 / 0.7441 / 0.7667，最优 margin 0.334 / 0.374 / 0.403；
>   三档均未过 0.85 / 0.55 判据，与 11/17 归档一致（无四维 judge）。
> - **E12a**：del30 的 `par_raw−vector` 四维全正（+0.87~+1.07、+0.61~+0.87、
>   +1.36~+1.46、+0.61~+0.97）；rewire30 只有丰富度 +0.54~+0.81、建模度 +0.69~+1.11
>   为正，易理解性 −0.13~+0.23、相关性 −0.23~+0.16，**优势退化为篇幅**。但
>   `par_story−vector` 在 rewire30 仍四维全正（+0.11~+0.41、+1.89~+2.46、+0.79~+1.49、
>   +0.51~+0.93）；total 阈值 FAIL 只针对 par_raw。
> - **E12b**：`par_raw−vector` 四维小幅全正（+0.24~+0.43、+0.11~+0.73、+0.70~+1.13、
>   +0.41~+0.63）；`par_story−vector` 为混合画像——丰富度 −0.17~−0.53，易理解性
>   +2.24~+2.79、建模度 +0.29~+1.30、相关性 +1.86~+1.96。
> - **E15c**：`par_raw−vector` 与 `par_story−vector` 均四维全正；par_story 分别为
>   +0.53~+0.73、+2.10~+2.30、+1.16~+1.53、+0.66~+1.24。机制排序不变。
> - **E2**：E1 ICC(2,k)=0.888、α=0.738；E3 ICC=0.926、α=0.794；三 judge Spearman
>   ρ 均在 0.74–0.81。
> - **E4（purpose 批次，total 仅参考；四维见表）**：full / no_purpose / random_purpose 总分 = 4.44 / 3.93 / 4.41（qwen）、
>   4.39 / 3.98 / 4.37（deepseek）、4.41 / 4.22 / 4.45（gpt）。full 显著高于 no_purpose
>   （+0.51 / +0.41 / +0.19），但与 random_purpose 无差异（+0.04 / +0.02 / −0.04）。
>   收益来自“目的驱动扩展带来的节点量”，不是目的内容的相关性；节点数 40.9 / 33.5 / 39.9。
> - **E4（structure 批次，total 仅参考；四维见表）**：full / no_jump_axis / no_peak_band 总分 = 3.98 / 4.58 / 3.99（qwen）、
>   4.08 / 4.46 / 4.13（deepseek）、4.20 / 4.43 / 4.23（gpt）。no_jump_axis 节点数 54.3 vs full 40.8，
>   分数更高但易理解性更低，属于典型长度混淆；no_peak_band 与 full 等规模，分数基本持平。
> - **E5**：同情景三意图 Jaccard，PAR 0.343→**0.981**，vector_purpose 0.319→0.345；
>   gold recall PAR 0.594→0.278，vector_purpose 0.697→0.616。意图贴合度 qwen 2.17 vs 4.33、
>   deepseek 2.67 vs 3.73（PAR vs vector_purpose）。当前代码下 PAR 几乎不再随意图改变输出。
>
> 跑 judge 时：deepseek 走 `api.deepseek.com`（gpt.ge 当前无该模型渠道），qwen/gpt 走
> `JUDGE_API_BASE`；单题失败（全 0）可用 `--resume --retry-failed --attempts 2` 续跑。

> 重跑产物统一使用 `*_current.json` 后缀，不覆盖归档文件；与旧数字比较时必须标注
> “旧代码（11/17–11/19）/ 当前 HEAD”。

## 6. 许可

- 代码：GNU AGPL-3.0（见仓库根目录 `LICENSE`）。
- 数据集与评测 prompt/rubric（`data/dba_eval/`、`eval/judge_*.py` 内的提示词）：CC BY 4.0。
- 如引用，请使用 `CITATION.cff` 或论文条目。
