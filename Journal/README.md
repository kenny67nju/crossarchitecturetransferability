# 期刊扩展工作区

自 2026-11-21 起，期刊扩展的研究、实验、写作及投稿材料统一放在 `Journal/` 下。

**原 camera-ready 论文保持只读。** 用户明确要求只在 Journal 副本中修改；当前副本位于 `paper/conference_corrected/`。本次已用修订前审计记录的 SHA-256 核实根目录中英文 LaTeX、完整 PDF 和 checklist 均未改变。

## 目录约定

| 目录 | 内容 |
| --- | --- |
| `plans/` | 研究计划、实验协议与会议版贡献差异说明 |
| `paper/` | 期刊论文源文件、参考文献及图表 |
| `code/` | 新方法、实验与分析代码 |
| `configs/` | 冻结的实验配置、种子与数据划分 |
| `results/` | 新实验结果及来源清单 |
| `notes/` | 文献笔记、研究日志与问题记录 |
| `submission/` | 投稿信、贡献差异说明和投稿材料 |

## 研究起点

以 `plans/JOURNAL_EXTENSION_PLAN_20261116.md` 为初始研究计划；后续期刊计划在本目录维护。原 `docs/` 中的计划保留为历史记录。

会议版基线仍位于仓库根目录的 `paper/`、`code/` 和 `results/`。优先引用既有材料；需要调整的方法与实验在本目录建立新版本，并记录输入路径、哈希、配置和运行环境。

参考规模与独立抽样敏感性、两阶段筛选及可追溯实验协议已完成本轮验证。后续研究重点为独立任务验证、更强零标签对照、SA 的随机子空间基线及维度压力测试；这些后续方法与预期收益尚未验证。

## 基线核查

2026-11-21 完成[代码与论文一致性核查](notes/CODE_PAPER_AUDIT_20261121.md)：保留表的主结果可以独立复核；开始新实验前需要处理有效秩尺度依赖、SA 边界并列处理及 DiSCO 环境依赖，并订正宽度图的任务范围描述。证据与日志位于 `results/baseline_audit_20261121/`。

复核命令：`python3 Journal/code/audit_conference_baseline.py`（从仓库根目录运行）。脚本仅在 Journal 下保存证据，公开表图生成流程在临时副本执行。

## 修订与服务器实验

[2026-11-21 修订及服务器记录](notes/REMEDIATION_AND_SERVER_RUN_20261121.md)记录四项问题的处理、VGG 缓存对照及完整 MV/VTAB/EX 重建的启动过程。新入口为 `code/scoring.py`，测试为 `python3 -m unittest discover -s Journal/tests -v`。中英文订正稿位于 `paper/conference_corrected/`。

**2026-11-21 18:52 完整主实验重算及审计已完成**，MV/VTAB/EX 为 1273/1273 个池—模型—任务结果，未解决失败为 0。新协议下 RankMe / SSR‡ 平均遗憾值为 0.149869 / 0.091248，差值 −0.058621，目标名称聚类 95% CI [−0.114748, −0.013901]。主比较结论保留，但 MV 收益减小，旧稿具体数值及部分描述不能沿用。详见[完整主结果及论文影响](notes/REBUILD_FINAL_RESULTS_20261121.md)。

**2026-11-21 22:03 辅助实验及独立参考抽样全部完成并通过审计。** 两阶段筛选、混合预算、参考组合、参考样本量与独立抽样、k、谱截断、校正形式、UID、去 VGG、DiSCO 和协方差对照的范围及结果详见[辅助实验与论文更新报告](notes/AUXILIARY_RESULTS_AND_MANUSCRIPT_20261121.md)。缓存辅助通过 2594 项结果级检查，24 架构独立参考抽样通过 2016 个对齐度复核。原 camera-ready 保持不变；Journal 中英文副本已按新协议整体重写，移除未复现或未重新计算的历史比较。

当前论文：[英文工作稿](paper/conference_corrected/Journal_recomputed_en.pdf)、[中文工作稿](paper/conference_corrected/Journal_recomputed_zh.pdf)。该版本支持 SSR 相对 RankMe 的总体优势，但不再宣称两阶段近乎无损、所有截断更差或增加参考必然有利。尚未指定目标期刊，使用中性文章格式。

论文构建依次运行 `python3 Journal/code/build_auxiliary_assets.py`、`python3 Journal/code/build_reference_assets.py`、`python3 Journal/code/build_recomputed_papers.py`；最后一步需要 XeLaTeX、BibTeX 和 pypdf。旧入口 `build_corrected_pdfs.py` 已转发至新构建器。活动源文件和哈希见 `paper/conference_corrected/REBUILD_SOURCE_MANIFEST.json`，修订前 Journal 副本保存在 `paper/archive/pre_auxiliary_20261121/`。

2026-11-21 起，[国内镜像下载通道](notes/DOMESTIC_MIRROR_20261121.md)为 91 个 timm 候选名称提供固定版本的 HF-Mirror 下载，使用官方完整 SHA-256 及既有编码器哈希核查，保持实验协议不变。

## 版本管理

2026-11-22 按用户要求将 Journal 纳入 Git 发布白名单，同步维护根目录 `.gitignore` 与 `RELEASE_FILES.txt`。发布内容包含代码、配置、汇总与逐候选结果、核查证据、中英文论文工作稿和新旧实验对比报告。Python 缓存、下载压缩包、LaTeX 临时构建目录及排版预览图不提交；原始数据、完整特征和模型权重仍保存在实验服务器。

本次提交不包含根目录 `paper/` 及根目录文档的既有未提交改动。由于这些原稿文件与 Git 原有版本不同，本次核查实际使用的六个原稿文件已逐字节复制到 [冻结发表基线](baseline/camera_ready_20261121/)，并记录 SHA-256；该副本与 2026-11-21 的冻结哈希一致。报告中的原稿比较以此冻结副本为准。现有核查脚本仍会校验根目录 `paper/` 的冻结哈希，在干净的远端检出中如需重跑此项检查，应先在临时工作副本中用该冻结副本还原对应输入，勿覆盖正在使用的原稿。

## 新旧实验对比与第二轮核查

[2026-11-22 对比报告](notes/新旧实验对比与代码核查报告_20261122.docx)汇总全部 22 个任务单元及辅助实验，区分必要实现修复与实验协议调整。逐项数值见 `results/published_comparison_20261122/`；服务器对原始标签、划分、510 个 EX 对齐度及 8 个真实缓存单元的独立核查见 `results/second_review_20261122/`。报告经过 12 页逐页排版检查。

本轮结论：总体 SSR 与 RankMe 比较仍获支持，部分两阶段与混合预算收益未保持；不能由主比较成立推断所有发表内容均不受影响。核查范围、未恢复的历史信息及建议更正事项详见报告。
