"""Write the final Journal experiment/migration report from audited outputs."""
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd

J=Path(__file__).resolve().parents[1]


def main():
    aux=J/'results/auxiliary_20261121';ref=J/'results/independent_reference_20261121';paper=J/'paper/conference_corrected'
    audit=json.loads((aux/'result_audit.json').read_text());refaudit=json.loads((ref/'audit.json').read_text());build=json.loads((paper/'PDF_BUILD_MANIFEST.json').read_text())
    assert audit['passed'] and refaudit['passed'] and not build['draft']
    p=pd.read_csv(aux/'two_stage_summary.csv').set_index('method');refs=pd.read_csv(aux/'reference_rows_summary.csv').set_index('setting');ind=pd.read_csv(ref/'summary.csv').pivot(index='size',columns='seed',values='regret')
    k=pd.read_csv(aux/'k_rows_summary.csv').pivot(index='k',columns='pool',values='regret')
    text=f'''# 辅助实验完成与 Journal 论文更新

记录时间：{datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()}。

**MV/VTAB 的完整缓存辅助实验及 24 架构的独立参考抽样均已完成并通过审计。Journal 中英文论文已按新证据重写；原 camera-ready 保持不变。**

## 主结论与需要收窄的主张

主实验仍为 1273/1273 个池—模型—目标结果。22 单元 RankMe/SSR 平均遗憾为 0.149869/0.091248，差值 −0.058621，目标名称聚类 95% CI [−0.114748, −0.013901]，p=0.00756。SSR 相对 RankMe 的总体优势及宽度关联减弱仍得到支持。

辅助结果不支持更强的主张：两阶段方案有质量损失；四参考集没有优于单参考；更多有标签筛选没有稳定收益；部分截断及 UID 对照优于默认 SSR。新版不再沿用这些未复现的优点。

## 两阶段筛选

固定 119 个 MV 名称、35 个架构组、五个任务；规范代表为组内字典序最小名称，分数并列也按字典序处理。成本为名义候选评估次数，不包含参考初始化，不代表实际时间。

| 策略 | 平均遗憾 | 评估次数：不复用 / 复用 |
| --- | ---: | ---: |
'''
    for key,label in [('S2_Flat_RankMe','平铺 RankMe'),('S3_Flat_SSR','平铺 SSR'),('S4_RankMe_RankMe','RankMe → RankMe'),('S5_SSR_RankMe','SSR → RankMe'),('S6_SSR_SSR','SSR → SSR'),('S7_UID_RankMe','UID 归一化分数 → RankMe'),('S8_Hridge_RankMe','正则化 H-score → RankMe（使用标签）'),('S9_Fisher_RankMe','历史 Fisher 分数 → RankMe（使用标签）')]:
        v=p.loc[key];text+=f'| {label} | {v.regret:.4f} | {v.evaluations:g} / {v.reuse:g} |\n'
    text+='''
SSR→RankMe 相对平铺 RankMe 的遗憾差为 −0.006，五任务 bootstrap 95% CI [−0.042, 0.021]；相对平铺 SSR 为 +0.014，区间 [0, 0.030]。不能宣称可靠的精度提升或近乎无损压缩。UID 流程在本次均值上更好，但同样受五任务证据限制。

## 参考集与独立抽样

所有组合在取对齐度中位数前排除当前目标同名数据集；每种设置覆盖完整 24 架构、七目标。

| 参考组合 | 平均遗憾 |
| --- | ---: |
'''
    for key,label in [('stl10','STL-10 单参考'),('stl10_cifar10','STL-10 + CIFAR-10'),('stl10_flowers','STL-10 + Flowers'),('four_reference_loo','四参考：另含 CIFAR-10 / Flowers / Pets'),('five_reference_loo','五参考：四参考加 Fashion-MNIST')]:text+=f'| {label} | {refs.loc[key,"regret"]:.4f} |\n'
    text+='''
四参考不再改善结果；五参考的较好点估计属于探索性证据，不据此更换默认参考。除固定 1000 图像缓存内的条件子采样，还从 STL-10 全部 5000 张训练图像抽取 seed=43、44 的新主样本，与原 seed=42 对照。每个主样本 1000 张，再取嵌套前缀；目标、编码器、LP 均固定。

| 参考样本数 | seed 42 | seed 43 | seed 44 |
| --- | ---: | ---: | ---: |
'''
    for size,row in ind.iterrows():text+=f'| {size} | {row[42]:.4f} | {row[43]:.4f} | {row[44]:.4f} |\n'
    text+=f'\n完整 1000 图像参考的三种子遗憾范围为 {ind.loc[1000].min():.4f}–{ind.loc[1000].max():.4f}；全部样本量与种子的范围为 {ind.min().min():.4f}–{ind.max().max():.4f}。这些是观测范围，不是置信区间。\n'
    text+='''
这些三种子结果不等同于跨参考域、跨预训练或跨 LP 划分的全面稳健性结论。

## 维数及其他对照

| k | MV 遗憾 | VTAB 遗憾 |
| --- | ---: | ---: |
'''
    for size,row in k.iterrows():text+=f'| {size} | {row.MV:.4f} | {row.VTAB:.4f} |\n'
    text+='''
- 默认保留 k=20、校正系数 1、STL-10 seed=42 的 1000 图像参考，不根据敏感性网格重新选主结果。
- 完整 22 单元上的 Top-128 RankMe 为 0.086588，默认 SSR 为 0.091248；差值 −0.004660 的探索性目标聚类 95% CI 为 [−0.041192, 0.039732]，尚不能证明 Top-128 更优，也不能再写“所有截断均更差”。MV 的 UID 归一化平铺分数为 0.091，低于默认 SSR 的 0.137。
- MV 去除三个 VGG 名称后，RankMe/SSR 仍为 0.157/0.137；EX 去除 VGG、重算受限 oracle 后为 0.097098/0.066016。
- 类间残差方差诊断：VTAB 对齐度与残差比例相关 −0.953561，残差比例与 LP 的逐任务平均相关 +0.409238。
- 175 个 MV 架构—任务组中，128 个可计算非常数族内相关；RankMe/SSR 的均值为 +0.007933/−0.148127，不支持通用族内优胜主张。
- 混合预算 H-score/Fisher→RankMe 在 K=5 为 0.15131/0.14741，K=35 均为 0.230；旧的显著混合预算收益未复现。

## 新发现的实现和支持问题

原函数 `compute_hscore` 使用类内协方差逆乘类间协方差，实际为正则化 Fisher 分数。新稿分别报告该历史定义 F，以及使用总协方差的正则化 H-score（两者 λ=1e-4）；总协方差形式可核对 [H-score 作者仓库](https://github.com/YaojieBao/An-Information-theoretic-Metric-of-Transferability)。两者均明确使用目标标签，不与零标签方法混为同等信息预算。新实现以低秩求解加速，并通过 n>d、n<d 的直接稠密矩阵对照。

冻结名称解析后，MV/VTAB/EX 对应 87/24/50 个不同权重状态与预处理组合。MV 的 35 个名义组中只有 28 个具有至少两个不同组合。已验证别名的分数、LP 完全相同，去重保持 RankMe–SSR 逐任务遗憾不变；均匀随机权重和名义计算次数仍依赖条目定义。新版显式披露这一限制。

本次完整重算 MV/VTAB 的 PCA-128 DiSCO（G=6、8）及上述协方差对照。EX 全量特征已经按存储协议释放，因此不声称重算 EX 的这些有标签分数；历史 SSL、LogME、NCTI、LEEP 代理数值不再混入新版论文。完整谱仍支持 EX 的截断、校正形式、宽度及去 VGG 分析。

## 审计、文件与版本

'''
    text+=f'- 缓存辅助：119 个模型、667 个不同小样本单元全部完成；{audit["n_checks"]} 项结果级检查通过。\n'
    text+=f'- 独立参考：24 架构、72 份主样本（含复用的 seed42），{refaudit["checked_alignment_cells"]} 个对齐度逐项重算通过；最大对齐误差 {refaudit["maximum_alignment_error"]:.3g}。\n'
    text+='- Journal 测试 21 项通过；包括严格哈希校验、慢速持续下载和协方差公式对照。下载超时修订仅放宽传输等待上限，没有改变权重、特征或评分协议。\n'
    for v in build['outputs']:text+=f'- {v["language"]} 论文：{v["pages"]} 页，`paper/conference_corrected/Journal_recomputed_{v["language"]}.pdf`。\n'
    text+='''- 新稿采用中性 Journal 工作稿排版，未宣称已投稿或满足某一目标期刊格式；摘要、协议、主表、辅助分析、图表、证明说明及局限性已一致更新。
- 旧 Journal 订正稿快照保存在 `paper/archive/pre_auxiliary_20261121/`。原仓库根目录 `paper/` 的六个冻结文件未更改。
- 主证据：`results/auxiliary_20261121/`、`results/independent_reference_20261121/`；新参考原始缓存保留在服务器同名 Journal 运行目录。
- 构建：`code/build_auxiliary_assets.py`、`code/build_reference_assets.py`、`code/build_recomputed_papers.py`。后者在独立参考审计完成前拒绝输出正式版本。

本次是新协议的重建与证据更新。新旧数值变化同时受到重新提取、官方变换、候选名称解析及统一 LP 的影响，不能归因于单一代码修正。
'''
    path=J/'notes/AUXILIARY_RESULTS_AND_MANUSCRIPT_20261121.md';path.write_text(text);print(path)


if __name__=='__main__':main()
