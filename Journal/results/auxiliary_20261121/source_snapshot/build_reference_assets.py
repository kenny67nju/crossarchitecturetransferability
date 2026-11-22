"""Render independently audited reference resampling into both manuscripts."""
from pathlib import Path
import json
import pandas as pd
J=Path(__file__).resolve().parents[1];R=J/'results/independent_reference_20261121';P=J/'paper/conference_corrected'


def main():
    audit=json.loads((R/'audit.json').read_text());assert audit['passed'] and audit['checked_alignment_cells']==2016
    summary=pd.read_csv(R/'summary.csv');assert len(summary)==12
    pivot=summary.pivot(index='size',columns='seed',values='regret');assert list(pivot.columns)==[42,43,44]
    for lang in ['en','zh']:
        zh=lang=='zh'
        caption=('从全部 5000 张 STL-10 训练图像中独立抽取三份 1000 图像主样本，再取嵌套前缀；列为主抽样种子。每项覆盖 24 架构、七目标，固定 k=20、目标特征及 LP。均值不是跨参考域结论。' if zh else
                 'Three 1000-image master samples drawn from all 5000 STL-10 training images, followed by nested prefixes. Columns denote master-sample seeds. Each setting covers 24 architectures and seven targets with fixed k=20, target features and LP. Means do not establish cross-domain robustness.')
        text='\\begin{table}[H]\n\\centering\\small\n\\caption{'+caption+'}\n\\label{tab:independent_reference}\n\\begin{tabular}{lrrrr}\n\\toprule\n'
        text+=('参考样本数' if zh else 'Reference size')+' & Seed 42 & Seed 43 & Seed 44 & '+('均值' if zh else 'Mean')+' \\\\\n\\midrule\n'
        for size,row in pivot.iterrows():text+=str(size)+' & '+' & '.join('$%.4f$'%v for v in [row[42],row[43],row[44],row.mean()])+' \\\\\n'
        text+='\\bottomrule\n\\end{tabular}\n\\end{table}\n'
        (P/'rebuild_tables'/('independent_reference_'+lang+'.tex')).write_text(text)
        low=float(pivot.loc[1000].min());high=float(pivot.loc[1000].max());all_low=float(summary.regret.min());all_high=float(summary.regret.max())
        if zh:
            text=f'在完整 1000 图像参考上，三个主样本的遗憾范围为 ${low:.4f}$--${high:.4f}$；所有样本量与种子组合的范围为 ${all_low:.4f}$--${all_high:.4f}$。这些范围描述固定目标与编码器下的参考抽样变化，不是置信区间，也不涉及不同参考域。\n'
        else:
            text=f'At reference size 1000, regret across the three master samples ranges from ${low:.4f}$ to ${high:.4f}$; across all sizes and seeds it ranges from ${all_low:.4f}$ to ${all_high:.4f}$. These ranges describe reference-sampling variation with fixed targets and encoders. They are not confidence intervals or evidence across reference domains.\n'
        (P/('independent_reference_result_'+lang+'.tex')).write_text(text)
    print(pivot.to_string())


if __name__=='__main__':main()
