"""Generate all Journal manuscript tables/figures from the rebuilt evidence."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

J=Path(__file__).resolve().parents[1]
R=J/'results/auxiliary_20261121'
M=J/'results/rebuild_20261121_local'
P=J/'paper/conference_corrected'
T=P/'rebuild_tables';T.mkdir(exist_ok=True)
summary=json.loads((R/'summary.json').read_text())
headline=json.loads((M/'coverage_summary.json').read_text())['headline']
units=pd.read_csv(M/'complete_pool_units.csv')
controls=pd.read_csv(R/'control_summary.csv').pivot(index='method',columns='pool',values='mean_regret')
pipeline=pd.read_csv(R/'two_stage_summary.csv').set_index('method')


def n(v,d=3):return f'${v:.{d}f}$'


def table(name,headers,rows,caption,label,lang):
    placement='H' if name in {'k','per_task','cached_subsamples'} else 'htbp'
    text='\\begin{table}['+placement+']\n\\centering\\small\n\\caption{'+caption+'}\n\\label{tab:'+label+'}\n'
    text+='\\begin{adjustbox}{max width=\\linewidth}\n\\begin{tabular}{l'+'r'*(len(headers)-1)+'}\n\\toprule\n'
    text+=' & '.join(headers)+' \\\\\n\\midrule\n'
    text+='\n'.join(' & '.join(map(str,row))+' \\\\' for row in rows)
    text+='\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n\\end{table}\n'
    (T/(name+'_'+lang+'.tex')).write_text(text)


def save(fig,name):
    fig.savefig(P/(name+'.pdf'),bbox_inches='tight',pad_inches=.06)
    fig.savefig(P/(name+'.png'),bbox_inches='tight',pad_inches=.06,dpi=150)
    plt.close(fig)


for lang in ['en','zh']:
    zh=lang=='zh'
    rows=[]
    for pool in ['MV','VTAB','EX']:
        g=units[units.pool==pool];rows.append([pool,len(g),n(g.rankme_regret.mean(),4),n(g.ssr_regret.mean(),4),n(g.random_regret.mean(),4),n((g.ssr_regret-g.rankme_regret).mean(),4)])
    rows.append(['总体' if zh else 'Overall',22,n(headline['rankme_regret'],4),n(headline['ssr_regret'],4),n(units.random_regret.mean(),4),n(headline['difference'],4)])
    table('headline',['模型池' if zh else 'Pool','任务' if zh else 'Units','RankMe',r'\SSRdag','随机' if zh else 'Random',r'$\Delta$'],rows,
          '完整候选支持上的平均选择遗憾，越低越好；差值为 SSR 减 RankMe。总体按 22 个任务单元等权平均。' if zh else 'Mean selection regret on complete candidate supports; lower is better. Difference is SSR minus RankMe. The overall row weights 22 pool--task units equally.','headline',lang)
    rows=[]
    for pool in ['MV','VTAB','EX']:
        w=summary['width_means'][pool];rows.append([pool]+[n(w[k]) for k in ['rankme_width','ssr_width','width_lp','rankme_lp','ssr_lp']])
    table('width',['模型池' if zh else 'Pool',r'$\rho(r,d)$',r'$\rho(\SSRdag,d)$',r'$\rho(d,\mathrm{LP})$',r'$\rho(r,\mathrm{LP})$',r'$\rho(\SSRdag,\mathrm{LP})$'],rows,
          '逐任务 Spearman 相关的平均值；r 表示 RankMe 有效秩。这些关联不证明宽度的因果效应。' if zh else 'Mean per-task Spearman correlations; r denotes RankMe effective rank. These associations do not identify a causal effect of width.','width',lang)
    labels={'S1_Random':'S1 Random','S2_Flat_RankMe':'S2 Flat-RankMe','S3_Flat_SSR':r'S3 Flat-\SSRdag','S4_RankMe_RankMe':r'S4 RankMe$\to$RankMe','S5_SSR_RankMe':r'S5 \SSRdag$\to$RankMe','S6_SSR_SSR':r'S6 \SSRdag$\to$\SSRdag','S7_UID_RankMe':r'S7 $R_{\rm UID}\to$RankMe','S8_Hridge_RankMe':r'S8 $H_\lambda\to$RankMe','S9_Fisher_RankMe':r'S9 $F_\lambda\to$RankMe'}
    rows=[]
    for key,label in labels.items():
        v=pipeline.loc[key];rows.append([label,n(v.mean_lp),n(v.regret),f'$[{v.ci_low:.3f},{v.ci_high:.3f}]$',f'${v.evaluations:g}/{v.reuse:g}$'])
    table('pipelines',['策略' if zh else 'Strategy','平均 LP' if zh else 'Mean LP','遗憾' if zh else 'Regret',r'95\% CI','评估次数' if zh else 'Evaluations'],rows,
          'MV 五任务两阶段实验。CI 使用 100000 次任务 bootstrap。次数为不复用/复用规范代表，不含参考初始化；S8、S9 使用标签。' if zh else 'Five-task MV pipelines. CIs use 100000 task-bootstrap resamples. Counts are without/with canonical reuse and exclude reference setup; S8 and S9 use labels.','pipelines',lang)
    rows=[]
    method_names={'reff':'RankMe','ssr':r'\SSRdag','trunc128':'Top-128 RankMe','trunc256':'Top-256 RankMe','trunc512':'Top-512 RankMe','trunc768':'Top-768 RankMe','norm_d':r'$\log r-\log d$','alpha_half':r'$\alpha=0.5$','alpha_two':r'$\alpha=2$','additive':r'$\log r-\mathrm{SA}$','inverse':r'$\log r-\log(1-\mathrm{SA})$','rankme_uid':r'$R_{\rm UID}$'}
    for method,label in method_names.items():
        rows.append([label]+[n(controls.loc[method,pool]) if pd.notna(controls.loc[method,pool]) else '--' for pool in ['MV','VTAB','EX']])
    table('controls',['零标签分数' if zh else 'Zero-label score','MV','VTAB','EX'],rows,
          '完整池上的固定设置对照。各池使用相同 oracle；未对 EX 重算 UID，以横线标示。参数网格仅作敏感性分析，不改变默认设置。' if zh else 'Fixed-setting controls on complete pools with shared within-pool oracles. UID was not recomputed on EX. The sensitivity grid does not change the default configuration.','controls',lang)
    rows=[]
    for method,label in [('ridge_hscore',r'$H_\lambda$'),('legacy_fisher',r'$F_\lambda$'),('disco_g6','DiSCO $G=6$'),('disco_g8','DiSCO $G=8$')]:rows.append([label,n(controls.loc[method,'MV']),n(controls.loc[method,'VTAB'])])
    table('labeled',['有标签分数' if zh else 'Label-dependent score','MV','VTAB'],rows,
          '使用目标标签的辅助对照，候选数分别为 119 和 24。DiSCO 采用 PCA-128；H 与 F 的岭参数均为 1e-4。这些量不属于零标签比较。' if zh else 'Target-label-dependent controls on 119 MV and 24 VTAB entries. DiSCO uses PCA-128; H and F use ridge 1e-4. These scores are outside the zero-label comparison.','labeled',lang)
    refs=pd.read_csv(R/'reference_rows_summary.csv').set_index('setting')
    ref_names={'stl10':'STL-10','stl10_cifar10':'STL-10 + CIFAR-10','stl10_flowers':'STL-10 + Flowers','four_reference_loo':'Four-reference LOO','five_reference_loo':'Five-reference LOO'}
    table('references',['参考方案' if zh else 'Reference scheme','遗憾' if zh else 'Regret'],[[label,n(refs.loc[key,'regret'],4)] for key,label in ref_names.items()],
          'VTAB 七任务、24 架构参考集对照。与当前目标同名的数据集先排除，再取剩余对齐度的中位数。四参考为 STL-10/CIFAR-10/Flowers/Pets；五参考另加 Fashion-MNIST。' if zh else 'Reference comparisons on seven VTAB tasks and 24 architectures. Remove any matching target dataset before taking median alignment. Four references are STL-10/CIFAR-10/Flowers/Pets; five additionally includes Fashion-MNIST.','references',lang)
    ks=pd.read_csv(R/'k_rows_summary.csv').pivot(index='k',columns='pool',values='regret')
    table('k',['$k$','MV','VTAB'],[[k,n(v.MV,4),n(v.VTAB,4)] for k,v in ks.iterrows()],
          '固定参考样本和目标特征下的 k 敏感性。默认 k=20 不变；这些结果不覆盖 EX 的全量目标特征。' if zh else 'Sensitivity to k with fixed reference samples and target features. The default remains k=20; EX full-target features are outside this sweep.','k',lang)
    subs=pd.read_csv(R/'sample_rows_summary.csv').groupby('size').regret.agg(['mean','min','max'])
    table('cached_subsamples',['参考样本数' if zh else 'Reference size','均值' if zh else 'Mean','最小' if zh else 'Min','最大' if zh else 'Max'],[[size,n(v['mean'],4),n(v['min'],4),n(v['max'],4)] for size,v in subs.iterrows()],
          '固定 1000 图像缓存内的三组嵌套随机子集；1000 图像仅计算一次。这是条件子采样，不是从全部 STL-10 重新抽样。' if zh else 'Three nested random subsets within the fixed 1000-image cache; the full cache is counted once. This is conditional subsampling, not new STL-10 master samples.','cached_subsamples',lang)
    table('per_task',['池' if zh else 'Pool','目标' if zh else 'Target','Oracle','RankMe',r'\SSRdag'],[[v.pool,v.task.replace('_',r'\_'),n(v.oracle),n(v.rankme_regret),n(v.ssr_regret)] for v in units.itertuples()],
          '22 个任务单元的 oracle 准确率及选择遗憾。相同数据集跨池重复，故主置信区间按目标名称聚类。' if zh else 'Oracle accuracy and selection regret for all 22 units. Repeated target names across pools motivate target-clustered uncertainty.','per_task',lang)

plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
width=pd.read_csv(R/'width_figure_data.csv');fig,ax=plt.subplots(figsize=(5.8,3.4))
for pool,color,marker in [('VTAB','#2563A6','o'),('EX','#C76E0A','s')]:
    g=width[width.pool==pool];ax.scatter(g.feature_dim,g.reff,alpha=.75,s=25,c=color,marker=marker,label=pool+f' (rho={summary["width_architecture_rho"][pool]:.3f})')
x=np.array([192,4096]);ax.plot(x,.12*x,'k--',alpha=.35,label='Slope-1 guide (not fit)')
ax.set(xscale='log',yscale='log',xlabel='Feature dimension d',ylabel='Mean effective rank');ax.legend(fontsize=8);fig.tight_layout();save(fig,'fig_reff_d_scatter')
fs=pd.read_csv(R/'fspe.csv');fig,axes=plt.subplots(1,2,figsize=(7.2,3.3))
for task,g in fs.groupby('task'):
    axes[0].scatter(g.sa_k,g.fspe,s=13,alpha=.7,label=task.replace('_','-'))
    axes[1].scatter((g.fspe-g.fspe.mean())/g.fspe.std(),(g.lp_acc-g.lp_acc.mean())/g.lp_acc.std(),s=13,alpha=.7)
axes[0].set(xlabel='Target-reference alignment',ylabel='Between-class residual fraction',title=f'(a) Geometry: rho={summary["fspe_alignment_rho"]:.3f}')
axes[1].set(xlabel='Residual fraction (within-task z)',ylabel='LP accuracy (within-task z)',title=f'(b) Mean task rho={summary["fspe_lp_mean_rho"]:.3f}')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,fontsize=7,frameon=False);fig.tight_layout(rect=[0,.12,1,1]);save(fig,'fig_sigma_b_flow')
keys=list(labels);a=pipeline.loc[keys];fig,axes=plt.subplots(1,2,figsize=(7.2,3.6),sharey=True);yy=np.arange(len(a))
axes[0].barh(yy,a.regret,color=['#8b969f']*3+['#287F57']*4+['#9667ad']*2,alpha=.85)
axes[0].errorbar(a.regret,yy,xerr=np.vstack([a.regret-a.ci_low,a.ci_high-a.regret]),fmt='none',ecolor='#333333',lw=.8,capsize=2)
axes[1].barh(yy,a.evaluations,color='#2563A6',alpha=.75);axes[0].set_yticks(yy,[k.split('_')[0] for k in keys]);axes[0].invert_yaxis()
axes[0].set_xlabel('Mean regret with task-bootstrap CI');axes[1].set_xlabel('Candidate evaluations (no reuse)');fig.tight_layout();save(fig,'fig_pareto')
budget=pd.read_csv(R/'mixed_budget_summary.csv');fig,ax=plt.subplots(figsize=(5.8,3.4))
for method,label in [('ridge_hscore','Ridge H-score -> RankMe'),('legacy_fisher','Legacy Fisher -> RankMe')]:
    g=budget[budget.method==method];ax.plot(g.k,g.regret,'o-',label=label,markersize=3)
ax.axhline(pipeline.loc['S5_SSR_RankMe','regret'],ls='--',c='#287F57',label='Zero-label SSR -> RankMe')
ax.axhline(pipeline.loc['S7_UID_RankMe','regret'],ls=':',c='#444444',label='Zero-label UID -> RankMe')
ax.set(xlabel='K label-dependent architecture evaluations',ylabel='Mean selection regret');ax.legend(fontsize=8);fig.tight_layout();save(fig,'fig_costsplit')
fig,ax=plt.subplots(figsize=(5.8,3.1))
for pool in ['MV','VTAB']:ax.plot(ks.index,ks[pool],'o-',label=pool)
ax.axvline(20,ls=':',c='#888888');ax.set(xlabel='Retained subspace dimension k',ylabel='Mean selection regret',xscale='log');ax.set_xticks(ks.index,[str(v) for v in ks.index]);ax.legend();fig.tight_layout();save(fig,'fig_k_sensitivity')
overview=P/'fig_method_overview.tex';s=overview.read_text();s=s.replace('.069/.133','.091/.150').replace('{0.133}','{0.150}').replace('{0.069}','{0.091}');overview.write_text(s)
values={'MeanRM':headline['rankme_regret'],'MeanSSR':headline['ssr_regret'],'MeanRandom':float(units.random_regret.mean()),'MainDiff':headline['difference'],'MainLow':headline['cluster_ci'][0],'MainHigh':headline['cluster_ci'][1],
        'MVrm':controls.loc['reff','MV'],'MVssr':controls.loc['ssr','MV'],'VTABrm':controls.loc['reff','VTAB'],'VTABssr':controls.loc['ssr','VTAB'],'EXrm':controls.loc['reff','EX'],'EXssr':controls.loc['ssr','EX'],
        'FspeRho':summary['fspe_alignment_rho'],'FspeLP':summary['fspe_lp_mean_rho'],'WithinRM':summary['within_family']['reff']['mean_rho'],'WithinSSR':summary['within_family']['ssr']['mean_rho']}
(P/'rebuild_numbers.tex').write_text('% Generated from audited Journal results; do not edit numbers manually.\n'+''.join('\\newcommand{\\'+key+'}{'+f'{value:.4f}'+'}\n' for key,value in values.items())+'\\newcommand{\\MainP}{'+str(headline['cluster_p'])+'}\n')
print('Generated bilingual tables, numerical macros and five figures in',P)
