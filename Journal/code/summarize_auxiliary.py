"""Complete-support summaries for the frozen auxiliary protocol."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau

from scoring import effective_rank_from_singular_values


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pick(g, score):
    if not np.isfinite(g[score]).all():
        raise ValueError('incomplete score support: '+score)
    return g.sort_values('candidate',kind='stable').sort_values(score,ascending=False,kind='stable').iloc[0]


def flat_rows(frame, scores, setting=None):
    out=[]
    for (pool,task),g in frame.groupby(['pool','task']):
        for score in scores:
            w=pick(g,score)
            out.append(dict(pool=pool,task=task,method=score,setting=setting,
                            candidate=w.candidate,oracle=float(g.lp_acc.max()),lp_acc=float(w.lp_acc),
                            regret=float(g.lp_acc.max()-w.lp_acc),n_candidates=len(g)))
    return out


def interval(values):
    v=np.asarray(values,dtype=float)
    draw=np.random.default_rng(42).integers(len(v),size=(100000,len(v)))
    return np.quantile(v[draw].mean(1),[.025,.975]).tolist()


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--aux',type=Path,required=True)
    args=p.parse_args(); source=args.source; out=args.aux
    state=json.loads((out/'status.json').read_text())
    assert state['state']=='complete' and state['models_completed']==state['models_expected']==119
    config=json.loads((out/'protocol.json').read_text())['protocol']
    table=pd.read_csv(source/'reconstructed_cells.csv')
    assert table.groupby('pool').size().to_dict()=={'EX':510,'MV':595,'VTAB':168}
    assert not table.duplicated(['pool','candidate','task']).any()
    models=[json.loads(path.read_text()) for path in sorted((out/'models').glob('*.json'))]
    assert len({m['candidate'] for m in models})==119
    cells=pd.DataFrame([row for m in models for row in m['cells']])
    assert len(cells)==667 and not cells.duplicated(['candidate','task']).any()
    for row in table.itertuples():
        phase='ex' if row.pool=='EX' else 'small'
        folder=source/phase/row.candidate
        cell=json.loads((folder/(row.task+'.json')).read_text())
        mask=(table.pool==row.pool)&(table.candidate==row.candidate)&(table.task==row.task)
        table.loc[mask,'sa_k']=cell['sa_k']
        with np.load(folder/(row.task+'_analysis.npz'),allow_pickle=False) as z:
            for cap in config['truncation_caps']:
                table.loc[mask,'trunc%d'%cap]=effective_rank_from_singular_values(z['singular_values'][:cap])
    log_r=np.log(table.reff);sa=table.sa_k.clip(lower=1e-12)
    table['norm_d']=log_r-np.log(table.feature_dim)
    table['alpha_half']=log_r-.5*np.log(sa)
    table['alpha_two']=log_r-2*np.log(sa)
    table['additive']=log_r-sa
    table['inverse']=log_r-np.log((1-table.sa_k).clip(lower=1e-12))
    table.to_csv(out/'full_pool_controls.csv',index=False)
    extra=['uid','rankme_uid','ridge_hscore','legacy_fisher','disco_g6','disco_g8','fspe']
    small=table[table.pool!='EX'].merge(cells[['candidate','task']+extra],on=['candidate','task'],validate='many_to_one')
    assert len(small)==763
    for key in ['reff','sa_k','lp_acc']:
        cmp=table[table.pool!='EX'].merge(cells[['candidate','task',key]],on=['candidate','task'],suffixes=('_base','_aux'))
        assert np.allclose(cmp[key+'_base'],cmp[key+'_aux'],atol=1e-12,rtol=1e-12)
    small.to_csv(out/'small_pool_scores.csv',index=False)
    controls=flat_rows(table,['reff','ssr','norm_d','alpha_half','alpha_two','additive','inverse']+['trunc%d'%c for c in config['truncation_caps']])
    controls+=flat_rows(small,['rankme_uid','ridge_hscore','legacy_fisher','disco_g6','disco_g8'])
    control_table=pd.DataFrame(controls);control_table.to_csv(out/'control_selections.csv',index=False)
    control_table.groupby(['pool','method']).agg(mean_regret=('regret','mean'),mean_lp=('lp_acc','mean'),n_tasks=('task','size')).reset_index().to_csv(out/'control_summary.csv',index=False)
    no_vgg=table[~table.arch.str.startswith('vgg')]
    pd.DataFrame(flat_rows(no_vgg,['reff','ssr'])).to_csv(out/'without_vgg_selections.csv',index=False)
    mv=small[small.pool=='MV'].copy(); canon=mv.groupby('arch').candidate.min().to_dict()
    assert len(canon)==35 and mv.candidate.nunique()==119
    write_json(out/'canonical_representatives.json',canon)
    selections=[]
    stages={'S4_RankMe_RankMe':('reff','reff'),'S5_SSR_RankMe':('ssr','reff'),
            'S6_SSR_SSR':('ssr','ssr'),'S7_UID_RankMe':('rankme_uid','reff'),
            'S8_Hridge_RankMe':('ridge_hscore','reff'),'S9_Fisher_RankMe':('legacy_fisher','reff'),
            'Trunc256_RankMe':('trunc256','reff')}
    for task,g in mv.groupby('task'):
        oracle=float(g.lp_acc.max());reps=g[g.apply(lambda row:row.candidate==canon[row.arch],axis=1)]
        for method,score in [('S1_Random',None),('S2_Flat_RankMe','reff'),('S3_Flat_SSR','ssr')]:
            winner=pick(g,score) if score else None
            lp=float(winner.lp_acc) if score else float(g.lp_acc.mean())
            selections.append(dict(task=task,method=method,candidate=winner.candidate if score else 'uniform_expectation',
                                   lp_acc=lp,regret=oracle-lp,oracle=oracle,evaluations=119 if score else 1,reuse=119 if score else 1))
        for method,(s1,s2) in stages.items():
            family=g[g.arch==pick(reps,s1).arch];winner=pick(family,s2)
            selections.append(dict(task=task,method=method,candidate=winner.candidate,lp_acc=float(winner.lp_acc),
                                   regret=oracle-float(winner.lp_acc),oracle=oracle,evaluations=len(reps)+len(family),reuse=len(reps)+len(family)-1))
    selection=pd.DataFrame(selections); selection.to_csv(out/'two_stage_selections.csv',index=False)
    summary=[]
    for method,g in selection.groupby('method',sort=True):
        ci=interval(g.regret)
        summary.append(dict(method=method,mean_lp=float(g.lp_acc.mean()),regret=float(g.regret.mean()),ci_low=ci[0],ci_high=ci[1],
                            evaluations=float(g.evaluations.mean()),reuse=float(g.reuse.mean())))
    pd.DataFrame(summary).to_csv(out/'two_stage_summary.csv',index=False)
    selected=selection.pivot(index='task',columns='method',values='regret')
    comparisons=[]
    for baseline in ['S2_Flat_RankMe','S3_Flat_SSR','S4_RankMe_RankMe','S7_UID_RankMe']:
        delta=selected.S5_SSR_RankMe-selected[baseline]
        comparisons.append(dict(comparison='S5_minus_'+baseline,difference=float(delta.mean()),ci=interval(delta)))
    # Shared sampled architecture subsets across tasks and both label-dependent methods.
    families=sorted(canon);rng=np.random.default_rng(42);budget=[];draws=[]
    taskmaps={t:g for t,g in mv.groupby('task')}
    repsmaps={t:g[g.apply(lambda row:row.candidate==canon[row.arch],axis=1)] for t,g in taskmaps.items()}
    for k in config['mixed_budgets']:
        for repeat in range(config['mixed_repeats']):
            subset=rng.choice(families,k,replace=False).tolist();draws.append(dict(k=k,repeat=repeat,families=subset))
            for task,g in taskmaps.items():
                reps=repsmaps[task];reps=reps[reps.arch.isin(subset)]
                for score in ['ridge_hscore','legacy_fisher']:
                    family=g[g.arch==pick(reps,score).arch];w=pick(family,'reff')
                    budget.append(dict(method=score,k=k,repeat=repeat,task=task,candidate=w.candidate,
                                       regret=float(g.lp_acc.max()-w.lp_acc),evaluations=k+len(family),reuse=k+len(family)-1))
    budget=pd.DataFrame(budget);budget.to_csv(out/'mixed_budget_details.csv',index=False)
    budget.groupby(['method','k']).agg(regret=('regret','mean'),evaluations=('evaluations','mean'),reuse=('reuse','mean')).reset_index().to_csv(out/'mixed_budget_summary.csv',index=False)
    write_json(out/'mixed_budget_draws.json',draws)
    # Evaluate every setting only over its exact complete task/candidate support.
    def settings(rows, keys, pools):
        raw=pd.DataFrame(rows)
        base=table[table.pool.isin(pools)][['pool','candidate','task','lp_acc']]
        joined=base.merge(raw,on=['candidate','task'],validate='many_to_many')
        result=[]
        for key,g in joined.groupby(keys):
            expected=sum(config['source_pools'][pool] for pool in pools)
            assert len(g)==expected,(keys,key,len(g),expected)
            for record in flat_rows(g,['score']):
                record.update(dict(zip(keys,key if isinstance(key,tuple) else (key,))))
                result.append(record)
        return pd.DataFrame(result)
    for name,key,pools in [('k_rows',['k'],['MV','VTAB']),('reference_rows',['setting'],['VTAB']),('sample_rows',['size','seed'],['VTAB'])]:
        frame=settings([r for m in models for r in m[name]],key,pools)
        frame.to_csv(out/(name+'_selections.csv'),index=False)
        frame.groupby(['pool']+key).agg(regret=('regret','mean'),n_tasks=('task','size')).reset_index().to_csv(out/(name+'_summary.csv'),index=False)
        if name=='reference_rows':
            for m in models:
                for row in m[name]:
                    assert row['task'] not in row['references'] and len(row['references'])>=1
    within=[]
    for (arch,task),g in mv.groupby(['arch','task']):
        for score in ['reff','ssr']:
            defined=g.lp_acc.nunique()>1 and g[score].nunique()>1
            within.append(dict(arch=arch,task=task,score=score,n_variants=len(g),defined=defined,
                               rho=float(spearmanr(g[score],g.lp_acc).statistic) if defined else None))
    within=pd.DataFrame(within);within.to_csv(out/'within_family.csv',index=False)
    width=[]
    for (pool,task),g in table.groupby(['pool','task']):
        width.append(dict(pool=pool,task=task,rankme_width=float(spearmanr(g.reff,g.feature_dim).statistic),
                          ssr_width=float(spearmanr(g.ssr,g.feature_dim).statistic),width_lp=float(spearmanr(g.feature_dim,g.lp_acc).statistic),
                          rankme_lp=float(spearmanr(g.reff,g.lp_acc).statistic),ssr_lp=float(spearmanr(g.ssr,g.lp_acc).statistic),
                          kendall_rankme_width=float(kendalltau(g.reff,g.feature_dim).statistic)))
    width=pd.DataFrame(width);width.to_csv(out/'width_task_diagnostics.csv',index=False)
    width_plot=table.groupby(['pool','arch','feature_dim']).agg(reff=('reff','mean'),lp_acc=('lp_acc','mean')).reset_index()
    width_plot.to_csv(out/'width_figure_data.csv',index=False)
    vtab=small[small.pool=='VTAB'];vtab[['candidate','task','sa_k','fspe','lp_acc']].to_csv(out/'fspe.csv',index=False)
    near=[dict(candidate=m['candidate'],task=g['task'],setting=g['setting']) for m in models for g in m['geometry_notes']
          if any(g[side]['near_boundary'] for side in ['target_boundary','reference_boundary'])]
    assert not any(g['ambiguous'] for m in models for g in m['geometry_notes'])
    report=dict(complete=True,models=119,unique_small_cells=667,protocol=config['protocol'],
                two_stage_comparisons=comparisons,near_boundaries=near,
                fspe_alignment_rho=float(spearmanr(vtab.sa_k,vtab.fspe).statistic),
                fspe_lp_mean_rho=float(np.mean([spearmanr(g.fspe,g.lp_acc).statistic for _,g in vtab.groupby('task')])),
                within_family={s:dict(n_defined=int(g.defined.sum()),mean_rho=float(g.rho.mean())) for s,g in within.groupby('score')},
                width_means={p:g.drop(columns=['pool','task']).mean().to_dict() for p,g in width.groupby('pool')},
                width_architecture_rho={p:float(spearmanr(g.reff,g.feature_dim).statistic) for p,g in width_plot.groupby('pool')},
                input_files={str(path.relative_to(out)):sha(path) for path in sorted((out/'models').glob('*.json'))})
    write_json(out/'summary.json',report)
    write_json(out/'result_manifest.json',{path.name:sha(path) for path in sorted(out.iterdir()) if path.suffix in {'.json','.csv'} and path.name!='result_manifest.json'})
    print(json.dumps({k:v for k,v in report.items() if k!='input_files'},indent=2))


if __name__=='__main__':main()
