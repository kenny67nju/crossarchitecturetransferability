"""Report reconstruction coverage; aggregate only complete declared supports."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def summarize(plan, run):
    expected={'MV':595,'VTAB':168,'EX':510}
    for pool,count in expected.items():
        declared=sum(len(m['pools'].get(pool,{}).get('tasks',[])) for m in plan['models'])
        if declared!=count:raise ValueError('incomplete declared protocol: '+pool)
    rows=[];missing=[]
    for model in plan['models']:
        for pool,info in model['pools'].items():
            phase='ex' if pool=='EX' else 'small'
            for task in info['tasks']:
                path=run/phase/model['candidate']/(task+'.json')
                if not path.exists():
                    missing.append(dict(pool=pool,candidate=model['candidate'],task=task));continue
                cell=json.loads(path.read_text())
                if cell['candidate']!=model['candidate'] or cell['task']!=task or cell['phase']!=phase:
                    raise ValueError('cell identity mismatch: '+str(path))
                if cell['geometry']['ambiguous']:raise ValueError('ambiguous subspace in accepted cell')
                rows.append(dict(pool=pool,candidate=model['candidate'],arch=info['arch'],task=task,
                                 reff=cell['reff'],ssr=cell['ssr_dagger'],lp_acc=cell['lp_acc'],
                                 feature_dim=cell['extraction']['shape'][1],n_samples=cell['extraction']['shape'][0],
                                 encoder_state_sha256=cell['encoder_state_sha256'],
                                 lp_warning_count=len(cell['lp_warnings'])))
    table=pd.DataFrame(rows)
    if len(table):
        if table.duplicated(['pool','candidate','task']).any():raise ValueError('duplicate candidate/task')
        table.to_csv(run/'reconstructed_cells.csv',index=False)
    coverage={p:dict(completed=sum(r['pool']==p for r in rows),expected=n,missing=sum(r['pool']==p for r in missing)) for p,n in expected.items()}
    report=dict(protocol=plan['protocol'],coverage=coverage,complete=not missing,
                interpretation='New extraction and new LP ground truth; not an isolated scorer-only change.')
    (run/'missing_cells.json').write_text(json.dumps(missing,indent=2)+'\n')
    units=[]
    for pool in expected:
        if coverage[pool]['missing']:continue
        data=table[table.pool==pool]
        if len(data)!=expected[pool]:raise ValueError('unexpected support: '+pool)
        for task,g in data.groupby('task'):
            g=g.sort_values('candidate');oracle=float(g.lp_acc.max())
            rm=g.loc[g.reff.idxmax()];ssr=g.loc[g.ssr.idxmax()]
            units.append(dict(pool=pool,task=task,n_candidates=len(g),oracle=oracle,
                              rankme_pick=rm.candidate,ssr_pick=ssr.candidate,
                              rankme_regret=oracle-float(rm.lp_acc),ssr_regret=oracle-float(ssr.lp_acc),
                              random_regret=oracle-float(g.lp_acc.mean())))
    if units:pd.DataFrame(units).to_csv(run/'complete_pool_units.csv',index=False)
    if not missing:
        if len(units)!=22:raise ValueError('expected 22 complete units')
        u=pd.DataFrame(units);d=(u.ssr_regret-u.rankme_regret).to_numpy()
        names=sorted(u.task.unique());sums=np.array([d[u.task==t].sum() for t in names]);counts=np.array([(u.task==t).sum() for t in names])
        draw=np.random.default_rng(42).integers(len(names),size=(100000,len(names)));b=sums[draw].sum(1)/counts[draw].sum(1)
        report['headline']=dict(rankme_regret=float(u.rankme_regret.mean()),ssr_regret=float(u.ssr_regret.mean()),
                               difference=float(d.mean()),cluster_ci=np.percentile(b,[2.5,97.5]).tolist(),
                               cluster_p=float(2*min(np.mean(b>=0),np.mean(b<=0))))
    (run/'coverage_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    args=p.parse_args();print(json.dumps(summarize(json.loads(args.plan.read_text()),args.run),indent=2))
