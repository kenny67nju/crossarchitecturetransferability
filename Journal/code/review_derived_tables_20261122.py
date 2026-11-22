"""Independent selection checks using stored candidate tables and budget draws."""
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scoring import score_features,effective_rank,AmbiguousSubspaceError

J=Path(__file__).resolve().parents[1];A=J/'results/auxiliary_20261121';O=J/'results/published_comparison_20261122'
def load_module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def main():
    table=pd.read_csv(J/'results/rebuild_20261121_local/reconstructed_cells.csv')
    stored=pd.read_csv(J/'results/rebuild_20261121_local/complete_pool_units.csv').set_index(['pool','task'])
    rows=[]
    for (pool,task),g in table.groupby(['pool','task'],sort=False):
        g=g.sort_values('candidate');oracle=max(g.lp_acc);v=stored.loc[pool,task]
        rm=g.iloc[np.argmax(g.reff.to_numpy())];ssr=g.iloc[np.argmax(g.ssr.to_numpy())]
        assert rm.candidate==v.rankme_pick and ssr.candidate==v.ssr_pick
        assert abs(oracle-rm.lp_acc-v.rankme_regret)<1e-12 and abs(oracle-ssr.lp_acc-v.ssr_regret)<1e-12
        rows.append(dict(pool=pool,task=task,difference=float(rm.lp_acc-ssr.lp_acc)))
    u=pd.DataFrame(rows);tasks=sorted(u.task.unique());draw=np.random.default_rng(42).integers(len(tasks),size=(100000,len(tasks)))
    total=np.zeros(100000);counts=np.zeros(100000)
    for i,t in enumerate(tasks):
        multiplicity=np.sum(draw==i,axis=1);g=u[u.task==t];total+=multiplicity*g.difference.sum();counts+=multiplicity*len(g)
    b=total/counts;ci=np.percentile(b,[2.5,97.5]);p=2*min(np.mean(b>=0),np.mean(b<=0))
    expected=json.loads((J/'results/rebuild_20261121_local/coverage_summary.json').read_text())['headline']
    assert np.allclose(ci,expected['cluster_ci'],atol=1e-12) and abs(p-expected['cluster_p'])<1e-12
    small=pd.read_csv(A/'small_pool_scores.csv');mv=small[small.pool=='MV'].sort_values('candidate')
    canon={a:sorted(g.candidate)[0] for a,g in mv.groupby('arch')};families=sorted(canon)
    draws=json.loads((A/'mixed_budget_draws.json').read_text());details=pd.read_csv(A/'mixed_budget_details.csv').set_index(['k','repeat','task','method'])
    rng=np.random.default_rng(42);checked=0
    for d in draws:
        subset=rng.choice(families,d['k'],replace=False).tolist();assert subset==d['families']
        for task,g in mv.groupby('task'):
            reps=g[g.candidate.isin([canon[x] for x in subset])]
            for score in ['ridge_hscore','legacy_fisher']:
                a=reps.iloc[np.argmax(reps[score].to_numpy())].arch;variants=g[g.arch==a]
                win=variants.iloc[np.argmax(variants.reff.to_numpy())]
                saved=details.loc[d['k'],d['repeat'],task,score]
                assert win.candidate==saved.candidate
                assert abs(g.lp_acc.max()-win.lp_acc-saved.regret)<1e-12
                assert saved.evaluations==d['k']+len(variants) and saved.reuse==saved.evaluations-1
                checked+=1
    old=load_module('old_reff',J.parent/'code/metrics/reff.py');osa=load_module('old_sa',J.parent/'code/metrics/subspace_alignment.py')
    h=np.diag([4.,2.,1.]);scale_checks=[]
    for scale in [1.,1e-5,1e-6]:scale_checks.append(dict(scale=scale,old=float(old.effective_rank(h*scale)),new=effective_rank(h*scale)))
    assert np.ptp([v['new'] for v in scale_checks])<1e-12
    t=np.diag([3.,1.,1.]);r=np.diag([3.,2.,1.]);q,_=np.linalg.qr(np.random.default_rng(42).normal(size=(3,3)))
    tied={'old_before':osa.compute_subspace_alignment(t,r,k=2)['sa_k'],'old_after':osa.compute_subspace_alignment(t@q,r@q,k=2)['sa_k']}
    try:score_features(t,r,k=2)
    except AmbiguousSubspaceError:tied['new_rejects_ambiguous_input']=True
    else:raise AssertionError('ambiguous input accepted')
    result=dict(passed=True,main_units=22,bootstrap_replicates=100000,cluster_ci=ci.tolist(),cluster_p=p,
      mixed_budget_records=checked,scale_counterexamples=scale_checks,tied_counterexample=tied,
      note='New selection logic independently reproduced from candidate arrays; no new model or score settings selected.')
    (O/'independent_derived_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
