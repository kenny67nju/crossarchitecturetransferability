"""Verify all reference caches and recompute every independent-sample alignment."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scoring import Spectrum,decompose,alignment_from_spectra
from summarize_auxiliary import flat_rows


def digest(a):return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--run',type=Path,required=True);args=p.parse_args()
    r=args.run;source=args.source;plan=json.loads((source/'resolved_plan.json').read_text())
    models=[m for m in plan['models'] if 'VTAB' in m['pools']];assert len(models)==24
    assert all((r/m['candidate']/'complete.json').exists() for m in models),'incomplete reference run'
    rows=[];near=[];cache_manifest={};maximum_error=0.;checks=0
    with threadpool_limits(limits=4):
        for model in models:
            name=model['candidate'];folder=r/name;base=source/'small'/name
            complete=json.loads((folder/'complete.json').read_text());data=pd.DataFrame(complete['rows'])
            assert len(data)==84 and not data.duplicated(['task','seed','size']).any()
            meta=json.loads((folder/'model.json').read_text());original=json.loads((base/'model.json').read_text())
            assert meta['encoder_state_sha256']==original['encoder_state_sha256']
            assert meta['source_model_sha256']==hashlib.sha256((base/'model.json').read_bytes()).hexdigest()
            targets={}
            for task in model['pools']['VTAB']['tasks']:
                cell=json.loads((base/(task+'.json')).read_text())
                with np.load(base/(task+'_analysis.npz'),allow_pickle=False) as z:
                    targets[task]=(Spectrum(z['singular_values'].copy(),z['right_vectors'].copy(),tuple(cell['extraction']['shape']),1.),cell)
            for seed in [42,43,44]:
                path=base/'reference.npz' if seed==42 else folder/('reference_seed%d.npz'%seed)
                rec=json.loads((base/'reference.json' if seed==42 else folder/('reference_seed%d.json'%seed)).read_text())
                with np.load(path,allow_pickle=False) as z:h,y=z['H'],z['y']
                assert digest(h)==rec['feature_sha256'] and digest(y)==rec['label_sha256']
                assert rec['transform']==original['transform']
                ids=np.random.default_rng(seed).choice(5000,1000,replace=False)
                assert np.array_equal(ids,rec['sample_indices']) and digest(ids)==rec['sample_indices_sha256']
                cache_manifest[str(path)]=dict(feature_sha256=rec['feature_sha256'],label_sha256=rec['label_sha256'],sample_indices_sha256=rec['sample_indices_sha256'])
                for size in [100,250,500,1000]:
                    ref=decompose(h[:size])
                    for task,(target,cell) in targets.items():
                        g=alignment_from_spectra(target,ref,k=20);v=data[(data.task==task)&(data.seed==seed)&(data['size']==size)].iloc[0]
                        error=abs(g['sa_k']-v.sa);maximum_error=max(maximum_error,error)
                        assert error<1e-12 and abs(v.score-(np.log(cell['reff'])-np.log(max(g['sa_k'],1e-12))))<1e-12
                        assert v.lp_acc==cell['lp_acc']
                        if seed==42 and size==1000:assert abs(v.sa-cell['sa_k'])<1e-12
                        if g['target_boundary']['near_boundary'] or g['reference_boundary']['near_boundary']:near.append(dict(candidate=name,task=task,size=size,seed=seed))
                        checks+=1
            rows.extend(complete['rows']);print('AUDITED',name,flush=True)
    frame=pd.DataFrame(rows);assert len(frame)==2016;frame['pool']='VTAB'
    frame.to_csv(r/'scores.csv',index=False)
    selected=[]
    for (size,seed),g in frame.groupby(['size','seed']):
        assert len(g)==168
        for row in flat_rows(g,['score']):row.update(size=int(size),seed=int(seed));selected.append(row)
    selected=pd.DataFrame(selected);selected.to_csv(r/'selections.csv',index=False)
    summary=selected.groupby(['size','seed']).agg(regret=('regret','mean'),n_tasks=('task','size')).reset_index();summary.to_csv(r/'summary.csv',index=False)
    assert np.isclose(summary.query('size == 1000 and seed == 42').regret.iloc[0],.08071428571428571,atol=1e-14)
    audit=dict(passed=True,models=24,reference_masters=72,checked_alignment_cells=checks,maximum_alignment_error=maximum_error,near_boundaries=near,reference_cache_hashes=cache_manifest,
               audit_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (r/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    mutable={'download_manifest.json','status.json','parallel_execution.json','finalization_status.json'}
    (r/'download_manifest.json').write_text(json.dumps({str(path.relative_to(r)):hashlib.sha256(path.read_bytes()).hexdigest() for path in r.rglob('*') if path.is_file() and path.suffix in ['.json','.csv'] and path.name not in mutable},indent=2)+'\n')
    print(summary.to_string(index=False));print('AUDIT_PASSED',checks)


if __name__=='__main__':main()
