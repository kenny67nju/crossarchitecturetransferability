"""Read-only independent checks of data labels, spectra, covariance and LP.

Writes only a new audit directory. Does not replace published or rebuilt data.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import warnings
import numpy as np
from scipy.linalg import svd, cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from threadpoolctl import threadpool_limits

SAMPLES=[('resnet18','cifar10'),('convnext_base','flowers102'),
 ('vgg16.torchvision_tv_v1','cifar100'),('vit_tiny_patch16_224','svhn'),
 ('densenet169','dtd'),('resnext50_32x4d.a1h_in1k','cifar100'),
 ('vit_l_16.torchvision_tv_v1','dtd'),('wide_resnet50_2','cifar10')]

def sha(a):return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def rank(s):
    s=np.asarray(s,dtype=np.float64)
    p=s[s>0]/s.sum();return float(np.exp(-np.sum(p*np.log(p))))
def legacy_rank(h):
    n,d=h.shape;g=(h@h.T if n<=d else h.T@h)/n
    e=np.linalg.eigvalsh(g)[::-1];s=np.sqrt(e[e>1e-10])
    return rank(s) if len(s) else 1.

def ex_alignment_check(folder):
    with threadpool_limits(limits=4):
        with np.load(folder/'reference.npz') as z:ref=z['H'].astype(np.float64)
        _,_,vr=svd(ref,full_matrices=False,lapack_driver='gesvd')
        errors=[]
        for path in sorted(folder.glob('*_analysis.npz')):
            task=path.name.removesuffix('_analysis.npz');c=json.loads((folder/(task+'.json')).read_text())
            with np.load(path) as z:v=z['right_vectors'][:20]
            cosines=svd(v@vr[:20].T,compute_uv=False);value=float(np.mean(cosines**2))
            err=abs(value-c['sa_k']);assert err<1e-10
            errors.append(err)
        return dict(candidate=folder.name,cells=len(errors),max_error=max(errors))

def numeric_check(args):
    run,aux,name,task=args
    with threadpool_limits(limits=4):
        f=run/'small'/name;c=json.loads((f/(task+'.json')).read_text())
        with np.load(f/(task+'_features.npz')) as z:h32,y=z['H'],z['y']
        with np.load(f/'reference.npz') as z:ref=z['H'].astype(np.float64)
        with np.load(f/(task+'_analysis.npz')) as z:tr,te,pred=z['train_indices'],z['test_indices'],z['test_predictions']
        h=h32.astype(np.float64)
        # Different LAPACK driver and no global scaling, independent of scoring.py.
        _,s,vt=svd(h,full_matrices=False,lapack_driver='gesvd')
        _,_,vr=svd(ref,full_matrices=False,lapack_driver='gesvd')
        cs=svd(vt[:20]@vr[:20].T,compute_uv=False)
        reff=rank(s);sa=float(np.mean(cs**2));score=(np.log(reff)-np.log(max(sa,1e-12)))/np.log(len(np.unique(y)))
        assert abs(reff/c['reff']-1)<1e-10 and abs(sa-c['sa_k'])<1e-10
        assert abs(score-c['ssr_dagger'])<1e-10
        auxcell=next(x for x in json.loads((aux/'models'/(name+'.json')).read_text())['cells'] if x['task']==task)
        classes=np.unique(y);means={cl:h[y==cl].mean(0) for cl in classes}
        classmeans=np.stack([means[cl] for cl in y]);w=h-classmeans;b=classmeans-h.mean(0)
        within=w.T@w/len(h);between=b.T@b/len(h);eye=np.eye(h.shape[1])*1e-4
        fisher=float(np.trace(cho_solve(cho_factor(within+eye),between)))
        hs=float(np.trace(cho_solve(cho_factor(within+between+eye),between)))
        ferr=abs(fisher-auxcell['legacy_fisher'])/max(1.,abs(fisher));herr=abs(hs-auxcell['ridge_hscore'])/max(1.,abs(hs))
        assert ferr<1e-5 and herr<1e-5,(name,task,ferr,herr)
        ids=np.random.default_rng(42).choice(len(h),500,replace=False) if len(h)>500 else np.arange(len(h))
        dist=np.sort(cdist(h[ids],h[ids]),axis=1);mu=dist[:,2]/np.maximum(dist[:,1],1e-9);mu=mu[mu>1.001]
        uid=float(-np.log1p(-np.arange(1,len(mu)+1)/(len(mu)+1)).sum()/np.log(mu).sum())
        assert abs(uid/auxcell['uid']-1)<1e-9
        # Refit independently from saved raw float32 features and original train split.
        scaler=StandardScaler().fit(h32[tr]);clf=LogisticRegression(C=1.,solver='lbfgs',max_iter=1000)
        with warnings.catch_warnings(record=True) as warns:
            warnings.simplefilter('always');clf.fit(scaler.transform(h32[tr]),y[tr])
        newpred=clf.predict(scaler.transform(h32[te]));assert not warns
        assert np.array_equal(pred,newpred),'LP predictions differ'
        old=legacy_rank(h32);tiny=legacy_rank(h32*1e-6)
        return dict(candidate=name,task=task,shape=list(h.shape),rank_relative_error=abs(reff/c['reff']-1),
          alignment_absolute_error=abs(sa-c['sa_k']),fisher_relative_error=ferr,hscore_relative_error=herr,
          uid_relative_error=abs(uid/auxcell['uid']-1),lp_predictions_identical=True,lp_acc=float(np.mean(newpred==y[te])),
          old_public_matrix_rank=old,new_rank=reff,old_rank_at_scale_1e_minus6=tiny)

def main():
    a=argparse.ArgumentParser();a.add_argument('--journal',type=Path,required=True);args=a.parse_args();j=args.journal
    run=j/'results/rebuild_20261121';aux=j/'results/auxiliary_20261121';out=j/'results/second_review_20261122';out.mkdir(exist_ok=True)
    plan=json.loads((run/'resolved_plan.json').read_text())
    from rebuild_benchmark import dataset
    tasklabels={};raw=[]
    for task in sorted({'stl10'}|{t for m in plan['models'] for info in m['pools'].values() for t in info['tasks']}):
        ds=dataset(task,plan)
        labels=next((getattr(ds,key) for key in ['targets','labels','_labels'] if hasattr(ds,key)),None)
        if labels is None:labels=[ds[i][1] for i in range(len(ds))]
        labels=np.asarray(labels,dtype=np.int64);assert labels.shape==(len(ds),)
        # Independently confirm label-property semantics through image reads.
        for idx in [0,len(ds)//2,len(ds)-1]:assert int(ds[idx][1])==int(labels[idx])
        tasklabels[task]=labels;raw.append(dict(task=task,size=len(ds),classes=len(np.unique(labels)),labels_sha256=sha(labels)))
        del ds
    checks=0;refs=0
    for model in plan['models']:
        for phase in ['small','ex']:
            pools={p:i for p,i in model['pools'].items() if (p=='EX')==(phase=='ex')}
            if not pools:continue
            folder=run/phase/model['candidate'];meta=json.loads((folder/'model.json').read_text())
            for task in ['stl10']+sorted({t for info in pools.values() for t in info['tasks']}):
                record=json.loads((folder/('reference.json' if task=='stl10' else task+'.json')).read_text())
                e=record if task=='stl10' else record['extraction'];ids=np.asarray(e['sample_indices'])
                assert e['dataset_size']==len(tasklabels[task]) and len(np.unique(ids))==len(ids)
                assert sha(tasklabels[task][ids])==e['label_sha256']
                assert e['transform']==meta['transform']
                if task=='stl10':refs+=1;continue
                with np.load(folder/(task+'_analysis.npz')) as z:
                    y=z['labels'];tr,te=z['train_indices'],z['test_indices'];s=z['singular_values'];v=z['right_vectors']
                    assert np.array_equal(y,tasklabels[task][ids])
                    assert np.array_equal(np.sort(np.r_[tr,te]),np.arange(len(y)))
                    (tr2,te2),=StratifiedShuffleSplit(n_splits=1,test_size=.2,random_state=0).split(np.zeros(len(y)),y)
                    assert np.array_equal(tr,tr2) and np.array_equal(te,te2)
                    assert abs(rank(s)-record['reff'])<1e-9
                checks+=1
    save(out/'raw_data_audit.json',dict(passed=True,raw_datasets=raw,checked_cells=checks,checked_references=refs))
    print('RAW_LABELS_AND_SPLITS_PASSED',checks,refs,flush=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        exrows=list(pool.map(ex_alignment_check,sorted((run/'ex').iterdir())))
        assert sum(x['cells'] for x in exrows)==510
        save(out/'ex_alignment_checks.json',exrows);print('EX_ALIGNMENT_PASSED',510,flush=True)
        for row in pool.map(numeric_check,[(run,aux,*item) for item in SAMPLES]):
            rows.append(row);save(out/'numeric_sample_checks.json',rows);print('NUMERIC_PASSED',row['candidate'],row['task'],flush=True)
    save(out/'review_summary.json',dict(passed=True,checked_utc=datetime.now(timezone.utc).isoformat(),
      all_unique_cells=checks,all_references=refs,ex_alignment_cells=510,ex_alignment_max_error=max(x['max_error'] for x in exrows),numeric_cells=len(rows),checks=rows,
      code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),j/'code/scoring.py',j/'code/rebuild_benchmark.py',j/'code/auxiliary_rebuild.py']},
      limits='Numeric SVD, covariance and LP refits cover eight stated real-cache cells, not all cells. EX has no retained full target features; no new GPU extraction.'))
    print('SECOND_REVIEW_PASSED',flush=True)

if __name__=='__main__':main()
