"""New STL10 master samples, keeping encoders, target caches and LP fixed."""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from rebuild_benchmark import make_model, extract, write_json, digest_array
from scoring import Spectrum, decompose, alignment_from_spectra


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def worker(source,out,plan,model,config):
    name=model['candidate'];folder=source/'small'/name;dest=out/name;dest.mkdir(exist_ok=True)
    old=json.loads((folder/'model.json').read_text())
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    encoder,transform,state,transport=make_model(model['resolved'])
    assert state==old['encoder_state_sha256'] and repr(transform)==old['transform'],'encoder/preprocess changed'
    write_json(dest/'model.json',dict(candidate=name,encoder_state_sha256=state,source_model_sha256=sha(folder/'model.json'),transport=transport))
    targets={}
    for task in model['pools']['VTAB']['tasks']:
        record=json.loads((folder/(task+'.json')).read_text())
        with np.load(folder/(task+'_analysis.npz'),allow_pickle=False) as z:
            targets[task]=(Spectrum(z['singular_values'].copy(),z['right_vectors'].copy(),tuple(record['extraction']['shape']),1.),record)
    rows=[];geometry=[];reference_hashes={}
    for seed in config['master_sample_seeds']:
        path=folder/'reference.npz' if seed==42 else dest/('reference_seed%d.npz'%seed)
        meta_path=folder/'reference.json' if seed==42 else dest/('reference_seed%d.json'%seed)
        if path.exists():
            with np.load(path,allow_pickle=False) as z:h,y=z['H'],z['y']
            meta=json.loads(meta_path.read_text())
            assert digest_array(h)==meta['feature_sha256'] and digest_array(y)==meta['label_sha256']
        else:
            seed_plan=dict(plan,sample_seed=seed)
            h,y,meta=extract(encoder,transform,'stl10',1000,seed_plan)
            np.savez_compressed(path,H=h,y=y);write_json(meta_path,meta)
        assert len(meta['sample_indices'])==1000 and meta['dataset_size']==5000
        assert meta['sample_indices']==np.random.default_rng(seed).choice(5000,1000,replace=False).tolist()
        reference_hashes[str(seed)]=dict(feature_sha256=meta['feature_sha256'],sample_indices_sha256=meta['sample_indices_sha256'])
        for size in config['sizes']:
            ref=decompose(h[:size])
            for task,(target,record) in targets.items():
                g=alignment_from_spectra(target,ref,k=20)
                if seed==42 and size==1000:assert np.isclose(g['sa_k'],record['sa_k'],atol=1e-12,rtol=1e-12)
                rows.append(dict(candidate=name,task=task,size=size,seed=seed,score=float(np.log(record['reff'])-np.log(max(g['sa_k'],1e-12))),lp_acc=record['lp_acc'],sa=g['sa_k']))
                geometry.append(dict(task=task,size=size,seed=seed,**g))
        print('DONE',name,'seed',seed,flush=True)
    write_json(dest/'complete.json',dict(candidate=name,rows=rows,geometry=geometry,reference_hashes=reference_hashes))
    del encoder;gc.collect();torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--worker');args=p.parse_args()
    plan=json.loads((args.source/'resolved_plan.json').read_text());config=json.loads(args.config.read_text())
    models=[m for m in plan['models'] if 'VTAB' in m['pools']];assert len(models)==24
    args.output.mkdir(exist_ok=True,parents=True)
    if args.worker:
        with threadpool_limits(limits=4):worker(args.source,args.output,plan,next(m for m in models if m['candidate']==args.worker),config)
        return
    frozen=dict(config=config,source_plan_sha256=sha(args.source/'resolved_plan.json'),code_sha256=sha(Path(__file__)))
    if (args.output/'protocol.json').exists():assert json.loads((args.output/'protocol.json').read_text())==frozen
    write_json(args.output/'protocol.json',frozen)
    failures=[]
    for i,model in enumerate(models,1):
        name=model['candidate']
        if (args.output/name/'complete.json').exists():continue
        write_json(args.output/'status.json',dict(state='running',job=i,total=24,candidate=name,failures=failures,updated_utc=datetime.now(timezone.utc).isoformat()))
        for attempt in range(2):
            # Checkpoints are temporary RAM-backed files; no new disk pressure.
            with tempfile.TemporaryDirectory(prefix='journal-ref-',dir='/dev/shm') as tmp:
                env=dict(os.environ,TORCH_HOME=tmp,HF_HOME=tmp,HF_TOKEN='',OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4')
                with (args.output/(name+'.log')).open('a') as log:
                    result=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--source',str(args.source.resolve()),'--output',str(args.output.resolve()),'--config',str(args.config.resolve()),'--worker',name],env=env,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode==0:break
        if result.returncode:failures.append(dict(candidate=name,returncode=result.returncode))
    write_json(args.output/'status.json',dict(state='complete' if not failures else 'needs_attention',total=24,completed=sum((args.output/m['candidate']/'complete.json').exists() for m in models),failures=failures,updated_utc=datetime.now(timezone.utc).isoformat()))


if __name__=='__main__':main()
