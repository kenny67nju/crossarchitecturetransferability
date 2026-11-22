"""Resumable CUDA reconstruction with immutable per-cell records.

Run --preflight first. Small-sample MV/VTAB runs precede full-split EX.
EX features are temporary; retain their hash, spectra, LP split/predictions,
and complete extraction provenance instead of filling the server disk.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets as D, models as M
from torchvision.datasets.utils import check_integrity
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from scoring import decompose, alignment_from_spectra, effective_rank_from_singular_values, ssr_dagger
from mirror_transport import download_checkpoint, validate_encoder

JOURNAL=Path(__file__).resolve().parents[1]
PLAIN_TV={'googlenet','inception_v3','mnasnet1_0','mobilenet_v2','resnext50_32x4d','vgg16','vit_b_16'}


def digest_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def write_json(path, value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


class TrainSTL10(D.STL10):
    def _check_integrity(self):
        return self.split=='train' and all(check_integrity(str(Path(self.root)/self.base_folder/f),md5) for f,md5 in self.train_list[:2])


def dataset(task,plan):
    root=plan['data_root'];alt=Path(plan['alternate_root'])
    options={
      'cifar10':lambda:D.CIFAR10(root,train=True,download=False),
      'cifar100':lambda:D.CIFAR100(root,train=True,download=False),
      'dtd':lambda:D.DTD(root,split='train',download=False),
      'eurosat':lambda:D.EuroSAT(root,download=False),
      'stl10':lambda:TrainSTL10(root,split='train',download=False),
      'svhn':lambda:D.SVHN(str(alt/'svhn'),split='train',download=False),
      'fashion_mnist':lambda:D.FashionMNIST(str(alt/'fashion_mnist'),train=True,download=False),
      'flowers102':lambda:D.Flowers102(root,split='train',download=False),
      'pets':lambda:D.OxfordIIITPet(root,split='trainval',download=False),
      'food101':lambda:D.Food101(root,split='train',download=False),
      'fgvc_aircraft':lambda:D.FGVCAircraft(root,split='trainval',download=False),
    }
    return options[task]()


class Inputs(Dataset):
    def __init__(self,raw,indices,transform):
        self.raw,self.indices,self.transform=raw,indices,transform
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        image,label=self.raw[int(self.indices[i])]
        return self.transform(image.convert('RGB')),int(label)


def resolve(candidate):
    if '.torchvision_' in candidate or candidate in PLAIN_TV:
        name,_,marker=candidate.partition('.torchvision_')
        enum=M.get_model_weights(name)
        weight=enum.IMAGENET1K_V2 if marker=='tv_v2' else enum.IMAGENET1K_V1
        return dict(factory='torchvision',name=name,weights=weight.name,url=weight.url,transform=repr(weight.transforms()))
    import timm
    # Freeze the explicit tag resolved by the installed timm version.
    cfg=timm.get_pretrained_cfg(candidate)
    if cfg is None:raise ValueError('no pretrained config: '+candidate)
    name=cfg.architecture+'.'+cfg.tag if cfg.tag else cfg.architecture
    return dict(factory='timm',name=name,config=cfg.to_dict())


def make_model(resolved):
    transport=dict(method='original_configured_source')
    expected=None
    if resolved['factory']=='torchvision':
        name=resolved['name'];enum=M.get_model_weights(name);weights=enum[resolved['weights']]
        filename=weights.url.rsplit('/',1)[-1]
        known=JOURNAL.parent/'weights'/filename
        if known.exists():
            model=M.get_model(name,weights=None)
            model.load_state_dict(torch.load(known,map_location='cpu',weights_only=True))
        else:
            model=M.get_model(name,weights=weights)
        if name.startswith('vgg'):
            model.classifier[-1]=nn.Identity()
        else:
            for head in ['fc','classifier','heads','head']:
                if hasattr(model,head):setattr(model,head,nn.Identity())
        transform=weights.transforms()
        if hasattr(model,'aux_logits'):model.aux_logits=False
    else:
        import timm
        manifest_path=JOURNAL/'configs/mirror_weights_20261121.json'
        manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {'models':{}}
        mirror=manifest['models'].get(resolved['name'])
        if mirror:
            cache=Path(os.environ['TORCH_HOME'])/'journal_mirror'
            checkpoint,transport=download_checkpoint(mirror,cache,manifest['endpoint'])
            overlay={'file':str(checkpoint),'hf_hub_id':None,'url':'','custom_load':False}
            expectations=JOURNAL/'configs/mirror_encoder_expectations_20261121.json'
            if expectations.exists():expected=json.loads(expectations.read_text()).get(resolved['name'])
        else:
            overlay={'hf_hub_id':None} if resolved['config'].get('url') else {}
        model=timm.create_model(resolved['name'],pretrained=True,num_classes=0,pretrained_cfg_overlay=overlay)
        config=timm.data.resolve_model_data_config(model)
        transform=timm.data.create_transform(**config,is_training=False)
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    if transport['method']=='pinned_hf_mirror':
        transport['encoder_validation']=validate_encoder(expected,h.hexdigest(),repr(transform))
    return model.eval().cuda(),transform,h.hexdigest(),transport


def extract(model,transform,task,samples,plan):
    ds=dataset(task,plan)
    indices=np.random.default_rng(plan['sample_seed']).choice(len(ds),min(samples,len(ds)),replace=False) if samples else np.arange(len(ds))
    loader=DataLoader(Inputs(ds,indices,transform),batch_size=plan['batch_size'],shuffle=False,num_workers=plan['num_workers'],pin_memory=True)
    chunks=[];labels=[]
    with torch.inference_mode():
        for images,y in loader:
            h=model(images.cuda(non_blocking=True))
            if not isinstance(h,torch.Tensor) or h.ndim!=2:raise ValueError('encoder must return [N,d] features')
            chunks.append(h.float().cpu().numpy());labels.append(y.numpy())
    features=np.concatenate(chunks);y=np.concatenate(labels)
    if not np.isfinite(features).all():raise ValueError('nonfinite features')
    identifiers=None
    if hasattr(ds,'_image_files'):identifiers=[str(ds._image_files[int(i)]) for i in indices]
    elif hasattr(ds,'samples'):identifiers=[str(ds.samples[int(i)][0]) for i in indices]
    meta=dict(task=task,dataset_size=len(ds),dataset_root=str(ds.root),sample_indices=indices.tolist(),
              image_paths=identifiers,shape=list(features.shape),feature_sha256=digest_array(features),
              label_sha256=digest_array(y),sample_indices_sha256=digest_array(indices),transform=repr(transform))
    return features,y,meta


def worker(plan,record,phase,out):
    out.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(out).free < plan['minimum_free_gb']*1024**3:raise RuntimeError('disk reserve reached')
    torch.set_num_threads(plan['cpu_threads'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    model,transform,model_hash,transport=make_model(record['resolved'])
    metadata=dict(candidate=record['candidate'],resolved=record['resolved'],encoder_state_sha256=model_hash,
                  phase=phase,protocol=plan['protocol'],torch=torch.__version__,transform=repr(transform),
                  plan_sha256=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest())
    if (out/'model.json').exists() and json.loads((out/'model.json').read_text())!=metadata:
        raise RuntimeError('resume model/protocol mismatch; use a new run directory')
    write_json(out/'model.json',metadata)
    write_json(out/'download_transport.json',transport)
    reference_path=out/'reference.npz'
    if reference_path.exists():
        with np.load(reference_path,allow_pickle=False) as z:reference=z['H']
        if digest_array(reference)!=json.loads((out/'reference.json').read_text())['feature_sha256']:
            raise RuntimeError('reference cache hash mismatch')
    else:
        reference,y,meta=extract(model,transform,'stl10',plan['reference_samples'],plan)
        np.savez_compressed(reference_path,H=reference,y=y)
        write_json(out/'reference.json',meta)
    ref_spectrum=decompose(reference)
    tasks=sorted(set(t for pool,info in record['pools'].items() if (pool=='EX')==(phase=='ex') for t in info['tasks']))
    for task in tasks:
        cell=out/(task+'.json')
        if cell.exists():
            if not (out/(task+'_analysis.npz')).exists():raise RuntimeError('completed cell lacks analysis artifact')
            if phase=='small' and not (out/(task+'_features.npz')).exists():raise RuntimeError('completed cell lacks feature cache')
            continue
        start=time.monotonic()
        print('EXTRACT',record['candidate'],phase,task,flush=True)
        h,y,meta=extract(model,transform,task,plan['ex_samples'] if phase=='ex' else plan['small_samples'],plan)
        dims={info['feature_dim'] for pool,info in record['pools'].items() if (pool=='EX')==(phase=='ex') and task in info['tasks']}
        if dims!={h.shape[1]}:raise ValueError('feature width differs from declared pool: '+repr((dims,h.shape)))
        target=decompose(h);geometry=alignment_from_spectra(target,ref_spectrum,k=plan['k'])
        rank=effective_rank_from_singular_values(target.singular_values)
        (tr,te),=StratifiedShuffleSplit(n_splits=1,test_size=.2,random_state=plan['lp_seed']).split(h,y)
        scaler=StandardScaler().fit(h[tr]);classifier=LogisticRegression(C=1.,max_iter=1000,solver='lbfgs')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');classifier.fit(scaler.transform(h[tr]),y[tr])
        predictions=classifier.predict(scaler.transform(h[te]))
        # Save spectra and probe outcomes before marking a cell complete.
        np.savez_compressed(out/(task+'_analysis.npz'),singular_values=target.singular_values,
                            right_vectors=target.right_vectors[:plan['k']+1],labels=y,
                            train_indices=tr,test_indices=te,test_predictions=predictions)
        if phase=='small':np.savez_compressed(out/(task+'_features.npz'),H=h,y=y)
        result=dict(candidate=record['candidate'],task=task,phase=phase,reff=rank,sa_k=geometry['sa_k'],
                    ssr_dagger=ssr_dagger(rank,geometry['sa_k'],len(np.unique(y))),
                    lp_acc=float(np.mean(predictions==y[te])),lp_iterations=classifier.n_iter_.tolist(),
                    lp_warnings=[str(w.message) for w in caught],geometry=geometry,extraction=meta,
                    encoder_state_sha256=model_hash,seconds=time.monotonic()-start)
        write_json(cell,result)
        print('DONE',record['candidate'],phase,task,result['lp_acc'],round(result['seconds'],1),flush=True)
        del h,target;gc.collect()


def preflight(plan):
    records=[];failures=[]
    for record in plan['models']:
        try:records.append(dict(record,resolved=resolve(record['candidate'])))
        except Exception as e:failures.append(dict(candidate=record['candidate'],error=repr(e)))
    data=[]
    for task in sorted({'stl10'}|{t for r in records for p in r['pools'].values() for t in p['tasks']}):
        try:
            ds=dataset(task,plan); ds[0];ds[len(ds)-1]
            files=getattr(ds,'_image_files',None)
            missing=sum(not Path(f).exists() for f in files) if files is not None else 0
            if missing:raise ValueError('%d image files missing'%missing)
            data.append(dict(task=task,n=len(ds),root=str(ds.root)))
        except Exception as e:failures.append(dict(task=task,error=repr(e)))
    return dict(plan,models=records,preflight_datasets=data,preflight_failures=failures)


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--preflight',action='store_true');p.add_argument('--worker');p.add_argument('--phase',choices=['small','ex'])
    args=p.parse_args();plan=json.loads(args.plan.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=plan['cpu_threads']):
        if args.preflight:
            frozen=preflight(plan);write_json(args.output/'resolved_plan.json',frozen)
            print(json.dumps({'models':len(frozen['models']),'datasets':frozen['preflight_datasets'],'failures':frozen['preflight_failures']},indent=2));return
        if args.worker:
            record=next(r for r in plan['models'] if r['candidate']==args.worker)
            worker(plan,record,args.phase,args.output);return
    if plan.get('preflight_failures'):raise RuntimeError('resolve preflight failures before launching')
    # One GPU worker at a time. Temporary downloaded weights belong to this job
    # and are removed after its worker exits, preserving existing shared caches.
    subprocess.run([sys.executable,'-m','pip','freeze'],stdout=(args.output/'requirements.lock.txt').open('w'),check=True)
    jobs=[]
    for phase in ['small','ex']:
        records=[r for r in plan['models'] if ('EX' in r['pools'] if phase=='ex' else any(x in r['pools'] for x in ['MV','VTAB']))]
        records.sort(key=lambda r:(r['candidate']!='vgg16.torchvision_tv_v1',r['candidate']))
        for record in records:jobs.append((phase,record))
    for i,(phase,record) in enumerate(jobs):
        folder=args.output/phase/record['candidate'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'worker_success.json').exists():continue
        status=dict(job=i+1,total_jobs=len(jobs),phase=phase,candidate=record['candidate'],state='running')
        write_json(args.output/'status.json',status)
        if shutil.disk_usage(args.output).free < plan['minimum_free_gb']*1024**3:raise RuntimeError('disk reserve reached')
        with tempfile.TemporaryDirectory(prefix='weights_',dir=args.output) as cache:
            env=dict(os.environ,HF_HOME=cache,TORCH_HOME=cache,HF_HUB_OFFLINE='0',TRANSFORMERS_OFFLINE='0',
                     HF_TOKEN='',HUGGING_FACE_HUB_TOKEN='',HF_ENDPOINT='https://hf-mirror.com',
                     OPENBLAS_NUM_THREADS=str(plan['cpu_threads']),OMP_NUM_THREADS=str(plan['cpu_threads']))
            command=[sys.executable,str(Path(__file__).resolve()),'--plan',str(args.plan.resolve()),'--output',str(folder.resolve()),'--worker',record['candidate'],'--phase',phase]
            with (folder/'worker.log').open('a') as stream:
                result=subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            status.update(state='failed',returncode=result.returncode)
            write_json(folder/'worker_failure.json',status)
        else:write_json(folder/'worker_success.json',dict(status,state='complete'))
    failures=[p for p in args.output.glob('*/*/worker_failure.json') if not (p.parent/'worker_success.json').exists()]
    write_json(args.output/'status.json',dict(state='finished_with_failures' if failures else 'complete',total_jobs=len(jobs),failed_jobs=len(failures)))


if __name__=='__main__':main()
