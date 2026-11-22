"""Hash-verified paired scoring experiment on existing target/reference caches.

This pilot replaces only manifest-listed rows. Its aggregate is explicitly a
partial replacement sensitivity; it is never described as full-pool rescoring.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits
from scoring import (decompose, effective_rank_from_singular_values,
                     alignment_from_spectra, effective_rank, ssr_dagger, PROTOCOL)

JOURNAL = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    plan = json.loads(args.manifest.read_text())
    legacy = module('legacy_reff', JOURNAL/'baseline/reff.py')
    disco = module('legacy_disco', JOURNAL/'baseline/disco.py')
    frozen = pd.read_csv(JOURNAL/'baseline/pool132_scores.csv')
    baseline_common = pd.read_csv(JOURNAL/'baseline/common22.csv')
    environment = dict(started_utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
                       platform=platform.platform(), protocol=PROTOCOL, threads=args.threads,
                       manifest_sha256=sha(args.manifest), manifest=plan,
                       code_sha256={p.name:sha(p) for p in (JOURNAL/'code').glob('*.py')},
                       baseline_sha256={p.name:sha(p) for p in (JOURNAL/'baseline').glob('*') if p.is_file()})
    (args.output/'environment.json').write_text(json.dumps(environment, indent=2))
    packages = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
    (args.output/'requirements.lock.txt').write_text(packages)
    results, errors, ref_cache = [], [], {}
    with threadpool_limits(limits=args.threads):
        for row in plan['cells']:
            started = time.monotonic()
            label = row['variant'] + '/' + row['task']
            print('START ' + label, flush=True)
            try:
                for role in ['target', 'reference']:
                    if sha(row[role]['path']) != row[role]['sha256']:
                        raise ValueError('cache hash mismatch: ' + role)
                with np.load(row['target']['path'], allow_pickle=False) as z:
                    h = z['H'] if 'H' in z else z['features']
                    y = z['y'] if 'y' in z else z['labels']
                ref_path = row['reference']['path']
                if ref_path not in ref_cache:
                    with np.load(ref_path, allow_pickle=False) as z:
                        r = z['H'] if 'H' in z else z['features']
                    ref_cache[ref_path] = decompose(r)
                target = decompose(h)
                geometry = alignment_from_spectra(target, ref_cache[ref_path], k=plan['k'])
                rank = effective_rank_from_singular_values(target.singular_values)
                old_rank = legacy.effective_rank(h)
                recorded = frozen[(frozen.variant == row['variant']) & (frozen.task == row['task'])]
                if len(recorded) != 1:
                    raise ValueError('baseline key must be unique')
                old = recorded.iloc[0]
                if len(np.unique(y)) != int(old.n_class):
                    raise ValueError('cache class count disagrees with baseline')
                new_ssr = ssr_dagger(rank, geometry['sa_k'], old.n_class)
                # Recorded-score agreement verifies this pilot cache against its source.
                matched = bool(np.isclose(rank, old.reff, rtol=1e-5, atol=1e-7)
                               and np.isclose(geometry['sa_k'], old.sa_k, rtol=1e-5, atol=1e-7))
                item = dict(variant=row['variant'], task=row['task'], shape=list(h.shape),
                            source_dtype=str(h.dtype), reff_recorded=float(old.reff),
                            reff_legacy_public=old_rank, reff_revised=rank,
                            sa_recorded=float(old.sa_k), sa_revised=geometry['sa_k'],
                            ssr_recorded=float(old.ssr_dagger), ssr_revised=new_ssr,
                            source_scores_match=matched, geometry=geometry, scales=[])
                # Actual re-SVD on differently scaled arrays; keep changes to amplitudes only.
                for scale in plan['scales']:
                    scaled = h.astype(np.float64) * scale
                    item['scales'].append(dict(scale=scale, revised=effective_rank(scaled),
                                               legacy_public=legacy.effective_rank(scaled)))
                if not all(np.isclose(v['revised'], rank, rtol=1e-10, atol=1e-10) for v in item['scales']):
                    raise ValueError('revised rank fails real-cache scale check')
                # One real target exercises the default PCA128 G8 path and its recorded score.
                if not results:
                    ds = disco.disco_classification(h,y,return_details=True)
                    item['disco_default'] = dict(score=ds.score, recorded=float(old.disco_official_g8),
                                                 absolute_delta=abs(ds.score-float(old.disco_official_g8)),
                                                 components=ds.group_bounds[-1][1])
                item['seconds'] = time.monotonic() - started
                encoded = json.dumps(item)
                with (args.output/'cells.jsonl').open('a') as stream:
                    stream.write(encoded+'\n')
                results.append(item)
                print('DONE ' + label + ' %.1fs' % item['seconds'], flush=True)
            except Exception as exc:
                errors.append(dict(cell=label, error=repr(exc)))
                print('ERROR ' + label + ': ' + repr(exc), flush=True)
    report = dict(scope='VGG-only partial replacement sensitivity; other candidates and VTAB/EX frozen',
                  expected_cells=len(plan['cells']), completed_cells=len(results), errors=errors,
                  all_sources_match=bool(results and all(x['source_scores_match'] for x in results)),
                  max_reff_delta=max((abs(x['reff_revised']-x['reff_recorded']) for x in results), default=None),
                  max_sa_delta=max((abs(x['sa_revised']-x['sa_recorded']) for x in results), default=None))
    # No incomplete-support results or failed provenance checks are aggregated.
    if not errors and len(results) == len(plan['cells']) and report['all_sources_match']:
        amended = frozen.copy()
        for row in results:
            mask = (amended.variant == row['variant']) & (amended.task == row['task'])
            amended.loc[mask, ['reff','rankme','sa_k','ssr_dagger']] = [row['reff_revised'],row['reff_revised'],row['sa_revised'],row['ssr_revised']]
        counts=amended.groupby('arch').variant.nunique()
        subset=amended[amended.arch.isin(counts[counts>=2].index)]
        assert subset.variant.nunique()==119 and (subset.groupby('task').size()==119).all()
        comparison=[]; common=baseline_common.copy()
        for task,g in subset.groupby('task'):
            oldg=frozen[(frozen.task==task)&frozen.variant.isin(g.variant)]
            for metric,col in [('rankme','rankme_regret'),('ssr_dagger','ssr_regret')]:
                winner=g.loc[g[metric].idxmax()]
                previous=oldg.loc[oldg[metric].idxmax()]
                regret=float(g.lp_acc.max()-winner.lp_acc)
                common.loc[(common.pool=='MV')&(common.task==task),col]=regret
                comparison.append(dict(task=task,method=metric,old_variant=previous.variant,new_variant=winner.variant,
                                       old_regret=float(oldg.lp_acc.max()-previous.lp_acc),new_regret=regret))
        pd.DataFrame(comparison).to_csv(args.output/'selection_comparison.csv',index=False)
        common.to_csv(args.output/'partial_replacement_common22.csv',index=False)
        diff=np.round((common.ssr_regret-common.rankme_regret).to_numpy(),10)
        names=sorted(common.task.unique())
        sums=np.array([diff[common.task==t].sum() for t in names])
        counts=np.array([(common.task==t).sum() for t in names])
        draws=np.random.default_rng(42).integers(len(names),size=(100000,len(names)))
        boot=sums[draws].sum(1)/counts[draws].sum(1)
        report['partial_replacement']=dict(rankme_regret=float(common.rankme_regret.mean()),ssr_regret=float(common.ssr_regret.mean()),
            paired_difference=float(diff.mean()),cluster_ci=np.percentile(boot,[2.5,97.5]).tolist(),
            cluster_p=float(2*min(np.mean(boot>=0),np.mean(boot<=0))),
            wilcoxon_p=float(wilcoxon(diff,zero_method='wilcox',method='approx',correction=False).pvalue),
            changed_selections=sum(x['old_variant']!=x['new_variant'] for x in comparison))
    (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if errors or not report['all_sources_match']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
