"""Audited auxiliary experiments on immutable clean-rebuild feature caches.

Never writes to the source run. Reference subsampling is explicitly conditional
on its fixed 1000-image cache. All default settings remain frozen.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from scoring import decompose, alignment_from_spectra, effective_rank_from_singular_values
from disco_aux import disco_classification


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def uid(h):
    if len(h) > 500:
        h = h[np.random.default_rng(42).choice(len(h), 500, replace=False)]
    distances, _ = NearestNeighbors(n_neighbors=3).fit(h).kneighbors(h)
    ratios = distances[:, 2] / np.maximum(distances[:, 1], 1e-9)
    ratios = ratios[ratios > 1.001]
    if len(ratios) < 5:
        raise ValueError('Insufficient neighbors for UID')
    f = np.arange(1, len(ratios) + 1) / (len(ratios) + 1)
    return float(-np.log1p(-f).sum() / np.log(ratios).sum())


def covariance_scores(h, y, ridge):
    """Exact low-rank solves for total-covariance H and historical Fisher.

    B.T B is between-class covariance; W.T W is within-class covariance.
    H=tr((W.T W+B.T B+ridge I)^-1 B.T B).
    Fisher uses only W.T W in the denominator, as the legacy code did.
    """
    h = np.asarray(h, dtype=np.float64)
    classes, counts = np.unique(y, return_counts=True)
    means = np.array([h[y == c].mean(0) for c in classes])
    b = (means - h.mean(0)) * np.sqrt(counts / len(h))[:, None]
    w = np.empty_like(h)
    for i, c in enumerate(classes):
        w[y == c] = (h[y == c] - means[i]) / np.sqrt(len(h))
    # Woodbury identity; never form a 4096-by-4096 covariance.
    cross = b @ w.T
    system = w @ w.T
    system.flat[::len(system) + 1] += ridge
    m = (b @ b.T - cross @ cho_solve(cho_factor(system), cross.T)) / ridge
    m = (m + m.T) / 2
    eigenvalues = np.linalg.eigvalsh(m)
    if eigenvalues.min() < -1e-6 * max(1., eigenvalues.max()):
        raise ValueError('unstable covariance solve')
    eigenvalues = np.maximum(eigenvalues, 0)
    return dict(ridge_hscore=float(np.sum(eigenvalues / (1 + eigenvalues))),
                legacy_fisher=float(np.sum(eigenvalues)))


def load_cache(folder, task, evidence):
    reference = task == 'stl10'
    meta_path = folder / ('reference.json' if reference else task + '.json')
    record = json.loads(meta_path.read_text())
    meta = record if reference else record['extraction']
    path = folder / ('reference.npz' if reference else task + '_features.npz')
    with np.load(path, allow_pickle=False) as z:
        h, y = z['H'], z['y']
    if array_sha(h) != meta['feature_sha256'] or array_sha(y) != meta['label_sha256']:
        raise ValueError('feature or label hash mismatch: ' + str(path))
    evidence[task] = dict(feature_sha256=meta['feature_sha256'],
                          label_sha256=meta['label_sha256'], record_sha256=sha(meta_path))
    return h.astype(np.float64), y, record


def run_model(source, output, model, protocol, protocol_sha):
    start = time.monotonic()
    candidate = model['candidate']
    folder = source / 'small' / candidate
    target = output / 'models' / (candidate + '.json')
    if target.exists():
        old = json.loads(target.read_text())
        if old['protocol_sha256'] != protocol_sha or old['model_sha256'] != sha(folder/'model.json'):
            raise ValueError('resume input mismatch')
        return candidate, 'resumed'
    with threadpool_limits(limits=protocol['threads_per_worker']):
        evidence = {}
        h_ref, _, _ = load_cache(folder, 'stl10', evidence)
        ref = decompose(h_ref)
        is_vtab = 'VTAB' in model['pools']
        tasks = sorted({t for p, info in model['pools'].items() if p != 'EX' for t in info['tasks']})
        refs = {'stl10': ref}
        if is_vtab:
            for task in sorted({t for names in protocol['reference_sets'].values() for t in names} - {'stl10'}):
                h, _, _ = load_cache(folder, task, evidence)
                refs[task] = decompose(h)
        subsamples = {}
        if is_vtab:
            for size in protocol['reference_sizes']:
                for seed in (protocol['reference_subsample_seeds'] if size < len(h_ref) else [0]):
                    ids = np.random.default_rng(seed).permutation(len(h_ref))[:size]
                    subsamples[(size, seed)] = (decompose(h_ref[ids]) if size < len(h_ref) else ref, ids)
        cells, k_rows, reference_rows, sample_rows, geometry_notes = [], [], [], [], []
        for task in tasks:
            h, y, base = load_cache(folder, task, evidence)
            target_spec = refs.get(task)
            if target_spec is None:
                target_spec = decompose(h)
            reff = effective_rank_from_singular_values(target_spec.singular_values)
            geom = alignment_from_spectra(target_spec, ref, k=20)
            if not np.isclose(reff, base['reff'], rtol=1e-12) or not np.isclose(geom['sa_k'], base['sa_k'], atol=1e-12, rtol=1e-12):
                raise ValueError('default scorer differs from frozen run')
            log_r = np.log(reff)
            row = dict(candidate=candidate, task=task, feature_dim=h.shape[1], n_class=len(np.unique(y)),
                       lp_acc=base['lp_acc'], reff=reff, sa_k=geom['sa_k'], ssr=base['ssr_dagger'])
            row.update(covariance_scores(h, y, protocol['covariance_ridge']))
            row['uid'] = uid(h)
            row['rankme_uid'] = float(log_r / row['uid'])
            for groups in (6, 8):
                row['disco_g%d' % groups] = float(disco_classification(h, y, n_groups=groups))
            for cap in protocol['truncation_caps']:
                row['trunc%d' % cap] = effective_rank_from_singular_values(target_spec.singular_values[:cap])
            cells.append(row)
            for k in protocol['small_pool_k']:
                g = alignment_from_spectra(target_spec, ref, k=k)
                k_rows.append(dict(candidate=candidate, task=task, k=k, sa=g['sa_k'], score=float(log_r-np.log(max(g['sa_k'],1e-12)))))
                geometry_notes.append(dict(task=task, setting='k%d' % k, **g))
            if is_vtab:
                alignments = {name: alignment_from_spectra(target_spec, spectrum, k=20)
                              for name, spectrum in refs.items() if name != task}
                for name, names in protocol['reference_sets'].items():
                    used = [n for n in names if n != task]
                    sa = float(np.median([alignments[n]['sa_k'] for n in used]))
                    reference_rows.append(dict(candidate=candidate, task=task, setting=name,
                                               references=used, sa=sa, score=float(log_r-np.log(max(sa,1e-12)))))
                for name, g in alignments.items():
                    geometry_notes.append(dict(task=task, setting='reference_'+name, **g))
                for (size, seed), (sample_ref, ids) in subsamples.items():
                    g = alignment_from_spectra(target_spec, sample_ref, k=20)
                    sample_rows.append(dict(candidate=candidate, task=task, size=size, seed=seed,
                                            reference_indices_sha256=array_sha(ids), score=float(log_r-np.log(max(g['sa_k'],1e-12)))))
                    geometry_notes.append(dict(task=task, setting='size%d_seed%d' % (size,seed), **g))
                classes, counts = np.unique(y, return_counts=True)
                means = np.array([h[y == c].mean(0) for c in classes]) - h.mean(0)
                weighted = means * np.sqrt(counts / len(y))[:, None]
                row['fspe'] = float(np.clip(1-np.sum((weighted @ ref.right_vectors[:20].T)**2)/np.sum(weighted**2),0,1))
            print('DONE', candidate, task, round(time.monotonic()-start,1), flush=True)
        save(target, dict(protocol_sha256=protocol_sha, model_sha256=sha(folder/'model.json'),
                          candidate=candidate, source_evidence=evidence, cells=cells, k_rows=k_rows,
                          reference_rows=reference_rows, sample_rows=sample_rows,
                          geometry_notes=geometry_notes, seconds=time.monotonic()-start))
    return candidate, 'complete'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'models').mkdir(exist_ok=True)
    protocol = json.loads(args.protocol.read_text())
    plan = json.loads((args.source/'resolved_plan.json').read_text())
    assert plan['protocol'] == protocol['source_protocol']
    assert json.loads((args.source/'integrity_audit.json').read_text())['passed']
    assert json.loads((args.source/'coverage_summary.json').read_text())['complete']
    provenance = dict(protocol=protocol, source_plan_sha256=sha(args.source/'resolved_plan.json'),
                      code_sha256={name:sha(Path(__file__).with_name(name)) for name in ['auxiliary_rebuild.py','scoring.py','disco_aux.py']})
    protocol_sha = hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest()
    frozen = args.output/'protocol.json'
    if frozen.exists() and json.loads(frozen.read_text()) != provenance:
        raise ValueError('protocol/source changed: use a new output directory')
    save(frozen, provenance)
    models = [m for m in plan['models'] if any(pool != 'EX' for pool in m['pools'])]
    failures = []
    def status(state):
        save(args.output/'status.json', dict(state=state, updated_utc=datetime.now(timezone.utc).isoformat(),
             models_expected=len(models), models_completed=len(list((args.output/'models').glob('*.json'))), failures=failures))
    status('running')
    with ProcessPoolExecutor(max_workers=protocol['workers']) as executor:
        jobs = {executor.submit(run_model,args.source,args.output,m,protocol,protocol_sha):m['candidate'] for m in models}
        for future in as_completed(jobs):
            try:
                print(future.result(), flush=True)
            except Exception:
                failure = dict(candidate=jobs[future], traceback=traceback.format_exc())
                failures.append(failure)
                print(json.dumps(failure), flush=True)
            status('running')
    status('complete' if not failures else 'needs_attention')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
