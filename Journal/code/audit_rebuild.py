"""Validate rebuilt artifacts before accepting a complete benchmark result."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from scoring import effective_rank_from_singular_values, ssr_dagger


def digest_array(value):
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def validate_cell(folder, task, phase, info, plan, model_hash):
    cell = json.loads((folder / (task + '.json')).read_text())
    check((cell['candidate'], cell['task'], cell['phase']) == (folder.name, task, phase), 'cell identity')
    check(cell['encoder_state_sha256'] == model_hash, 'encoder hash')
    meta = cell['extraction']
    n, d = meta['shape']
    check(d == info['feature_dim'], 'feature width')
    requested = plan['ex_samples'] if phase == 'ex' else plan['small_samples']
    expected_n = min(requested, meta['dataset_size']) if requested else meta['dataset_size']
    check(n == expected_n, 'sample count')
    expected_ids = (np.random.default_rng(plan['sample_seed']).choice(meta['dataset_size'], n, replace=False)
                    if requested else np.arange(n))
    check(np.array_equal(meta['sample_indices'], expected_ids), 'sample selection')
    check(digest_array(expected_ids) == meta['sample_indices_sha256'], 'sample hash')
    geometry = cell['geometry']
    check(not geometry['ambiguous'], 'ambiguous subspace')
    for side in ('target_boundary', 'reference_boundary'):
        check(not geometry[side]['ambiguous'], side)
    k = min(plan['k'], n, d, plan['reference_samples'])
    check(geometry['k_used'] == k, 'subspace dimension')
    check(np.isfinite(cell['sa_k']) and 0 <= cell['sa_k'] <= 1, 'alignment range')
    check(cell['sa_k'] == geometry['sa_k'], 'alignment record')
    with np.load(folder / (task + '_analysis.npz'), allow_pickle=False) as analysis:
        s = analysis['singular_values']
        y = analysis['labels']
        tr, te = analysis['train_indices'], analysis['test_indices']
        pred = analysis['test_predictions']
        check(len(y) == n and digest_array(y) == meta['label_sha256'], 'label hash/count')
        check(np.all(np.isfinite(s)) and np.all(s >= 0) and np.all(np.diff(s) <= 0), 'spectrum')
        check(len(s) == min(n, d), 'spectrum length')
        check(np.isclose(effective_rank_from_singular_values(s), cell['reff'], rtol=1e-12), 'effective rank')
        check(np.isclose(ssr_dagger(cell['reff'], cell['sa_k'], len(np.unique(y))), cell['ssr_dagger'], rtol=1e-12), 'SSR')
        (expected_tr, expected_te), = StratifiedShuffleSplit(n_splits=1, test_size=.2, random_state=plan['lp_seed']).split(np.zeros(n), y)
        check(np.array_equal(tr, expected_tr) and np.array_equal(te, expected_te), 'probe split')
        check(pred.shape == y[te].shape and np.isin(pred, np.unique(y)).all(), 'probe predictions')
        check(np.isclose(np.mean(pred == y[te]), cell['lp_acc'], rtol=0, atol=1e-15), 'probe accuracy')
        vectors = analysis['right_vectors']
        check(vectors.shape == (min(plan['k'] + 1, n, d), d), 'saved subspace shape')
        check(np.allclose(vectors @ vectors.T, np.eye(len(vectors)), atol=1e-8), 'subspace orthogonality')
        if phase == 'small':
            with np.load(folder / (task + '_features.npz'), allow_pickle=False) as features:
                check(features['H'].shape == (n, d), 'feature shape')
                check(digest_array(features['H']) == meta['feature_sha256'], 'feature hash')
                check(np.array_equal(features['y'], y), 'feature labels')
    return cell


def audit(plan, run):
    plan_hash = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    errors, warnings, sampling = [], [], {}
    checked_cells = 0
    checked_phases = 0
    near_boundaries = []
    for model in plan['models']:
        for phase in ('small', 'ex'):
            pools = {p: i for p, i in model['pools'].items() if (p == 'EX') == (phase == 'ex')}
            if not pools:
                continue
            folder = run / phase / model['candidate']
            try:
                success = json.loads((folder / 'worker_success.json').read_text())
                check(success['state'] == 'complete', 'worker completion')
                metadata = json.loads((folder / 'model.json').read_text())
                check(metadata['plan_sha256'] == plan_hash, 'plan provenance')
                check(metadata['resolved'] == model['resolved'], 'checkpoint provenance')
                check(metadata['protocol'] == plan['protocol'], 'protocol provenance')
                check((metadata['candidate'], metadata['phase']) == (model['candidate'], phase), 'model identity')
                reference = json.loads((folder / 'reference.json').read_text())
                with np.load(folder / 'reference.npz', allow_pickle=False) as z:
                    check(digest_array(z['H']) == reference['feature_sha256'], 'reference feature hash')
                    check(digest_array(z['y']) == reference['label_sha256'], 'reference label hash')
                checked_phases += 1
            except Exception as exc:
                errors.append(dict(candidate=model['candidate'], phase=phase, error=str(exc)))
                continue
            tasks = sorted({t for info in pools.values() for t in info['tasks']})
            for task in tasks:
                try:
                    infos = [i for i in pools.values() if task in i['tasks']]
                    check(len({i['feature_dim'] for i in infos}) == 1, 'pool feature dimensions disagree')
                    cell = validate_cell(folder, task, phase, infos[0], plan, metadata['encoder_state_sha256'])
                    key = (phase, task)
                    fingerprint = (cell['extraction']['sample_indices_sha256'], cell['extraction']['label_sha256'])
                    check(sampling.setdefault(key, fingerprint) == fingerprint, 'samples differ between candidates')
                    checked_cells += 1
                    if cell['lp_warnings']:
                        warnings.append(dict(candidate=model['candidate'], phase=phase, task=task, warnings=cell['lp_warnings']))
                    if any(cell['geometry'][s]['near_boundary'] for s in ('target_boundary', 'reference_boundary')):
                        near_boundaries.append(dict(candidate=model['candidate'], phase=phase, task=task))
                except Exception as exc:
                    errors.append(dict(candidate=model['candidate'], phase=phase, task=task, error=str(exc)))
    return dict(passed=not errors and not warnings, checked_unique_cells=checked_cells,
                checked_model_phases=checked_phases, errors=errors, lp_warnings=warnings,
                near_boundaries=near_boundaries,
                limits='EX full feature matrices are not retained; their saved spectra, labels, splits, predictions and provenance are audited.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    result = audit(json.loads((args.run / 'resolved_plan.json').read_text()), args.run)
    (args.run / 'integrity_audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)
