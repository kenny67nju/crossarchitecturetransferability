"""Read-only conference-baseline audit; write evidence only below Journal/results.

Run from any directory: python3 Journal/code/audit_conference_baseline.py
This validates retained results, not extraction from original images.
"""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import subprocess
import sys
import tempfile
import shutil

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'Journal/results/baseline_audit_20261121'
sys.path.insert(0, str(ROOT / 'code'))
from metrics import effective_rank, effective_rank_from_singular_values, compute_subspace_alignment
from final_selection import multi, selections


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checks, observations, inputs = {}, {}, {}

    def read(relative):
        path = ROOT / relative
        inputs[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        return pd.read_csv(path)

    def check(name, condition):
        checks[name] = bool(condition)

    prefix = 'results/p0_vgg_pair_20261104/p0_aggregate_v2/single_preprocess_4096_'
    mv = multi(read(prefix + 'pool132_scores.csv'))
    vt = read('results/camera_ready/vtab_reference_24arch_uncentered/vtab_reference_audit_cells.csv')
    ex = read('results/camera_ready/extended_full_sota_score_complete.csv')
    retained = read(prefix + 'common22.csv').set_index(['pool', 'task']).sort_index()
    rows = []
    for name, data, candidate, rankcol, sacol, ssrcol, expected in [
        ('MV', mv, 'variant', 'rankme', 'sa_k', 'ssr_dagger', 119),
        ('VTAB', vt, 'arch', 'reff_rankme', 'stl10_only_sa', 'stl10_only_ssr', 24),
        ('EX', ex, 'variant', 'rankme', 'sa_k', 'ssr_dagger', 51),
    ]:
        check(name + ':unique candidate/task keys', not data.duplicated([candidate, 'task']).any())
        check(name + ':finite headline columns', np.isfinite(data[[rankcol, sacol, ssrcol, 'lp_acc', 'n_class']]).all().all())
        check(name + ':reference excluded', 'stl10' not in set(data.task))
        supports = [set(g[candidate]) for _, g in data.groupby('task')]
        check(name + ':fixed support', all(s == supports[0] and len(s) == expected for s in supports))
        formula = (np.log(data[rankcol].clip(lower=1e-12)) - np.log(data[sacol].clip(lower=1e-12))) / np.log(data.n_class)
        error = float(np.max(np.abs(formula - data[ssrcol])))
        observations[name + ':max SSR formula error'] = error
        check(name + ':SSR formula within float32 tolerance', error < 2e-6)
        for task, group in data.groupby('task'):
            check(name + '/' + task + ':constant class count', group.n_class.nunique() == 1)
            oracle = float(group.lp_acc.max())
            rows.append(dict(pool=name, task=task, oracle=oracle,
                             rankme_regret=oracle - float(group.loc[group[rankcol].idxmax(), 'lp_acc']),
                             ssr_regret=oracle - float(group.loc[group[ssrcol].idxmax(), 'lp_acc']),
                             random_regret=oracle - float(group.lp_acc.mean())))
    recomputed = pd.DataFrame(rows).set_index(['pool', 'task']).sort_index()
    check('all 22 units independently recomputed', recomputed.index.equals(retained.index))
    for column in ['oracle', 'rankme_regret', 'ssr_regret', 'random_regret']:
        check('22 units:' + column, np.allclose(recomputed[column], retained[column], atol=1e-12, rtol=0))
    recomputed.to_csv(OUT / 'independent_common22.csv')
    # Preserve recorded unit order for exact seeded-bootstrap comparisons.
    ordered = recomputed.reindex(list(zip(read(prefix + 'common22.csv').pool, read(prefix + 'common22.csv').task)))
    differences = np.round((ordered.ssr_regret - ordered.rankme_regret).to_numpy(), 10)
    targets = ordered.index.get_level_values('task')
    names = sorted(set(targets))
    sums = np.array([differences[targets == task].sum() for task in names])
    counts = np.array([(targets == task).sum() for task in names])
    draws = np.random.default_rng(42).integers(len(names), size=(100000, len(names)))
    clustered = sums[draws].sum(1) / counts[draws].sum(1)
    unit = np.random.default_rng(42).choice(differences, size=(100000, len(differences))).mean(1)
    observations['statistics'] = dict(
        means=recomputed[['rankme_regret', 'ssr_regret', 'random_regret']].mean().to_dict(),
        per_pool=recomputed.groupby('pool')[['rankme_regret', 'ssr_regret']].mean().to_dict('index'),
        difference=float(differences.mean()), cluster_ci=np.percentile(clustered, [2.5, 97.5]).tolist(),
        cluster_p=float(2 * min(np.mean(clustered >= 0), np.mean(clustered <= 0))),
        unit_ci=np.percentile(unit, [2.5, 97.5]).tolist(),
        unit_p=float(2 * min(np.mean(unit >= 0), np.mean(unit <= 0))),
        wilcoxon_p=float(wilcoxon(differences, zero_method='wilcox', method='approx', correction=False).pvalue),
    )
    check('cluster p matches manuscript', abs(observations['statistics']['cluster_p'] - .00194) < 1e-12)
    selected = selections(mv)
    saved = read(prefix + 'multi119_selection.csv')
    cols = ['lp_acc', 'regret', 'evaluation_count', 'evaluation_count_reusing_canonical']
    for method, group in selected.groupby('method'):
        expected = saved[saved.method == method].sort_values('task')
        actual = group.sort_values('task')
        check('selection:' + method, np.allclose(actual[cols], expected[cols], atol=1e-12, rtol=0))
    for method in ['stl10_only', 'four_reference_loo', 'five_reference_loo']:
        check(method + ':reference excludes target', all(t not in refs.split(',') for t, refs in zip(vt.task, vt[method + '_references'])))
        formula = (np.log(vt.reff_rankme) - np.log(vt[method + '_sa'].clip(lower=1e-12))) / np.log(vt.n_class)
        check(method + ':formula', np.allclose(formula, vt[method + '_ssr'], atol=1e-12, rtol=0))
        winners = vt.loc[vt.groupby('task')[method + '_ssr'].idxmax()].set_index('task')
        observations[method + ':regret'] = float((vt.groupby('task').lp_acc.max() - winners.lp_acc).mean())
    fspe = read('results/camera_ready/vtab_fspe_24arch_uncentered.csv')
    observations['fspe'] = dict(cells=len(fspe), pooled_sa_rho=float(spearmanr(fspe.sa_k, fspe.frac_spe).statistic),
                              mean_task_lp_rho=float(np.mean([spearmanr(g.frac_spe, g.lp_acc).statistic for _, g in fspe.groupby('task')])))
    fig = read('results/camera_ready_p0_20261104/figure_width_vtab.csv').set_index('arch')
    observations['width_figure'] = dict(input_rows=len(vt), input_tasks=sorted(vt.task.unique()),
                                      matches_seven_task_means=bool(np.allclose(fig.reff, vt.groupby('arch').reff_rankme.mean().reindex(fig.index), atol=1e-12)),
                                      rho=float(spearmanr(fig.reff, fig.d).statistic), manuscript_claimed_tasks=8)
    # Counterexamples: observations rather than assertions that mask known issues.
    h = np.diag([4., 2., 1.])
    observations['rank_scale_counterexample'] = [dict(scale=scale, matrix_api=effective_rank(scale*h),
        svd_api=effective_rank_from_singular_values(np.linalg.svd(scale*h, compute_uv=False))) for scale in [1., 1e-5, 1e-6]]
    a, b = np.diag([3., 1., 1.]), np.diag([3., 2., 1.])
    q, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(3, 3)))
    observations['tied_svd_counterexample'] = dict(before=compute_subspace_alignment(a, b, k=2)['sa_k'],
                                                 after=compute_subspace_alignment(a@q, b@q, k=2)['sa_k'])
    observations['local_feature_npz_count'] = sum(1 for _ in (ROOT/'features').rglob('*.npz'))
    # Exercise the published package in isolation from ignored local repair files.
    commands = [
        ['-m', 'unittest', 'discover', '-s', 'tests', '-v'],
        ['code/build_p0_camera_assets.py'], ['code/figure_sigma_b_flow.py'],
        ['code/summarize_official_disco.py'], ['code/audit_p0_manuscript.py'],
        ['code/audit_dataset_citations.py'], ['code/audit_float_body_references.py'],
    ]
    with tempfile.TemporaryDirectory(prefix='journal_baseline_') as directory:
        release = Path(directory)
        for relative in (ROOT/'RELEASE_FILES.txt').read_text().splitlines():
            if not relative.strip():
                continue
            target = release / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
            inputs[relative] = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        runs = []
        for i, command in enumerate(commands):
            run = subprocess.run([sys.executable, *command], cwd=release, capture_output=True, text=True)
            (OUT/f'release_check_{i+1}.log').write_text(run.stdout + run.stderr)
            runs.append(dict(command=command, returncode=run.returncode, log=f'release_check_{i+1}.log'))
        observations['isolated_release_runs'] = runs
        # Simulate precisely the missing declared dependency, without installing packages.
        probe = """import builtins, sys, numpy as np
sys.path.insert(0, 'code')
from metrics.disco import disco_classification
original = builtins.__import__
def declared_only(name, *args, **kwargs):
    if name == 'sklearn' or name.startswith('sklearn.'):
        raise ModuleNotFoundError('scikit-learn is not declared in requirements.txt')
    return original(name, *args, **kwargs)
builtins.__import__ = declared_only
disco_classification(np.random.default_rng(0).normal(size=(150,192)), np.repeat([0,1,2],50))
"""
        run = subprocess.run([sys.executable, '-c', probe], cwd=release, capture_output=True, text=True)
        (OUT/'disco_declared_dependency_probe.log').write_text(run.stdout + run.stderr)
        observations['disco_without_undeclared_sklearn'] = dict(returncode=run.returncode,
            final_error=run.stderr.strip().splitlines()[-1] if run.stderr else '')
    versions = {}
    for package in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib']:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = 'not installed'
    result = dict(scope='retained-table verification and kernel counterexamples; no raw-feature rerun',
                  python=sys.version, versions=versions, checks=checks, observations=observations, input_sha256=inputs)
    (OUT/'audit_evidence.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(checks=len(checks), failed_checks=[k for k,v in checks.items() if not v],
                         release_runs=observations['isolated_release_runs'], observations={k:v for k,v in observations.items() if k not in ['isolated_release_runs']}), indent=2, ensure_ascii=False))
    if not all(checks.values()) or any(run['returncode'] for run in runs):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
