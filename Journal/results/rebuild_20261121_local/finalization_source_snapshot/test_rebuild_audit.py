import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from audit_rebuild import audit, digest_array
from scoring import decompose, score_features


class RebuildAuditTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name)
        self.folder = self.run / 'small' / 'fixture'
        self.folder.mkdir(parents=True)
        self.plan = dict(protocol='fixture', k=2, small_samples=20, ex_samples=0,
                         sample_seed=42, lp_seed=0, reference_samples=20,
                         models=[dict(candidate='fixture', resolved={'fixture': True},
                                      pools={'MV': dict(feature_dim=4, tasks=['task'])})])
        h = np.random.default_rng(5).normal(size=(20, 4)).astype(np.float32)
        y = np.tile([0, 1], 10)
        ids = np.random.default_rng(42).choice(20, 20, replace=False)
        meta = dict(shape=[20, 4], dataset_size=20, sample_indices=ids.tolist(),
                    sample_indices_sha256=digest_array(ids), feature_sha256=digest_array(h),
                    label_sha256=digest_array(y))
        self.write('model.json', dict(candidate='fixture', phase='small', protocol='fixture',
                   encoder_state_sha256='fixture', resolved={'fixture': True},
                   plan_sha256=hashlib.sha256(json.dumps(self.plan, sort_keys=True).encode()).hexdigest()))
        self.write('worker_success.json', {'state': 'complete'})
        self.write('reference.json', meta)
        np.savez(self.folder / 'reference.npz', H=h, y=y)
        spectrum = decompose(h)
        scores = score_features(h, h, n_class=2, k=2)
        geometry = {k: v for k, v in scores.items() if k not in ('reff', 'ssr_dagger')}
        (tr, te), = StratifiedShuffleSplit(n_splits=1, test_size=.2, random_state=0).split(h, y)
        self.analysis = dict(singular_values=spectrum.singular_values, right_vectors=spectrum.right_vectors[:3],
                             labels=y, train_indices=tr, test_indices=te, test_predictions=y[te].copy())
        np.savez(self.folder / 'task_analysis.npz', **self.analysis)
        np.savez(self.folder / 'task_features.npz', H=h, y=y)
        self.write('task.json', dict(candidate='fixture', phase='small', task='task',
                   encoder_state_sha256='fixture', extraction=meta, geometry=geometry,
                   reff=scores['reff'], sa_k=scores['sa_k'], ssr_dagger=scores['ssr_dagger'],
                   lp_acc=1.0, lp_warnings=[]))

    def write(self, filename, value):
        (self.folder / filename).write_text(json.dumps(value))

    def test_consistent_artifacts_pass(self):
        result = audit(self.plan, self.run)
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['checked_unique_cells'], 1)

    def test_prediction_corruption_blocks_acceptance(self):
        self.analysis['test_predictions'][0] = 1 - self.analysis['test_predictions'][0]
        np.savez(self.folder / 'task_analysis.npz', **self.analysis)
        result = audit(self.plan, self.run)
        self.assertFalse(result['passed'])
        self.assertEqual(result['errors'][0]['error'], 'probe accuracy')

    def test_missing_features_block_acceptance(self):
        (self.folder / 'task_features.npz').unlink()
        result = audit(self.plan, self.run)
        self.assertFalse(result['passed'])
        self.assertIn('task_features.npz', result['errors'][0]['error'])

    def test_changed_plan_blocks_acceptance(self):
        self.plan['sample_seed'] = 43
        result = audit(self.plan, self.run)
        self.assertFalse(result['passed'])
        self.assertEqual(result['errors'][0]['error'], 'plan provenance')


if __name__ == '__main__':
    unittest.main()
