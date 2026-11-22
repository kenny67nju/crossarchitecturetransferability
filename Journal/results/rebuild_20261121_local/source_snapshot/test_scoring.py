import importlib.util
import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'Journal/code'))
from scoring import (effective_rank, effective_rank_from_singular_values, decompose,
                     alignment_from_spectra, score_features, AmbiguousSubspaceError)


class ScoringTest(unittest.TestCase):
    def test_rank_scale_invariance(self):
        expected = np.exp(-sum(p*np.log(p) for p in [4/7, 2/7, 1/7]))
        for scale in [1e-200, 1e-6, 1e-5, 1, 1e200]:
            self.assertAlmostEqual(effective_rank(np.diag([4.,2.,1.])*scale), expected)
            self.assertAlmostEqual(effective_rank_from_singular_values(np.array([4.,2.,1.])*scale), expected)

    def test_invalid_inputs(self):
        for h in [np.zeros((3,3)), np.zeros((0,3)), np.array([[np.nan]]), np.ones(3)]:
            with self.assertRaises(ValueError):
                effective_rank(h)

    def test_joint_rotation_and_independent_scaling(self):
        rng = np.random.default_rng(42)
        a, b = rng.normal(size=(21,8)), rng.normal(size=(18,8))
        q, _ = np.linalg.qr(rng.normal(size=(8,8)))
        x = score_features(a,b,10,k=3)
        y = score_features(a@q*1e-100,b@q*1e100,10,k=3)
        for field in ['reff','sa_k','ssr_dagger']:
            self.assertAlmostEqual(x[field], y[field])

    def test_tied_boundary_is_rejected(self):
        a,b = np.diag([3.,1.,1.]), np.diag([3.,2.,1.])
        q,_ = np.linalg.qr(np.random.default_rng(42).normal(size=(3,3)))
        for x,y in [(a,b),(a@q,b@q)]:
            with self.assertRaises(AmbiguousSubspaceError):
                score_features(x,y,10,k=2)

    def test_rank_deficient_nullspace_rejected(self):
        with self.assertRaises(AmbiguousSubspaceError):
            score_features(np.diag([3.,0.,0.]),np.diag([2.,1.,0.]),k=2)

    def test_full_ambient_subspace_is_unique(self):
        result=score_features(np.eye(3),np.eye(3),k=3)
        self.assertAlmostEqual(result['sa_k'],1.)

    def test_near_tie_flagged_without_changing_k(self):
        a=decompose(np.diag([3.,1.+1e-7,1.]))
        b=decompose(np.diag([3.,2.,1.]))
        result=alignment_from_spectra(a,b,k=2)
        self.assertTrue(result['target_boundary']['near_boundary'])
        self.assertEqual(result['k_used'],2)

    def test_optional_class_count_only_scales(self):
        a,b=np.diag([3.,2.,1.]),np.diag([2.,3.,1.])
        plain=score_features(a,b,k=1)
        scaled=score_features(a,b,10,k=1)
        self.assertAlmostEqual(plain['ssr_dagger']/np.log(10),scaled['ssr_dagger'])

    def test_results_are_json_serializable(self):
        result=score_features(np.diag([3.,2.,1.]),np.diag([2.,3.,1.]),10,k=1)
        self.assertEqual(json.loads(json.dumps(result))['ambiguous'],False)

    def test_default_disco_pca_path(self):
        source=ROOT/'Journal/baseline/disco.py'
        spec=importlib.util.spec_from_file_location('conference_disco',source)
        mod=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=mod
        spec.loader.exec_module(mod)
        rng=np.random.default_rng(7)
        h=rng.normal(size=(150,192)); y=np.repeat(np.arange(3),50)
        result=mod.disco_classification(h,y,return_details=True)
        self.assertTrue(np.isfinite(result.score))
        self.assertTrue(0 <= result.score <= 1)
        self.assertEqual(result.group_bounds[-1][1],128)
        self.assertAlmostEqual(result.spectral_ratios.sum(),1.)


if __name__ == '__main__':
    unittest.main()
