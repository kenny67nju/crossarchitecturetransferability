import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from auxiliary_rebuild import covariance_scores


class CovarianceIdentityTest(unittest.TestCase):
    def test_dual_scores_equal_direct_covariances(self):
        for n,d in [(40,9),(18,31)]:
            rng=np.random.default_rng(7)
            h=rng.normal(size=(n,d)); y=np.arange(n)%3; ridge=1e-4
            means=np.array([h[y==c].mean(0) for c in range(3)])
            w=h-means[y]; b=means[y]-h.mean(0)
            within=w.T@w/n; between=b.T@b/n
            expected_f=np.trace(np.linalg.solve(within+ridge*np.eye(d),between))
            expected_h=np.trace(np.linalg.solve(within+between+ridge*np.eye(d),between))
            out=covariance_scores(h,y,ridge)
            self.assertAlmostEqual(out['legacy_fisher']/expected_f,1.,places=8)
            self.assertAlmostEqual(out['ridge_hscore']/expected_h,1.,places=8)


if __name__=='__main__': unittest.main()
