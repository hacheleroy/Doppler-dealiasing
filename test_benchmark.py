import unittest

import numpy as np
from scipy.special import softmax, logsumexp

from benchmark import Acquisition, GRID, SEED, kasai, posterior, simulate


class SignalTests(unittest.TestCase):
    def test_dense_complex_gaussian(self):
        # Independent direct covariance solve, including determinants.
        a = Acquisition(n=8, tissue_db=15)
        grid = np.array([-.932, -.100, .400, .812])
        y = sum(simulate(a, grid, np.random.default_rng(42)))
        terms = []
        for v in grid:
            q = a.phasor(v)
            single = []
            for u in a.tissue_speeds:
                t = a.phasor(u)
                cov = (a.blood * np.outer(q, q.conj()) +
                       10**(a.tissue_db/10) * np.outer(t, t.conj()) +
                       10**(-a.snr_db/10) * np.eye(a.n))
                quad = np.sum(y.conj() * np.linalg.solve(cov, y.T).T, axis=1)
                single.append(-quad.real - np.linalg.slogdet(cov)[1])
            terms.append(logsumexp(single, axis=0))
        expected = softmax(np.stack(terms, axis=1), axis=1)
        np.testing.assert_allclose(posterior(a, y, grid), expected, atol=1e-10)

    def test_timing_and_residual_alias(self):
        for prfs, period in [((4000,), .616), ((4000, 5000), 3.08),
                              ((4000, 4500), 5.544)]:
            a = Acquisition(prfs=prfs)
            np.testing.assert_allclose(a.phasor(-.14), a.phasor(-.14+period), atol=1e-12)
            y = sum(simulate(a, [.3], np.random.default_rng(SEED)))
            p = posterior(a, y, np.array([.3, .3-period]))
            np.testing.assert_allclose(p, .5, atol=1e-8)

    def test_kasai_sign_and_wrap(self):
        for prfs in [(4000,), (4000, 4500)]:
            a = Acquisition(prfs=prfs)
            np.testing.assert_allclose(kasai(a, a.phasor([-.15, .12, .4])),
                                       [-.15, .12, -.216], atol=1e-12)

    def test_matched_synthesis(self):
        a = Acquisition(n=4)
        b, t, e = simulate(a, np.zeros(30000), np.random.default_rng(24))
        np.testing.assert_allclose(b.T @ b.conj()/len(b), a.blood, atol=.02)
        self.assertAlmostEqual(np.mean(abs(t)**2)/1000, 1., delta=.02)
        self.assertAlmostEqual(np.mean(abs(e)**2), .01, delta=.0002)

    def test_extreme_tissue(self):
        a = Acquisition(tissue_db=60)
        y = sum(simulate(a, [.12, -1.], np.random.default_rng(90)))
        p = posterior(a, y)
        self.assertTrue(np.all(np.isfinite(p)) and np.all(p >= 0))
        np.testing.assert_allclose(p.sum(axis=1), 1., atol=1e-9)
        self.assertEqual(p.shape, (2, len(GRID)))
