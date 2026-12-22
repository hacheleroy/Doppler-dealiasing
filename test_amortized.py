import unittest

import numpy as np
from scipy.special import softmax

from amortized import NUISANCE, V, features, loss_grad, make_bank, observations, sp, teacher


class StudentTests(unittest.TestCase):
    def test_teacher_by_direct_covariance(self):
        y = observations(881, 2)[0]
        score = []
        for u, width, power in NUISANCE:
            cov = sp.components(u, width, power, V)
            quad = (y.conj().T*np.linalg.solve(cov, y.T)).sum(axis=1).real
            score.append(-quad-np.linalg.slogdet(cov)[1][:, None])
        ref = softmax(np.array(score), axis=(0, 1)).sum(axis=0).T
        np.testing.assert_allclose(teacher(y, make_bank()), ref, atol=1e-7)

    def test_phase_invariance(self):
        y = observations(100, 8)[0]
        np.testing.assert_allclose(features(y), features(1j*y), atol=1e-10)

    def test_gradient(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(6, 4))
        p = softmax(rng.normal(size=(6, 3)), axis=1)
        params = [rng.normal(size=s) for s in [(4, 5), 5, (5, 3), 3]]
        directions = [rng.normal(size=w.shape) for w in params]
        _, grads = loss_grad(x, p, params)
        def shifted(eps):
            return loss_grad(x, p, [w+eps*d for w, d in zip(params, directions)])[0]
        expected = (shifted(1e-6)-shifted(-1e-6))/2e-6
        self.assertAlmostEqual(expected, sum((g*d).sum() for g, d in zip(grads, directions)), 6)
