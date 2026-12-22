import unittest

import numpy as np
from scipy.special import logsumexp, softmax

from benchmark import Acquisition, posterior, simulate
from learn_motion import FINE, U, fit_weights, log_joint, marginal


class MotionTests(unittest.TestCase):
    def test_nested_supports_and_original_posterior(self):
        a = Acquisition()
        np.testing.assert_array_equal(FINE[::16], U)
        np.testing.assert_array_equal(U[::4][1:-1], a.tissue_speeds)
        grid = np.linspace(-2., 2., 41)
        y = sum(simulate(a, [.3, -.55], np.random.default_rng(8)))
        joint = log_joint(a, y, grid, a.tissue_speeds)
        p = marginal(joint, np.ones((1, 3)))
        np.testing.assert_allclose(p[:, 0], posterior(a, y, grid), atol=1e-9)

    def test_weighted_sum(self):
        rng = np.random.default_rng(6)
        joint = rng.normal(size=(4, 5, 7))*10-1e6
        weights = rng.random((2, 5))
        for i, w in enumerate(weights):
            ref = softmax(logsumexp(joint+np.log(w)[None, :, None], axis=1), axis=1)
            np.testing.assert_allclose(marginal(joint, weights)[:, i], ref, atol=1e-10)

    def test_em_increases_penalized_objective(self):
        evidence = np.repeat(np.eye(3)*50, [12, 31, 7], axis=0)
        weights, history = fit_weights(evidence)
        self.assertGreaterEqual(np.min(np.diff(history)), -1e-10)
        np.testing.assert_allclose(weights, np.array([12.5, 31.5, 7.5])/51.5)
