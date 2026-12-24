import unittest
import numpy as np
import torch

from experimental import clocks, corr, estimate, nonconformity
from resolve import C, FC, beamformer


class PacketTests(unittest.TestCase):
    def test_equal_budgets(self):
        for k in (2, 4, 8):
            a, b = clocks(k)
            self.assertEqual(len(a), len(b))
            self.assertEqual(a[-1], b[-1])
            self.assertTrue(np.all(np.diff(b) > 0))

    def test_aliased_pair(self):
        a, b = clocks(2)
        y = np.exp(1j * np.pi * np.array([-0.31, 0.69])[:, None] * np.arange(31))
        np.testing.assert_allclose(y[0, a], y[1, a], atol=1e-12)
        p, x = estimate(y[:, b], torch.nn.Linear(30, 3), 2)
        np.testing.assert_allclose(x, [-0.31, 0.69], atol=0.005)
        for q in p.values():
            np.testing.assert_allclose(q.sum(1), 1.0, atol=1e-6)
        np.testing.assert_allclose(abs(corr(y)), 1.0)

    def test_near_certain(self):
        self.assertAlmostEqual(nonconformity(np.array([[1.0, 1e-20]]))[0, 0] / 1e-20, 1.0)

    def test_gain_and_phase(self):
        gain = np.arange(1.0, 11.0)
        z = 2.25 * C / (2 * FC)
        a = beamformer(np.array([[0, 0, z]]), np.zeros((2, 3)), -0.02, 0.0, gain)
        np.testing.assert_allclose(a @ np.repeat(gain, 2), [1j], atol=1e-6)
