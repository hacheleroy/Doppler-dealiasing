import unittest
import numpy as np
from short_iq import simulate, svd, lag, pencil, target
from short_flow import features, model, sample
import torch


class TestShort(unittest.TestCase):
    def test_alias(self):
        time = np.arange(8)
        f = lambda v: np.exp(1j * np.pi * time * v)
        np.testing.assert_allclose(f(-0.7), f(1.3), atol=2e-14)
        self.assertAlmostEqual(lag(f(1.3)), -0.7)
        self.assertAlmostEqual(float(pencil(f(0.05) * 5 + f(0.65))), 0.65, places=5)

    def test_clutter(self):
        x = np.ones((2, 6, 6, 8), complex)
        np.testing.assert_allclose(svd(x), 0, atol=1e-6)

    def test_no_future(self):
        q, u, b, v, m, d, p = simulate(3, 912, frames=8)
        self.assertTrue(np.all(u[~m] == 0))
        self.assertTrue(np.all(v[~m] == 0))
        a, _ = features(q[..., :4])
        q[..., 4:] = np.nan
        f, _ = features(q[..., :4])
        torch.testing.assert_close(a, f)
        np.testing.assert_allclose(target(v, p, 2), v)
        self.assertTrue(torch.isfinite(sample(model(True), f, 2, 2)).all())

    def test_two(self):
        q = simulate(2, 712, frames=2)[0]
        self.assertTrue(torch.isfinite(features(q)[0]).all())
        self.assertTrue(
            np.allclose(abs(lag(q - q.mean(-1, keepdims=True))), 1, atol=0.001)
        )
