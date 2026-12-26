import unittest
import numpy as np
import torch
from spectrum_flow import Flow, target, transform, spectrum, draw, scores


class Density(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(784)
        self.y = g.normal(size=(6, 32)) + 1j * g.normal(size=(6, 32))

    def test_prefix_independence(self):
        y = self.y.copy()
        y[:, :4] += 100
        np.testing.assert_allclose(target(self.y), target(y))

    def test_transform(self):
        p = target(self.y)
        np.testing.assert_allclose(spectrum(transform(p)), p)
        np.testing.assert_allclose(target(3j * self.y + 50), p)

    def test_inverse(self):
        torch.manual_seed(55)
        net = Flow().double()
        with torch.no_grad():
            for m in net.blocks:
                m[-1].weight.normal_(std=0.04)
        x = torch.randn(6, 65, dtype=torch.float64)
        y = torch.randn(6, 26, dtype=torch.float64)
        z, u = net(y, x)
        v, w = net(z, x, True)
        torch.testing.assert_close(v, y)
        torch.testing.assert_close(w, -u)

    def test_probability(self):
        p = draw(Flow(), np.ones((4, 65)), np.random.default_rng(973), 32)
        np.testing.assert_allclose(p.sum(-1), 1)
        self.assertTrue(np.all(p > 0))

    def test_score(self):
        p = target(self.y)
        out = scores(np.repeat(p[:, None], 6, 1), p)
        self.assertAlmostEqual(out["coverage"], 1)
        self.assertAlmostEqual(out["energy"], 0)
