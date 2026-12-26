import unittest
import numpy as np
from generative import OP, distribution, generate, means, js, spectra
from packet_posterior import infer
from identifiability import estimate, sample, UNIFORM, IRREGULAR, DRIFT, ORDERS


class GenerativeTests(unittest.TestCase):
    def setUp(self):
        self.y = np.array([[1 + 0.5j, 0.7j, -1j, -0.25], [1.0, 2.0, 3.0, 1j]])

    def test_prefix(self):
        with self.assertRaises(ValueError):
            distribution(self.y[:, :3])

    def test_first_prediction(self):
        w, _ = distribution(self.y)
        t, b = means(self.y, w, 2)
        _, mu, _, _ = infer(self.y, OP)
        np.testing.assert_allclose(
            t + b[:, 1], (w * mu.reshape(w.shape)).sum(-1), atol=1e-8
        )

    def test_conditional_draws(self):
        w, e = distribution(self.y)
        t, b = means(self.y, w, 3)
        f = generate(self.y, w, e, 3, np.random.default_rng(42), 24000)
        np.testing.assert_allclose(f.mean(1), t[:, None] + b[:, 1:], atol=0.055)

    def test_spectrum(self):
        p = spectra(self.y)
        np.testing.assert_allclose(p.sum(1), 1)
        self.assertAlmostEqual(js(p, spectra(2j * self.y + 4)), 0)

    def test_alias_orders(self):
        for times in (UNIFORM, IRREGULAR):
            y, _, _, _ = sample(times, n=16, aliased=True)
            _, _, p = estimate(y, times, DRIFT, ORDERS)
            np.testing.assert_allclose(p.sum(1), 1)
            if times is UNIFORM:
                np.testing.assert_allclose(p, 1 / 3, atol=1e-8)
            else:
                self.assertGreater(np.ptp(p), 0.01)

    def test_component_phase(self):
        a, b, _ = estimate(self.y, UNIFORM, DRIFT, [0])
        x, z, _ = estimate(1j * self.y, UNIFORM, DRIFT, [0])
        np.testing.assert_allclose(x, 1j * a)
        np.testing.assert_allclose(z, 1j * b)
