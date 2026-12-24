import numpy as np, unittest
from matched import lookup, tone, clocks, packet


class MatchedTests(unittest.TestCase):
    def test_coprime(self):
        for k in (2, 4, 8):
            x = np.linspace(-0.999, 0.999, 231)
            a = np.exp(1j * np.pi * x[:, None] * clocks(k)[1][:15])
            np.testing.assert_allclose(lookup(a, k), x, atol=1.0e-11)
            v, p = tone(a, k)
            np.testing.assert_allclose(p.sum(1), 1)
            self.assertLess(np.max(abs((v - x + 1) % 2 - 1)), 1 / (64 * k))

    def test_packet(self):
        a = np.arange(128, dtype=float)[None]
        p = packet(a, 4, True)
        self.assertEqual(p.shape, (1, 15))
        self.assertAlmostEqual(p.mean(), 0)
        np.testing.assert_allclose(np.diff(p[0]), [3, 5] * 7)
        with self.assertRaises(ValueError):
            lookup(p, 3)
