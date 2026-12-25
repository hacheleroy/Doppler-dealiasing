import unittest
import numpy as np
from packet_posterior import operators, infer, covariance, stack, block, BANK


class PacketPosteriorTests(unittest.TestCase):
    def setUp(self):
        self.y = np.array([[1 + 1j, 0.4 - 0.2j, -0.6 + 0.5j, 0.2j]])
        self.op = operators()

    def test_scale_and_rotation(self):
        p, mu, var, h = infer(self.y, self.op)
        a = 1.8 - 3j
        q, b, c, k = infer(a * self.y, self.op)
        for x, y in [(q, p), (b, a * mu), (c, abs(a) ** 2 * var), (k, h)]:
            np.testing.assert_allclose(x, y, atol=2e-8)

    def test_held_echo(self):
        p = block(self.y, np.array([1j]), self.op)
        q = block(self.y, np.array([50.0]), self.op)
        for j in [0, 1, 2, 4]:
            np.testing.assert_array_equal(p[j], q[j])
        self.assertFalse(np.allclose(p[3], q[3]))

    def test_dense_density(self):
        c = covariance()[1, 22]
        y = np.r_[self.y[0], 0.1 + 0.2j]

        def d(n):
            k = c[:n, :n]
            e = np.vdot(y[:n], np.linalg.solve(k, y[:n])).real
            return 1 / (np.linalg.det(k).real * e**n)

        _, mu, var, _ = infer(self.y, self.op)
        v = var[0, 1, 22]
        pdf = 4 / (np.pi * v) * (1 + abs(y[-1] - mu[0, 1, 22]) ** 2 / v) ** -5
        self.assertAlmostEqual(pdf, 4 / np.pi * d(5) / d(4), places=9)

    def test_equal_domain_weights(self):
        a = np.ones((4, len(BANK)))
        a[0, 0] = 3
        np.testing.assert_allclose(stack([a]), stack([np.tile(a, (4, 1))]))
