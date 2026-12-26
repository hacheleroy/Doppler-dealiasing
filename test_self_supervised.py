import unittest
import numpy as np
from self_supervised import features, rows, TRAIN, TEST, train, predict
from packet_posterior import prepare, operators


class Checks(unittest.TestCase):
    def test_invariance(self):
        y = np.random.default_rng(32).normal(size=(9, 4)) + 1j
        np.testing.assert_allclose(features(y), features((4 - 2j) * y), atol=1e-7)
        with self.assertRaises(ValueError):
            features(np.ones((3, 5)))

    def test_split(self):
        a = {"ref": np.ones(7)}
        self.assertEqual(len(set(rows(a, TRAIN)) & set(rows(a, TEST))), 0)
        self.assertEqual(TEST.min() - TRAIN.max(), 3)

    def test_no_label_leak(self):
        g = np.random.default_rng(66)
        y = g.normal(size=(4, 144)) + 1j * g.normal(size=(4, 144))
        a = prepare(y, 0.75, 16, True, operators())
        j = rows(a, TEST)
        net = train(a, 3)
        f = predict(a, j, net)
        a["d"][j] *= 7
        a["ref"][:] = 0
        a["held"][j] *= 2
        h = predict(a, j, train(a, 3))
        np.testing.assert_allclose(f["echo"], h["echo"])
        np.testing.assert_allclose(f["speed"], h["speed"])
        np.testing.assert_allclose(7 * f["d"], h["d"])
