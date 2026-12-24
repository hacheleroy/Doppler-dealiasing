import unittest
import numpy as np
try:
    import torch
except ImportError:
    raise unittest.SkipTest("Install the CPU benchmark requirements")
import confidence as c


class ConfidenceTests(unittest.TestCase):
    def test_covariances(self):
        for kind in c.CASES[1:]:
            r = c.tissue(kind)
            np.testing.assert_allclose(r, r.conj().T)
            np.testing.assert_allclose(r.diagonal(), 1)
            self.assertGreater(np.linalg.eigvalsh(r).min(), -1e-10)
            y, label = c.packets(19, 50, kind)
            self.assertEqual(y.shape, (50, 16))
            self.assertTrue(((label >= 0) & (label < len(c.LABELS))).all())

    def test_conformal_rank(self):
        q = np.arange(10)/10
        p = np.column_stack([1-q, q])
        self.assertAlmostEqual(c.cutoff(p, np.zeros(10, int)), .9)
        self.assertTrue(np.isinf(c.cutoff(p[:7], np.zeros(7, int))))

    def test_error_ranking(self):
        err = np.array([False]*8+[True]*2)
        auroc, _, risk = c.metrics(err, np.arange(10))
        self.assertEqual((auroc, risk), (1., 0.))
        self.assertEqual(c.metrics(err, np.ones(10))[0], .5)

    def test_train_and_predict(self):
        x = torch.randn(32, 4)
        label = torch.arange(32) % 2
        model = c.fit(x, label, 90, epochs=2, out=2)
        p = c.predict(model, x)
        np.testing.assert_allclose(p.sum(1), 1., atol=1e-6)
        np.testing.assert_allclose(c.inputs(p).numpy(), c.inputs(p[:, ::-1]).numpy())
