import unittest
import numpy as np

import selective as s


class TestSelective(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.y, _ = s.observations(23, 16)
        cls.bank = s.make_bank()
        cls.mix = s.robust_bank(cls.bank)
        cls.banks = s.separate(cls.bank)
        cls.q = s.teacher(cls.y, cls.bank)@s.IND

    def test_restriction(self):
        np.testing.assert_allclose(s.full(self.y, self.bank), self.q, atol=1e-10)
        mask = s.shortlist(self.q)
        ref = self.q*mask
        ref /= ref.sum(1, keepdims=True)
        np.testing.assert_allclose(s.restricted(self.y, mask, self.banks), ref, atol=1e-10)
        self.assertTrue(((self.q*mask).sum(1) >= .95).all())

    def test_shortest_prefix(self):
        q = np.array([[.03, .96, .01], [.08, .9, .02]])
        np.testing.assert_array_equal(s.shortlist(q), [[0, 1, 0], [1, 1, 0]])

    def test_mixture_prior(self):
        # With identical likelihoods across hypotheses, each family has mass 1/2.
        n = len(self.bank[1])
        np.testing.assert_allclose(self.mix[1][:n], self.bank[1])
        ld = np.concatenate([s.sp.bank(u, -.3, db, s.V)[1] for u in s.sp.U for db in (20, 30, 40)])
        self.assertAlmostEqual(np.exp(ld-self.mix[1][n:]).sum(), n)

    def test_routing(self):
        y, _ = s.observations(18, 256)
        model, _ = s.train(y, s.teacher(y, self.bank), epochs=1)
        models = [model]*3
        q = s.student(self.y, model)@s.IND
        np.testing.assert_allclose(s.diagnostic("Disagreement", self.y, q, models), 0, atol=1e-12)
        h = np.median(s.entropy(q))
        pred = s.infer(self.y, "Entropy", models, self.banks, self.mix, {"Entropy": h})
        ref = np.where((s.entropy(q) > h)[:, None], s.full(self.y, self.mix),
                       s.restricted(self.y, s.shortlist(q), self.banks))
        np.testing.assert_allclose(pred, ref, atol=1e-10)
