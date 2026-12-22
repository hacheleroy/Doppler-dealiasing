import unittest
from math import pi
from reference import phase, posterior


class PhaseTests(unittest.TestCase):
    def test_nyquist(self):
        self.assertAlmostEqual(abs(phase(0.308, 4000)), pi)

    def test_equal_odds_at_one_prf(self):
        for v in (-0.9, 0.01, 0.4):
            self.assertAlmostEqual(phase(v, 4000), phase(v + 0.616, 4000))
        p = posterior([-0.216, 0.400], [(4000, 1.23)])
        self.assertAlmostEqual(p[0], 0.5)

    def test_second_prf(self):
        data = [(f, phase(0.400, f)) for f in (4000, 5000)]
        p = posterior([-0.216, 0.400], data)
        self.assertAlmostEqual(sum(p), 1.0)
        self.assertGreater(p[1], 0.998)
        self.assertAlmostEqual(posterior([-0.216, 0.400], data, 0)[1], 0.5)
