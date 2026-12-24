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

    def test_strata(self):
        from matched import evaluate

        for k in (2, 4, 8):
            for x in [np.array([0.03, -0.02]), np.array([0.01, 0.71, -0.87])]:
                y = np.exp(1j * np.pi * x[:, None] * clocks(k)[1][:15])
                r = evaluate(y, x, k, 0.758, strata=True)
                pair = r["paired"]
                self.assertEqual(
                    pair["lookup_closer"] + pair["map_closer"] + pair["ties"], len(x)
                )
                self.assertAlmostEqual(
                    pair["mean_lookup_minus_map"], r["lookup"]["mae"] - r["map"]["mae"]
                )
                for key in ["lookup", "map"]:
                    v = r[key]
                    self.assertEqual(
                        v["correct"], v["folded"]["correct"] + v["unfolded"]["correct"]
                    )
                    self.assertEqual(
                        v["folded"]["count"], len(x) - 1 if len(x) == 3 else 0
                    )
                    if len(x) == 2:
                        self.assertIsNone(v["folded_accuracy"])
                        self.assertIsNone(v["folded"]["mae"])

    def test_same_starts(self):
        from matched import shift_check, evaluate

        x = np.array([0.197, -0.343, 0.5])
        clip = np.exp(1j * np.pi * x[:, None] * np.arange(144))
        for k in (2, 4, 8):
            row = shift_check(clip, x, k, 0.758)
            ref = evaluate(packet(clip[:, 10:], k, True), x, k, 0.758)
            self.assertEqual(row["lookup_lower"] + row["map_lower"] + row["ties"], 32)
            for m in ["lookup", "map"]:
                self.assertAlmostEqual(row[m][10], ref[m]["mae"])
                self.assertEqual(len(row[m]), 32)

    def test_stratified_shifts(self):
        from matched import shift_check

        clip = np.random.default_rng(42).normal(size=(4, 144, 2))
        clip = clip[..., 0] + 1j * clip[..., 1]
        x = np.array([0.01, 0.07, -0.09, 0.79])
        r = shift_check(clip, x, 4, 1.0)
        for method in ("lookup", "map"):
            np.testing.assert_allclose(
                r[method],
                0.25 * np.array(r["folded"][method])
                + 0.75 * np.array(r["unfolded"][method]),
            )
        self.assertIsNone(shift_check(clip[:3], x[:3], 4, 1.0)["folded"])
