import unittest

from .calibrate import calibrate


class CalibrationTests(unittest.TestCase):
    def test_holdout_score_does_not_change_fit_or_prediction(self):
        public = {33: 0.03719, 34: 0.03735, 35: 0.02945, 36: 0.02934, 37: 0.02268}
        summary = {v: {"public": x} for v, x in public.items()}
        rows = [
            {"version": v, "scenario": s, "loss": public[v] + slope * (v - 33)}
            for v in public
            for s, slope in [("a", 0.002), ("b", -0.003)]
        ]
        report = {
            "summary": {"combined": summary},
            "episodes": rows,
            "panel_sha256": "test",
        }
        first = calibrate(report)
        summary[37]["public"] = None
        second = calibrate(report)
        self.assertEqual(first["weights"], second["weights"])
        self.assertEqual(first["estimates"], second["estimates"])
        self.assertIsNone(second["errors"][37])
        self.assertAlmostEqual(sum(first["weights"].values()), 1)
        self.assertTrue(all(0.125 <= w <= 1 for w in first["weights"].values()))


if __name__ == "__main__":
    unittest.main()
