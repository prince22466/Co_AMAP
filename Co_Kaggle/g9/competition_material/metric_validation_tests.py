"""Independent checks for the documented baseline and CSV structure.

Run: python -m unittest metric_validation_tests.py
These are not official overlap certification or metric parity tests.
"""
import csv
import math
from decimal import Decimal
from pathlib import Path
import unittest


def fallback(n):
    k = math.isqrt(n)
    return (k if k*k == n else k+1) / math.sqrt(n) - 1


class ValidationTests(unittest.TestCase):
    def test_grid_baseline(self):
        self.assertAlmostEqual(math.fsum(fallback(n) for n in range(1,1001)),
                               28.93766991655, places=8)

    def test_perfect_squares(self):
        for k in range(1,32):
            self.assertEqual(fallback(k*k), 0)

    def test_sample(self):
        path = Path(__file__).with_name("sample_submission.csv")
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames, ["id","n","square_id","x","y","angle"])
            index = 0
            for n in range(1,1001):
                k = math.isqrt(n)
                k += k*k < n
                centers = set()
                for j in range(n):
                    row = next(reader)
                    self.assertEqual((int(row["id"]),int(row["n"]),int(row["square_id"])),
                                     (index,n,j))
                    x,y,a = (Decimal(row[c]) for c in ("x","y","angle"))
                    self.assertEqual(a, 0)
                    self.assertTrue(x.is_finite() and y.is_finite())
                    self.assertEqual(x % 1, Decimal("0.5"))
                    self.assertEqual(y % 1, Decimal("0.5"))
                    self.assertTrue(0 < x < k and 0 < y < k)
                    self.assertNotIn((x,y), centers)
                    centers.add((x,y))
                    index += 1
            self.assertEqual(index,500500)
            self.assertIsNone(next(reader,None))


if __name__ == "__main__":
    unittest.main()
