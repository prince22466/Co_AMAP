"""Cross-check crop-screen eligibility against an independent tiny brute force."""
import itertools
from pathlib import Path
import random
import subprocess
import sys
import unittest


def fits(rects, n, length):
    for x, y in itertools.product((p[0] for p in rects), (p[2] for p in rects)):
        if sum(l >= x and r <= x+length and b >= y and t <= y+length
               for l, r, b, t in rects) >= n:
            return True
    return False


class CropTest(unittest.TestCase):
    def test_sweep_matches_window_enumeration(self):
        rng = random.Random(217)
        bounds = [1.01, 2.02, 2.99, 3.01, 4.12, 4.99, 5.03]
        grid = list(itertools.product(range(6), repeat=2))
        for _ in range(60):
            target = rng.randint(2, 8)
            m = rng.randint(target+1, 15)
            length = rng.choice(bounds)
            grid_points = rng.sample(grid, m)
            rectangles = [(x, x+1, y, y+1) for x, y in grid_points]
            limits = [1.0] * 1000
            limits[target-1] = length
            payload = " ".join(map(str, limits)) + "\n" + str(m) + "\n"
            payload += "".join(" ".join(map(str, tile))+"\n" for tile in rectangles)
            result = subprocess.run([SCANNER, str(m)], input=payload, text=True,
                                    capture_output=True, check=True).stdout.split()
            self.assertEqual(bool(result), fits(rectangles, target, length-1e-8))
            if result:
                donor, n, *ids = map(int, result)
                self.assertEqual((donor, n, len(set(ids))), (m, target, target))
                self.assertTrue(fits([rectangles[i] for i in ids], target, length-1e-8))


if __name__ == "__main__":
    SCANNER = str(Path(sys.argv.pop(1)).resolve())
    unittest.main()
