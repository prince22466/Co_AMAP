"""Reproduce the two positive controls and one subdivision check."""
from pathlib import Path
import unittest

from autoresearch.common.geometry import groups
from autoresearch.common.score_official import verify
from . import frame_screen, pair_screen, tile_screen

BASELINE = Path("submissions/submission_13.csv")


class ConstructiveGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seeds = dict((n, rows) for n, rows in groups(BASELINE) if n <= 20)

    def verify_both(self, n, rows):
        self.assertEqual(len(rows), n)
        self.assertIsNotNone(verify((n, rows))[2])
        transformed = [tuple(repr(float(value)) for value in row) for row in rows]
        self.assertIsNotNone(verify((n, transformed))[2])

    def test_frame(self):
        offer = frame_screen.screen(self.seeds)[26]
        self.verify_both(26, frame_screen.build(offer, self.seeds[offer["core"]]))

    def test_pair(self):
        offer = pair_screen.screen(self.seeds)[50]
        self.verify_both(50, pair_screen.build(offer, self.seeds))

    def test_subdivision(self):
        offer = dict(n=4, k=2, raw=2.0000001, rx=0, ty=0, u=2)
        self.verify_both(4, tile_screen.build(offer, [("0", "0", "0")]))


if __name__ == "__main__":
    unittest.main()
