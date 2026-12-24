"""Tests for pinned notebook identity and ordinary-path fallback."""
import json
import unittest

import numpy as np

from Co_Kaggle.g8.submissions.test_v67_weekend import observation, policy
from .export import OVERLAYS, baseline, notebook_path, render


class ExportTests(unittest.TestCase):
    def test_exact_v67_source_or_declared_hooks_and_gateway(self):
        pinned = baseline()["cells"]
        for version in OVERLAYS:
            with self.subTest(version=version):
                exported = render(version)
                self.assertEqual(exported, notebook_path(version).read_bytes())
                cells = json.loads(exported)["cells"]
                self.assertEqual(cells[2], pinned[2])
                prefix = pinned[1]["source"]
                source = "".join(prefix)
                if version == 69:
                    from .v69_hooks import instrument

                    source = instrument(source)
                self.assertTrue("".join(cells[1]["source"]).startswith(source + "\n\n# ---"))
                self.assertEqual("".join(cells[1]["source"]).count("class TransferPolicy("), 1)

    def test_normal_occupied_comfortable_ticks_keep_v67_commands(self):
        variants = [policy(v) for v in (67, 68, 69)]
        for hour in (10, 10 + 1 / 12, 10 + 2 / 12):
            obs = observation(2, hour, temp=295, now=True, soon=True, people=1)
            exact, *trials = [candidate.get_action(obs.copy()) for candidate in variants]
            for trial in trials:
                for key in exact:
                    np.testing.assert_array_equal(exact[key], trial[key])
