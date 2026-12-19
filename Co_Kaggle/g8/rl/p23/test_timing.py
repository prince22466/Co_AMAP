"""Schedule changes affect the delayed zone measurement two calls later."""
import unittest
from unittest.mock import patch

from ..p8.test_p8 import base
from .checkpoint import load_policy
from .model import AdaptiveMaterialZoneResponse


class ScheduleTimingTests(unittest.TestCase):
    def skips(self, actor, modes, baseline):
        calls = []
        original = AdaptiveMaterialZoneResponse.predict

        def record(response, *args, **kwargs):
            calls.append(kwargs["skip_adapt"])
            return original(response, *args, **kwargs)

        with patch.object(AdaptiveMaterialZoneResponse, "predict", record):
            for now in modes:
                actor.apply(baseline, [now, now, 295, 295, 290], {})
        return [i for i, skip in enumerate(calls) if skip]

    def test_open_and_close(self):
        modes = [0, 1, 1, 1, 1, 0, 0, 0, 0]
        self.assertEqual(self.skips(load_policy(), modes, base()), [3, 7])
        self.assertEqual(self.skips(load_policy(adaptive_materials=False), modes, base()), [2, 6])
        self.assertEqual(self.skips(load_policy(adapt_memory=False), modes, base()), [])

    def test_no_pending_transition_leaks_to_next_building(self):
        actor = load_policy()
        self.assertEqual(self.skips(actor, [0, 1, 1], base()), [])
        self.assertEqual(self.skips(actor, [1, 1, 1], base()), [])
