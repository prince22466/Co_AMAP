"""Causal identification of zone dynamics with no building-specific metadata."""

import unittest

import numpy as np

from .model import AdaptiveMaterialZoneResponse


class MaterialSimilarityTests(unittest.TestCase):
    def test_leaky_and_insulated_zones_separate_within_five_samples(self):
        temp = np.full(2, 294.0)
        model = AdaptiveMaterialZoneResponse(temp, np.full(2, 0.4))
        for _ in range(5):
            temp = temp - np.array([0.12, 0.0])
            model.predict(temp, outdoor=np.full(2, 245.0))
        _, envelope = model._material_weights(temp, skip_adapt=True)
        self.assertGreater(envelope[0], 0.85)
        self.assertLess(envelope[1], 0.15)

    def test_scores_previous_forecasts_and_skips_unreliable_measurements(self):
        temp = np.full(2, 294.0)
        model = AdaptiveMaterialZoneResponse(temp, np.full(2, 0.4))
        model.predict(temp, outdoor=np.full(2, 260.0))
        np.testing.assert_array_equal(model.regret, 0.0)
        prior = model.forecasts.copy()
        reading = prior[2].copy()
        model.predict(reading, outdoor=np.full(2, 310.0))
        errors = np.abs(prior - reading)
        np.testing.assert_allclose(model.regret, errors - errors[:1])
        before = model.regret.copy()
        model.predict(temp + 1.0, skip_adapt=True)
        np.testing.assert_array_equal(model.regret, before)

    def test_no_outdoor_sensor_and_no_cross_building_state(self):
        temp = np.full(2, 294.0)
        model = AdaptiveMaterialZoneResponse(temp, np.full(2, 0.4))
        for i in range(12):
            current, idle = model.predict(temp + i * 0.1)
            self.assertTrue(np.all(np.isfinite([current, idle])))
        np.testing.assert_array_equal(model.forecasts[0], model.forecasts[2])
        self.assertTrue(np.any(model.regret))
        fresh = AdaptiveMaterialZoneResponse(temp, np.full(2, 0.4))
        self.assertIsNone(fresh.forecasts)
        np.testing.assert_array_equal(fresh.regret, 0.0)


class ForecastComparisonTests(unittest.TestCase):
    def test_cold_drift_against_p20(self):
        from ..p20.model import TailSafeZoneResponse

        temp = np.full(2, 294.0)
        gain = np.full(2, 0.4)
        ref = TailSafeZoneResponse(temp, gain.copy())
        candidate = AdaptiveMaterialZoneResponse(temp, gain.copy())
        errors = []
        for _ in range(40):
            before, _ = ref.predict(temp)
            after, _ = candidate.predict(temp, outdoor=np.full(2, 245.0))
            temp = temp - np.array([0.12, 0.0])
            errors.append(np.abs(np.stack([before, after]) - temp))
        baseline, adapted = np.mean(errors, axis=0)
        self.assertLess(adapted.mean(), baseline.mean())
        self.assertLess(adapted[1], 0.002)


class MarginTests(unittest.TestCase):
    def test_only_confident_zones_reduce_the_occupied_margin(self):
        from ..p8.test_p8 import base
        from .checkpoint import load_policy

        b = base()
        actor = load_policy()
        actor.apply(b, [1, 1, 295, 295, 290], {})
        actor.response.sigma[:] = [0.01, 0.35]
        low, high = actor.targets(b, True, True, 2)
        np.testing.assert_allclose(low, [294.0275, 294.1])
        np.testing.assert_allclose(high, [296.9725, 296.9])
