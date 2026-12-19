"""Verify donor initialization, causal updates and the unmodified P23 fallback."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from ..p8.test_p8 import base
from ..p23.checkpoint import load_policy as load_p23
from ..p23.model import AdaptiveMaterialZoneResponse
from .checkpoint import load_policy
from .model import PriorZoneResponse


def prior():
    return SimpleNamespace(
        gain=np.array([0.24, 0.56]), memory=0.63, ua_env=0.013, slab_coupling=0.052,
        model_weights=np.array([0.1, 0.15, 0.3, 0.45]),
        strength=0.4, neighbors=("donor-a",),
    )


class SimilarityAdaptiveTests(unittest.TestCase):
    def test_prior_is_loaded_once_and_resets_per_building(self):
        bank = Mock()
        estimate = prior()
        bank.initial_estimate.side_effect = [estimate, None]
        actor = load_policy(bank, exclude_buildings=("holdout",))
        b = base()
        observation = [0, 0, 295, 295, 280]
        actor.apply(b, observation, {})
        self.assertIs(actor.transfer_prior, estimate)
        self.assertIsInstance(actor.response, PriorZoneResponse)
        self.assertEqual(actor.prior_diagnostics(), {
            "neighbors": ["donor-a"], "initial_strength": 0.4,
            "prior_steps": 1, "mean_log_odds_retention": 1.0,
            "informative_samples": [0, 0],
        })
        np.testing.assert_array_equal(actor.response.gain, estimate.gain)
        np.testing.assert_array_equal(actor.response.memory, [0.63, 0.63])
        np.testing.assert_array_equal(actor.response.ua_env, [0.013, 0.013])
        np.testing.assert_array_equal(actor.response.slab_coupling, [0.052, 0.052])
        self.assertEqual(bank.initial_estimate.call_args.kwargs["exclude_buildings"], ("holdout",))
        actor.apply(b, observation, {})
        self.assertEqual(bank.initial_estimate.call_count, 1)
        actor.apply(base(), observation, {})
        self.assertEqual(bank.initial_estimate.call_count, 2)
        self.assertIsNone(actor.transfer_prior)
        self.assertEqual(actor.prior_diagnostics()["neighbors"], [])
        self.assertIs(type(actor.response), AdaptiveMaterialZoneResponse)

    def test_disabled_or_missing_prior_matches_p23_actions(self):
        for bank, enabled in ((None, True), (Mock(), False), (Mock(), True)):
            if bank is not None:
                bank.initial_estimate.return_value = None
            p23, p24, b = load_p23(), load_policy(bank, transfer_prior=enabled and bank is not None), base()
            for now, soon, inside, outside in (
                (0, 0, 295.0, 280.0),
                (0, 1, 287.0, 260.0),
                (1, 1, 289.0, 263.0),
                (1, 1, 296.0, 285.0),
                (1, 0, 305.0, 311.0),
                (0, 0, 298.0, 290.0),
                (0, 0, 293.0, 265.0),
            ):
                obs = [now, soon, inside, inside, outside]
                reference = p23.apply(b, obs, {})
                actual = p24.apply(b, obs, {})
                for name in reference:
                    np.testing.assert_array_equal(reference[name], actual[name])
            if bank is not None:
                self.assertEqual(bank.initial_estimate.call_count, int(enabled))

    def test_only_valid_distinguishable_forecasts_decay_prior(self):
        initial = prior()
        t = np.array([295.0, 295.0])
        response = PriorZoneResponse(t, initial, adapt_memory=True, tail_safe=True)
        old = response._material_logits(t, False)
        np.testing.assert_array_equal(response.informative_samples, [0, 0])

        response.forecasts = np.array(
            [[295.0, 295.0], [295.0, 295.2], [295.0, 295.2], [295.0, 295.2]]
        )
        np.testing.assert_array_equal(response._material_logits(t, True), old)
        np.testing.assert_array_equal(response.informative_samples, [0, 0])
        for _ in range(response.PRIOR_HALF_LIFE):
            updated = response._material_logits(t, False)
        np.testing.assert_array_equal(response.informative_samples, [0, response.PRIOR_HALF_LIFE])
        np.testing.assert_array_equal(updated[:, :1], old[:, :1])
        reference_logits = (response.regret.min(axis=0) - response.regret) / response.SIGMA_INIT
        raw = reference_logits + old * np.array([1., 0.5])
        np.testing.assert_allclose(updated, raw - raw.max(axis=0))
        self.assertGreater(updated[0, 1], updated[3, 1])

    def test_p23_online_gain_corrects_a_wrong_prior(self):
        initial = prior()
        t = np.array([295.0, 295.0])
        response = PriorZoneResponse(t, initial, adapt_memory=True, tail_safe=True)
        response.observed = (np.array([2.0, 2.0]), np.zeros_like(t))
        response.predict(t + 2.0 * 0.40, outdoor=np.full_like(t, 290.0))
        np.testing.assert_allclose(response.gain, [0.336, 0.464])
        np.testing.assert_array_equal(initial.gain, [0.24, 0.56])


if __name__ == "__main__":
    unittest.main()
