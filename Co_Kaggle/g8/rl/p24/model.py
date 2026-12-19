"""Warm-start the P23 online thermal estimator using historical building signatures."""

import numpy as np

from ..p23.model import AdaptiveBuildingActor, AdaptiveMaterialZoneResponse


class PriorZoneResponse(AdaptiveMaterialZoneResponse):
    """Seed bounded system identification; let local evidence replace donor odds.

    P23 still estimates gain, lag, outdoor exchange and slab coupling from each zone's
    measurements. The donor contribution to model selection decays per zone only when
    distinct causal forecasts have actually been observed, never at skipped transitions.
    """

    PRIOR_HALF_LIFE = 36  # at least three hours of informative five-minute samples
    MIN_FORECAST_SPREAD_K = 0.005

    def __init__(self, temperature, prior, *, adapt_memory, tail_safe):
        super().__init__(
            temperature, np.asarray(prior.gain, dtype=float).copy(),
            adapt_memory=adapt_memory, tail_safe=tail_safe,
        )
        self.memory.fill(prior.memory)
        self.ua_env.fill(prior.ua_env)
        self.slab_coupling.fill(prior.slab_coupling)
        self.prior_log_odds = np.log(4.0 * np.asarray(prior.model_weights))[:, None]
        self.informative_samples = np.zeros_like(temperature, dtype=int)

    def _material_logits(self, temperature, skip_adapt):
        logits = super()._material_logits(temperature, skip_adapt)
        if self.forecasts is not None and not skip_adapt:
            self.informative_samples += (
                np.ptp(self.forecasts, axis=0) >= self.MIN_FORECAST_SPREAD_K
            )
        prior_weight = np.exp2(-self.informative_samples / self.PRIOR_HALF_LIFE)
        combined = logits + self.prior_log_odds * prior_weight
        return combined - combined.max(axis=0)


class SimilarityAdaptiveActor(AdaptiveBuildingActor):
    """Initialize from a donor bank when supported, otherwise exactly use P23."""

    def __init__(self, parent, *, prior_bank=None, exclude_buildings=(), **kwargs):
        self.prior_bank = prior_bank
        # The evaluator excludes the scored building from historical donors.
        self.exclude_buildings = tuple(exclude_buildings)
        super().__init__(parent, **kwargs)

    def reset(self):
        super().reset()
        self.transfer_prior = None

    def prior_diagnostics(self):
        """Return the active episode's transfer receipt, without modifying state."""
        if self.transfer_prior is None:
            return {
                "neighbors": [], "initial_strength": 0.0, "prior_steps": 0,
                "mean_log_odds_retention": 0.0, "informative_samples": [],
            }
        response = self.response
        samples = response.informative_samples
        return {
            "neighbors": list(self.transfer_prior.neighbors),
            "initial_strength": float(self.transfer_prior.strength),
            "prior_steps": response.steps,
            "mean_log_odds_retention": float(np.exp2(-samples / response.PRIOR_HALF_LIFE).mean()),
            "informative_samples": samples.tolist(),
        }

    def _make_response(self, baseline, zones, temperature):
        cold = super()._make_response(baseline, zones, temperature)
        if self.prior_bank is None or not self.adaptive_materials:
            return cold
        prior = self.prior_bank.initial_estimate(
            baseline, zones, cold.gain, exclude_buildings=self.exclude_buildings,
        )
        if prior is None:
            return cold
        self.transfer_prior = prior
        return PriorZoneResponse(
            temperature, prior, adapt_memory=self.adapt_memory, tail_safe=self.tail_safe,
        )
