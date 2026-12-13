"""Reset the boiler setpoint under load using measured tank temperature."""

import math

import numpy as np

from ..p10.model import PredictiveActor


class TankActor(PredictiveActor):
    """Use stored hot water when the tank is within 3 K of full temperature."""

    def apply(self, baseline, obs, nominal):
        self.tank = baseline._value(obs, baseline.fields.get("hws_supply_water_temperature_sensor"))
        self.draw = math.isfinite(self.tank) and 347 <= self.tank <= 350.0
        result = super().apply(baseline, obs, nominal)
        if self.draw and self.response is not None and result["discrete_action"][baseline.water_run]:
            result["continuous_action"][baseline.water_supply] = -1.0
        return result

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete):
        air, intercept, valve = super().dispatch(
            unit, outside, current, demand, lower, low, high, continuous, discrete
        )
        if not 340 <= self.tank <= 350:
            return air, intercept, valve

        # P10 computes reheat assuming 350 K water. Recover the mixed air
        # temperature from its commands and correct the flow for measured
        # water temperature, leaving predicted heat delivery unchanged.
        recirc = 0.5 * (1.0 + continuous[unit["recirc"]])
        mixed = outside + recirc * (current.mean() - outside)
        supply = min(295.0 + 10.0 * continuous[unit["supply"]], mixed)
        drop = self.tank - supply
        if self.draw and demand.max() >= 0.15:
            # At the discharge limit extra flow keeps the coil saturated
            # while the tank cools. Size for a 35 K water-side drop.
            capped = intercept >= air * self.DISCHARGE - 1e-8
            drop = np.where(capped, 35.0, drop)
        valve = np.minimum(1.0, valve * (350.0 - supply) / drop)
        return air, intercept, valve
