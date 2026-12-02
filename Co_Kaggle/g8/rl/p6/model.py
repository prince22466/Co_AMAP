"""Learned comfort response and supply-air residuals."""
from dataclasses import dataclass
import math

from ..p5.model import ResidualActor


@dataclass(frozen=True)
class ResponseActor:
    residual: ResidualActor
    response: float

    def __post_init__(self):
        if not math.isfinite(self.response) or not 0 < self.response <= 3:
            raise ValueError("Invalid zone comfort response")

    def apply(self, baseline, obs, nominal):
        # The P5 planner calls V23 again only inside its comfort window.
        # Outside that window use the original nominal P5 command.
        previous = baseline.COMFORT_RESPONSE
        baseline.COMFORT_RESPONSE = self.response
        try:
            return self.residual.apply(baseline, obs, nominal)
        finally:
            baseline.COMFORT_RESPONSE = previous
