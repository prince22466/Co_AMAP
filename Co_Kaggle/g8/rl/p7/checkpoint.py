"""Reconstruct the trained controller and check the frozen P6 dependency."""

from ..p6.checkpoint import G8, load_checkpoint
from .dispatch import WeatherActor
from .model import ZoneActor

P6 = G8 / "rl/p6/run1/best.json"


def load_p7(saved):
    _, parent, p6_parameters = load_checkpoint(P6)
    if saved["p6"] != p6_parameters:
        raise ValueError("The P6 checkpoint differs from the one used for P7")
    return WeatherActor(parent, ZoneActor(**saved["zone"]), **saved["weather"])
