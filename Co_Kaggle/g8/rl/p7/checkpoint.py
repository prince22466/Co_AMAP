"""Reconstruct the trained controller and check the frozen P6 dependency."""

from dataclasses import fields

from ..p6.checkpoint import G8, load_checkpoint
from .dispatch import WeatherActor
from .model import ZoneActor

P6 = G8 / "rl/p6/run1/best.json"


def load_p7(saved):
    _, parent, p6_parameters = load_checkpoint(P6)
    if saved["p6"] != p6_parameters:
        raise ValueError("The P6 checkpoint differs from the one used for P7")
    zone = saved["zone"]
    if not isinstance(zone, dict) or set(zone) != {field.name for field in fields(ZoneActor)}:
        raise ValueError("P7 checkpoint must contain every zone policy coefficient")
    return WeatherActor(parent, ZoneActor(**zone), **saved["weather"])
