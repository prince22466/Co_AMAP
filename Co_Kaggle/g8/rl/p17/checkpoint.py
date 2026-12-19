"""Load P17 AdaptiveThermalActor over the pinned P10 parent."""

from ..p10.checkpoint import load_policy as load_p10
from .model import AdaptiveThermalActor


def load_policy(**kwargs):
    return AdaptiveThermalActor(load_p10().parent, **kwargs)
