"""No additional training or weights; use the pinned P10 parent."""

from ..p10.checkpoint import load_policy as load_p10
from .model import EconomicActor


def load_policy(**kwargs):
    return EconomicActor(load_p10().parent, **kwargs)
