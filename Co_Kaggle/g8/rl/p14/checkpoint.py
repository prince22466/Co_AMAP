"""No additional weights; use the pinned V40 parent."""
from ..p10.checkpoint import load_policy as v40
from .model import HorizonActor


def load_policy(*, horizon=12):
    return HorizonActor(v40().parent, horizon=horizon)
