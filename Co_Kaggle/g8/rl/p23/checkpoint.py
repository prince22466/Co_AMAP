"""Load P23 AdaptiveBuildingActor over the pinned P10 parent."""

from ..p10.checkpoint import load_policy as load_p10
from .model import AdaptiveBuildingActor


def load_policy(**kwargs):
    return AdaptiveBuildingActor(load_p10().parent, **kwargs)
