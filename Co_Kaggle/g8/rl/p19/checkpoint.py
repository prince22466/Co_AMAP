"""Load P19 UnifiedOptimalActor over the pinned P10 parent."""

from ..p10.checkpoint import load_policy as load_p10
from .model import UnifiedOptimalActor


def load_policy(**kwargs):
    return UnifiedOptimalActor(load_p10().parent, **kwargs)
