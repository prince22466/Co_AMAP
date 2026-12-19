"""Load P20 TailSafeOptimalActor over the pinned P10 parent."""

from ..p10.checkpoint import load_policy as load_p10
from .model import TailSafeOptimalActor


def load_policy(**kwargs):
    return TailSafeOptimalActor(load_p10().parent, **kwargs)
