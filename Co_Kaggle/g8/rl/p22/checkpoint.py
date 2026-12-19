"""Load P22 MaxComfortTailSafeActor over the pinned P10 parent."""

from ..p10.checkpoint import load_policy as load_p10
from .model import MaxComfortTailSafeActor


def load_policy(**kwargs):
    return MaxComfortTailSafeActor(load_p10().parent, **kwargs)
