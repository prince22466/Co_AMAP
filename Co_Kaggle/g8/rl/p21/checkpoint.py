"""Load P21 BalancedTailSafeActor over the pinned P10 parent."""

from ..p10.checkpoint import load_policy as load_p10
from .model import BalancedTailSafeActor


def load_policy(**kwargs):
    return BalancedTailSafeActor(load_p10().parent, **kwargs)
