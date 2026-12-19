"""Load the P18 receding-horizon MPC policy using the pinned P10 parent."""

from ..p10.checkpoint import load_policy as load_p10
from .model import MpcActor


def load_policy(**kwargs):
    return MpcActor(load_p10().parent, **kwargs)
