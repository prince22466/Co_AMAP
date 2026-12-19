"""Load P15 BatchDutyActor over the pinned P10 parent."""

from ..p10.checkpoint import load_policy as load_p10
from .model import BatchDutyActor


def load_policy(**kwargs):
    return BatchDutyActor(load_p10().parent, **kwargs)
