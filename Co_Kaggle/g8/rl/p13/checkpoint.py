"""No additional training or weights; use the pinned P10 parent."""

from ..p10.checkpoint import load_policy as load_p10
from .model import DutyActor


def load_policy(*, coast=True, heat_feedback=True):
    return DutyActor(load_p10().parent, coast=coast, heat_feedback=heat_feedback)
