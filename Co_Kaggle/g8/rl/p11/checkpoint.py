from ..p10.checkpoint import load_policy as load_p10
from .model import TankActor


def load_policy():
    return TankActor(load_p10().parent)
