"""Local entry point; no learned or Kaggle-side artifacts."""

from ..p10.checkpoint import load_policy as load_p10
from .model import ParetoActor


def load_policy():
    return ParetoActor(load_p10().parent)
