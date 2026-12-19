"""P24: transfer a training-building prior, then learn from the new building."""

from .checkpoint import load_policy
from .model import SimilarityAdaptiveActor

__all__ = ["SimilarityAdaptiveActor", "load_policy"]
