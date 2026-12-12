"""Entry point for the common residual evaluator."""

import hashlib

from ..p9.checkpoint import BEST, load_policy as load_p9
from .model import PredictiveActor


def load_policy():
    digest = hashlib.sha256(BEST.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != "fb47bf6e43b78781851418b52c31a8f222e5e33922a2102aa94b9d8911e55af0":
        raise ValueError("P10 expects the released P9 warm + timing checkpoint")
    return PredictiveActor(load_p9())
