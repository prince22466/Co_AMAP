"""Load P9 only with the P8 checkpoint from its training run."""

import hashlib
import json
from pathlib import Path

from ..p8.checkpoint import BEST as P8, load_candidate
from .model import HeatingTimingActor

SIGNATURE = "g8.p9.heating-timing.v1"
BEST = Path(__file__).resolve().parent / "results/best.json"
ZERO = (0.0,) * 8


def parent_digest():
    return hashlib.sha256(P8.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_policy(path=BEST):
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["signature"] != SIGNATURE or saved["p8_sha256_lf"] != parent_digest():
        raise ValueError("P9 checkpoint does not match the released P8 parent")
    return HeatingTimingActor(load_candidate(), saved["weights"])
