"""P9 only accepts the exact released P8 initializer as its parent."""
import json
from dataclasses import asdict, fields
from pathlib import Path
from ..p8.checkpoint import BEST as P8, load_saved_candidate, p7_digest
from .model import PlantActor, Settings

BEST = Path(__file__).parent / "results/best.json"
P8_SHA256 = "bf8fadb37e9f2e333a3196e7d2f4fd0fdcc0bec7ca5b036af997445278971cdd"
SIGNATURE = "g8.p9.plant-dispatch.v1"


def frozen_parent(raw=None):
    saved = json.loads(P8.read_bytes() if raw is None else raw)
    if p7_digest(saved) != P8_SHA256:
        raise ValueError("Released P8 checkpoint changed")
    return saved


def payload(settings):
    return {"signature": SIGNATURE, "p8_sha256": P8_SHA256,
            "settings": asdict(settings)}


def load_candidate(path=BEST):
    return load_saved_p9(Path(path).read_bytes())


def load_saved_p9(raw):
    saved = json.loads(raw)
    if saved["signature"] != SIGNATURE or saved["p8_sha256"] != P8_SHA256:
        raise ValueError("Invalid P9 parent or signature")
    if set(saved["settings"]) != {f.name for f in fields(Settings)}:
        raise ValueError("Incomplete P9 settings")
    return PlantActor(load_saved_candidate(frozen_parent()), Settings(**saved["settings"]))


def load_policy():
    return load_candidate()
