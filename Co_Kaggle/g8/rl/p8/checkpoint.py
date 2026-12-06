"""Load a candidate without silently changing its P7 dependency."""
import hashlib
import json
from pathlib import Path
from dataclasses import fields

from ..p7.checkpoint import load_p7
from .model import LoadActor, Settings

ROOT = Path(__file__).resolve().parent
P7 = ROOT.parent / "p7/results/best.json"
BEST = ROOT / "results/best.json"
SIGNATURE = "g8.p8.load-adaptive.v1"
P7_SHA256 = "13846bfe185a646cab136d235a4d27f9f45c5d8606a8f785d1015b6316f94e92"


def p7_digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def load_candidate(path=BEST):
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    return load_saved_candidate(saved)


def load_saved_candidate(saved):
    if saved["signature"] != SIGNATURE:
        raise ValueError("Invalid P8 signature")
    if (p7_digest(saved["p7"]) != P7_SHA256
            or saved["p7"] != json.loads(P7.read_text(encoding="utf-8"))):
        raise ValueError("P7 checkpoint changed")
    if set(saved["settings"]) != {f.name for f in fields(Settings)}:
        raise ValueError("Incomplete P8 settings")
    for key in ("cold_enabled", "warm_enabled"):
        if type(saved[key]) is not bool:
            raise ValueError(f"Invalid P8 flag: {key}")
    return LoadActor(load_p7(saved["p7"]), Settings(**saved["settings"]),
                     saved["cold_enabled"], saved["warm_enabled"])


def load_policy():
    """Default common.evaluate_all discovery hook."""
    return load_candidate()
