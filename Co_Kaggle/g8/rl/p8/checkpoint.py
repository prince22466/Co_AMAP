"""Load a candidate without silently changing its P7 dependency."""
import json
from pathlib import Path
from dataclasses import fields

from ..p7.checkpoint import load_p7
from .model import LoadActor, Settings

ROOT = Path(__file__).resolve().parent
P7 = ROOT.parent / "p7/results/best.json"
BEST = ROOT / "results/best.json"
SIGNATURE = "g8.p8.load-adaptive.v1"


def load_candidate(path=BEST):
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    if saved["signature"] != SIGNATURE:
        raise ValueError("Invalid P8 signature")
    if saved["p7"] != json.loads(P7.read_text(encoding="utf-8")):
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
