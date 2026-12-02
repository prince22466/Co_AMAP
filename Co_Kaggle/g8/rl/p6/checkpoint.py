"""Read P6 checkpoints and verify their P5 starting policy."""
import hashlib
from pathlib import Path

from ..p5.model import ResidualActor
from ..p5.train import decode_actor, read_json
from .model import ResponseActor

G8 = Path(__file__).resolve().parents[2]
P5_RUNS = G8 / "rl/p5/results"
PILOT = P5_RUNS / "pilot/best.json"


def load_pilot(path=PILOT):
    # Git may check out this JSON with CRLF on Windows. The committed pilot
    # and published P6 checkpoint use LF. Also recognize older raw CRLF hashes.
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    pilot, _ = decode_actor(lf)
    lf_digest = hashlib.sha256(lf).hexdigest()
    crlf_digest = hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()
    return pilot, lf_digest, crlf_digest


def load_checkpoint(path, *, pilot_path=PILOT):
    saved = read_json(path)
    pilot, lf_digest, crlf_digest = load_pilot(pilot_path)
    if saved["pilot_sha256"] not in (lf_digest, crlf_digest):
        raise ValueError("P5 checkpoint changed")
    residual = ResidualActor(tuple(saved["weights"]))
    return pilot, ResponseActor(residual, saved["response"]), saved
