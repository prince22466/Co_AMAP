"""Reassemble the exact simulator command/loss NPZ archives; verify SHA-256."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent

def restore(label, output_dir):
    manifest = json.loads((ROOT / "archive_manifest.json").read_text())
    spec = manifest[label]
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / spec["filename"]
    if target.exists():
        existing = target.read_bytes()
        if len(existing) == spec["size_bytes"] and hashlib.sha256(existing).hexdigest() == spec["sha256"]:
            print(f"{label}: already verified {target}")
            return target
        raise FileExistsError(f"Refusing to overwrite unmatched file: {target}")
    digest, size = hashlib.sha256(), 0
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=output_dir, prefix=target.name + ".", delete=False) as out:
            temp = Path(out.name)
            for part in spec["parts"]:
                data = (ROOT / label / "data" / part["name"]).read_bytes()
                if len(data) != part["bytes"] or hashlib.sha256(data).hexdigest() != part["sha256"]:
                    raise ValueError(f"Corrupt shard: {part['name']}")
                out.write(data)
                size += len(data)
                digest.update(data)
        if size != spec["size_bytes"] or digest.hexdigest() != spec["sha256"]:
            raise ValueError(f"Archive hash mismatch: {label}")
        temp.replace(target)
        print(f"{label}: {target} ({size:,} bytes) SHA-256 {digest.hexdigest()}")
        return target
    finally:
        if temp is not None and temp.exists():
            temp.unlink()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", choices=("round1", "round2", "both"), default="both")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "restored")
    args = parser.parse_args()
    for label in ("round1", "round2") if args.round == "both" else (args.round,):
        restore(label, args.output_dir)
