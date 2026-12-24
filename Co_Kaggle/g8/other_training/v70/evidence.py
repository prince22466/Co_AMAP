"""Verify the frozen development evidence archive and optionally restore raw files."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "development_evidence.tar.gz"
MANIFEST = HERE / "development_evidence_manifest.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(unpack=False):
    expected = json.loads(MANIFEST.read_bytes())
    parts = expected.get("archive_parts", [])
    chunks = []
    for part in parts:
        name = PurePosixPath(part["path"])
        if name.is_absolute() or ".." in name.parts:
            raise ValueError(f"unsafe archive part: {name}")
        chunk = (HERE / str(name)).read_bytes()
        if len(chunk) != part["bytes"] or digest(chunk) != part["sha256"]:
            raise ValueError(f"archive part mismatch: {name}")
        chunks.append(chunk)
    archive_bytes = b"".join(chunks) if parts else ARCHIVE.read_bytes()
    if digest(archive_bytes) != expected["archive_sha256"] or (
        "archive_bytes" in expected and len(archive_bytes) != expected["archive_bytes"]
    ):
        raise ValueError("archive SHA-256 mismatch")
    files = expected["files"]
    seen = set()
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tar:
        for member in tar:
            name = member.name
            rel = PurePosixPath(name)
            if rel.is_absolute() or ".." in rel.parts or not member.isfile() or name in seen or name not in files:
                raise ValueError(f"unlisted, duplicate or unsafe entry: {name}")
            data = tar.extractfile(member).read()
            if {"bytes": len(data), "sha256": digest(data)} != files[name]:
                raise ValueError(f"content mismatch: {name}")
            seen.add(name)
    if seen != set(files):
        raise ValueError("archive is incomplete")
    if unpack:
        # Validate all destinations before writing any file; never overwrite a
        # different local measurement or follow a destination outside this folder.
        for name, metadata in files.items():
            dest = HERE / name
            if not dest.resolve().is_relative_to(HERE):
                raise ValueError(f"destination outside package: {name}")
            if dest.exists() and digest(dest.read_bytes()) != metadata["sha256"]:
                raise FileExistsError(f"refusing to overwrite {name}")
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tar:
            for member in tar:
                dest = HERE / member.name
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open("xb") as target, tar.extractfile(member) as source:
                        for chunk in iter(lambda: source.read(1024 * 1024), b""):
                            target.write(chunk)
    print(f"Verified {len(seen)} exact archived measurements. {'Restored.' if unpack else 'No files changed.'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--unpack", action="store_true")
    verify(p.parse_args().unpack)
