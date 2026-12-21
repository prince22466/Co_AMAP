"""Generate the three self-contained Kaggle notebooks from the pinned V53."""
from __future__ import annotations

import argparse

from .harness import LABELS, notebook_path, serialized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="reject stale output without writing")
    a = parser.parse_args()
    files = [(notebook_path(v), serialized(v).encode("utf-8")) for v in LABELS]
    for path, contents in files:
        if a.check:
            if not path.is_file() or path.read_bytes() != contents:
                raise SystemExit(f"Generated notebook differs: {path.name}")
        else:
            path.write_bytes(contents)
        print(path.name)


if __name__ == "__main__":
    main()
