#!/usr/bin/env python3
"""Independent FeMoCo integer-word E2 referee; not a circuit score."""
import argparse
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np

from intake import pinned_verifier, require, write_json

N = 76


def replay(label, archive, brot, verify):
    require(1 <= brot <= 63, f"{label}: brot outside 1..63")
    require(archive.is_file() and not archive.is_symlink(),
            f"{label}: expected a regular NPZ")
    frozen = archive.read_bytes()
    sha = hashlib.sha256(frozen).hexdigest()
    with np.load(BytesIO(frozen), allow_pickle=False) as t:
        if "bits" in t:
            claimed = t["bits"]
            require(claimed.shape == () and np.issubdtype(claimed.dtype, np.integer) and
                    int(claimed) == brot, f"{label}: NPZ bits mismatch")
        if "angle_words" in t and "U" in t:
            params = {k: t[k] for k in ("U", "W", "H2_I", "H1_I", "Hsym_lower")}
            words = t["angle_words"]
            layout = "full table as supplied"
        else:
            u, w, words = (t[k] for k in ("u", "w", "words"))
            require(w.ndim == 3 and min(w.shape) > 0, f"{label}: malformed compact w")
            r, b, _ = w.shape
            require(u.shape == (r, b, N), f"{label}: malformed compact u")
            require(words.shape in ((r, b, N - 1), (r*b, N - 1)) and
                    np.issubdtype(words.dtype, np.integer),
                    f"{label}: compact words need R×B×75 or RB×75 integer entries")
            words = np.concatenate((np.zeros((N, N - 1), dtype=words.dtype),
                                    words.reshape(r*b, N - 1)))
            # The placeholder rows cannot affect official error_2. The official
            # loader replaces all symmetry shifts from its pinned benchmark.
            params = {"U": u, "W": np.asarray(w, dtype=np.float64),
                      "H2_I": np.asarray(w, dtype=np.float64).sum(axis=1),
                      "H1_I": np.array(0.), "Hsym_lower": np.zeros(N * (N + 1) // 2)}
            layout = "compact two-body words, zero native offsets, placeholder one-body rows"
        edges = t["tree_edges"]
    shape = params["W"].shape
    require(len(shape) == 3 and min(shape) > 0 and
            params["U"].shape == (shape[0], shape[1], N), f"{label}: factor shapes")
    require(words.shape == (N + shape[0]*shape[1], N - 1),
            f"{label}: official word count mismatch")
    begin = time.monotonic()
    inputs = verify.load_inputs(params)
    metrics = verify.evaluate_words(inputs, words, edges, brot)
    e2 = metrics["error_2"]
    require(math.isfinite(e2) and e2 >= 0, f"{label}: invalid e2")
    require(hashlib.sha256(archive.read_bytes()).hexdigest() == sha,
            f"{label}: archive changed while scoring")
    return {"label": label, "archive_sha256": sha, "archive_bytes": len(frozen),
            "shape": list(shape), "brot": brot, "layout": layout,
            "e2_ha": e2, "e2_limit_ha": verify.ERROR_2_THRESHOLD,
            "e2_over_limit": e2/verify.ERROR_2_THRESHOLD,
            "passes_e2_only": e2 <= verify.ERROR_2_THRESHOLD,
            "elapsed_s": round(time.monotonic()-begin, 6)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifier", type=Path, required=True)
    parser.add_argument("--case", nargs=3, metavar=("LABEL", "NPZ", "BROT"),
                        action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "Use a fresh --out path")
    verifier = args.verifier.resolve()
    signature = pinned_verifier(verifier)
    sys.path.insert(0, str(verifier.parent))
    from dfthcsos import verify
    require(Path(verify.__file__).resolve().parent == verifier,
            "Loaded verifier differs from pinned directory")
    records = []
    for label, file, bits in args.case:
        result = replay(label, Path(file), int(bits), verify)
        records.append(result)
        print(json.dumps(result, allow_nan=False), flush=True)
    require(pinned_verifier(verifier) == signature, "Reference/code changed during replay")
    write_json(args.out, {
        "scope": "Official FeMoCo word-only E2 diagnostic. No circuits or score.",
        "cases": records,
        "verifier_provenance": signature,
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    })


if __name__ == "__main__":
    main()

