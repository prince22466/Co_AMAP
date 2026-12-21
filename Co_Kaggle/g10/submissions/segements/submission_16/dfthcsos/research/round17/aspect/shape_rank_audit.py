"""Fixed FeMoCo: measure assembled rank and same-group support by archive."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target
from atlas_support_gap import diagnose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s14", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args()
    target, pair, edges = read_target(args.s14)
    out = {}
    for path in args.archives:
        with np.load(path, allow_pickle=False) as dat:
            w = dat["w"]
            groups, width, cap = w.shape
            u = reconstruct_u_vectors(
                dat["actual"][pair.n:] / (1 << (int(dat["bits"]) - 1)), edges
            )
        mag = np.abs(u)
        ideal = np.where(mag < 1e-12, 0., np.where(mag > .99, np.sign(u), np.sign(u)*2**-.5))
        np.testing.assert_allclose(ideal, u, rtol=0., atol=5e-14)
        f = pair.feature(u).reshape(groups, width, -1)
        ideal_f = pair.feature(ideal).reshape(f.shape)
        x = (w.transpose(0, 2, 1) @ f).reshape(groups*cap, -1)
        # Work with singular values of the factor, rather than a formed Gram
        # matrix, to avoid squaring the condition number near the cutoff.
        singular = np.linalg.svd(x, compute_uv=False)
        relative = singular / singular[0]
        fit = x.T @ x
        rank_key = f"R{groups}B{width}C{cap}-{path.stem}"
        out[rank_key] = dict(
            archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            exact_E2_ha=float(np.linalg.norm(target-fit)),
            assembled_factor_rank_relative_cutoffs={str(tol): int((relative > tol).sum())
                                                    for tol in (1e-12, 1e-10, 1e-8, 1e-6)},
            assembled_singular_290_relative=float(relative[289]) if len(relative) >= 290 else None,
            ideal_support=diagnose(target, ideal_f),
            all_nonzero_float_support=diagnose(target, f),
        )
        print(rank_key, out[rank_key], flush=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")

if __name__ == "__main__":
    main()
