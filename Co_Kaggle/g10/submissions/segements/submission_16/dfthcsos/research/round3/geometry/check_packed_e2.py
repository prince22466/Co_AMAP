"""Compare a diagnostic archive against the official E2 kernel only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words, symmetric_from_lower
from dfthcsos.scoreinfra.reference import UPPER_ENERGY, check_fcidump, load_fixed_shifts, load_reference

from fe_veronese_gn import exact_error, target_fe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    with np.load(args.archive, allow_pickle=False) as a:
        u, w, words, edges = (a[k].copy() for k in ("u", "w", "words", "tree_edges"))
        bits = int(a["bits"])
    pair, target = target_fe()
    e2_packed = exact_error(pair, target, u, w)
    del target

    ref = load_reference(check_fcidump())
    shifts = load_fixed_shifts()
    n = ref["orbitals"]
    s = np.asarray(symmetric_from_lower(shifts["Hsym_lower"], n), dtype=np.float64)
    beta1 = float(shifts["H1_I"]) - .5 * float(np.trace(s))
    # The kernel needs slots for the N one-body rows and channel offsets.
    # Neither affects error_2. Dummy values are not accepted submission data.
    all_words = np.concatenate((np.zeros((n, n - 1), dtype=np.int64), words.reshape(-1, n - 1)))
    metrics = evaluate_dfthc_angle_words(all_words, w, np.zeros((w.shape[0], w.shape[2])),
                                         s, beta1, ref, brot=bits, tree_edges=edges,
                                         energy_upper=UPPER_ENERGY)
    e2_official = float(metrics["error_2"])
    np.testing.assert_allclose(e2_packed, e2_official, atol=2.e-12, rtol=2.e-12)
    print(json.dumps({"scope": "E2 kernel parity only; no circuit or full-verifier claim",
                      "archive": str(args.archive), "packed_e2_ha": e2_packed,
                      "official_word_kernel_e2_ha": e2_official,
                      "absolute_difference_ha": abs(e2_packed - e2_official)}))


if __name__ == "__main__":
    main()
