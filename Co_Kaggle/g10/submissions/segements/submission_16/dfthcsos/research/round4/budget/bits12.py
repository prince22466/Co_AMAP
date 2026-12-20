"""One- and two-bit hard chemistry check on the fixed FeMoCo target."""
import argparse
import json
from pathlib import Path
import numpy as np
from frozen_dictionary import target

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g10", type=Path, required=True)
    parser.add_argument("--fcidump", type=Path, required=True)
    p = parser.parse_args()
    N, i, j, _, G = target(p.g10, p.fcidump)
    diagonal = i == j
    outside = G.copy()
    outside[np.ix_(diagonal, diagonal)] = 0.
    print(json.dumps(dict(orbitals=N, bits_excluded=[1, 2],
                          error2_lower=np.linalg.norm(outside), chemistry_gate=.020)))

if __name__ == "__main__":
    main()

