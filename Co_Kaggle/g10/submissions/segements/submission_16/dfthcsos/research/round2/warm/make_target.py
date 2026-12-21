"""Create the verifier-checked packed-pair input for the original merge probe."""
import argparse
from pathlib import Path
import numpy as np
from dfthcsos.verify import load_inputs
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from merge_probe import N, I, J, D, feature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bits", type=int, default=12)
    args = parser.parse_args()
    inputs = load_inputs(args.source)
    with np.load(args.source, allow_pickle=False) as archive:
        words = archive["angle_words"]
        tree = archive["tree_edges"]
        u = reconstruct_u_vectors(words / (1 << (args.bits - 1)), tree)
    r, b, _ = inputs.w.shape
    f = feature(u[N:]).reshape(r, b, -1)
    diagonal = (I == J).astype(float)
    ref = inputs.ref
    m = ref["tei"][I[:, None], J[:, None], I[None, :], J[None, :]].astype(float)
    s = np.asarray(inputs.S,float)
    m += 0.5 * (s[I,J,None] * diagonal[None,:] + diagonal[:,None] * s[I,J][None,:])
    m *= D[:, None] * D[None,:]
    with args.output.open("xb") as file:
        np.savez(file, i=I, j=J, norm=D, m=m, one=ref["h1_thc"], S=s,
                 beta=inputs.beta_1, ecore=ref["ecore"], u=u, f=f, w=inputs.w,
                 wb=inputs.W+inputs.w.sum(axis=1))


if __name__ == "__main__":
    main()
