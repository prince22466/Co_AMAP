"""Greedily build compact FeMoCo orbital dictionaries from the exact ERI target.

No S21 orbital rows, weights, or angle lookup are used. The S21 NPZ is provided
only as the existing verifier API's input handle for the packaged FCIDUMP and
fixed symmetry shift. The main gate is deliberately optimistic: unrestricted
signed covariance on the union of all new projectors, real angles, no groups.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import eigh, qr
from scipy.optimize import linear_sum_assignment


def from_packed(rows, p, q, scale, n):
    matrices = np.empty((*rows.shape[:-1], n, n))
    matrices[..., p, q] = matrices[..., q, p] = rows / scale
    return matrices


def to_packed(matrices, p, q, scale):
    return matrices[..., p, q] * scale


def affinity_clusters(components, p, q, scale, groups, channels, seed=20261222):
    """Balanced Lloyd on generator support Gram matrices, not S21 row partitions."""
    support = to_packed(components @ components, p, q, scale)
    support /= np.linalg.norm(support, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    selected = [int(np.argmax(np.linalg.norm(components.reshape(len(support),-1), axis=1)))]
    for _ in range(groups - 1):
        distances = np.maximum(0., 1 - np.max(support @ support[selected].T, axis=1))
        distances[selected] = 0
        selected.append(int(rng.choice(len(support), p=distances / distances.sum())))
    centers = support[selected]
    members = None
    for _ in range(12):
        _, slot = linear_sum_assignment(-np.repeat(support @ centers.T, channels, axis=1))
        new_members = np.argsort(slot).reshape(groups, channels)
        if members is not None and np.array_equal(members, new_members):
            break
        members = new_members
        centers = support[members].sum(1)
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    return members


def greedy_atoms(components, rank, p, q, scale):
    """Vector-valued orthogonal matching pursuit in symmetric rank-one atoms."""
    c, n, _ = components.shape
    src = to_packed(components, p, q, scale)
    current = src.copy()
    basis = np.empty((rank, src.shape[1]))
    orbitals = np.empty((rank, n))
    residual_history = []
    for it in range(rank):
        mat = from_packed(current, p, q, scale, n)
        strongest = np.argsort(-np.sum(current**2, axis=1), kind="stable")[:4]
        _, v = np.linalg.eigh(mat[strongest])
        starts = np.concatenate((v[...,0],v[...,-1]),axis=0)
        # Maxi-max step: optimize displacement along one mixed generator, then
        # choose by actual marginal gain after removing all existing atoms.
        seeds = [starts]
        start_atoms = starts[:, p] * starts[:, q] * scale
        initial_gain = np.sum((start_atoms @ current.T)**2, axis=1)
        best = starts[[int(np.argmax(initial_gain))]]
        for _ in range(3):
            values = (best[:,p]*best[:,q]*scale) @ current.T
            mixed = from_packed(values @ current,p,q,scale,n)[0]
            vals, vecs = eigh(mixed, check_finite=False)
            best = vecs[:, [int(np.argmax(abs(vals)))]].T
            seeds.append(best)
        candidates = np.concatenate(seeds,axis=0)
        orth = candidates[:,p]*candidates[:,q]*scale
        for _ in range(2):
            orth -= (orth @ basis[:it].T) @ basis[:it]
        norms = np.linalg.norm(orth, axis=1)
        good = norms > 1e-10
        if not np.any(good):
            raise RuntimeError(f"all candidate atoms dependent at {it=}")
        orth[good] /= norms[good,None]
        gains = np.sum((current @ orth.T)**2,axis=0)
        gains[~good] = -1
        k = int(np.argmax(gains))
        orbitals[it], basis[it] = candidates[k], orth[k]
        current -= (current @ basis[it])[:,None] * basis[it]
        if (it+1)%16==0 or it+1==rank:
            residual_history.append((it+1,float(np.linalg.norm(current))))
    fitted = (src @ basis.T) @ basis
    return orbitals, fitted, residual_history


def projection_lower_bound(target, features):
    # If columns are rank-deficient QR may add arbitrary dimensions. Enlarging
    # the allowable span only makes this a more optimistic lower bound.
    basis = qr(features.T, mode="economic", check_finite=False)[0]
    projected = basis @ ((basis.T @ target) @ basis) @ basis.T
    return np.linalg.norm(target-projected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifier",type=Path,required=True,help="official dfthcsos directory")
    parser.add_argument("--input",type=Path,required=True,help="any valid S21 FeMoCo NPZ, reference handle only")
    parser.add_argument("--output",type=Path,required=True,help="output JSON file")
    parser.add_argument("--shape",type=int,nargs=3,action="append",default=None,metavar=("R","B","C"))
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(args.verifier.resolve().parent))
    from dfthcsos.verify import load_inputs
    data = load_inputs(args.input)
    n = data.num_orbitals
    if n != 76:
        raise ValueError(f"expected 76 FeMoCo orbitals, found {n}")
    p,q = np.tril_indices(n)
    scale = np.where(p==q,1.,np.sqrt(2.))
    target = data.ref["tei"][p[:,None],q[:,None],p[None,:],q[None,:]]*scale[:,None]*scale[None,:]
    I,S = (p==q).astype(float),data.S[p,q]*scale
    target += .5*(np.outer(I,S)+np.outer(S,I))
    shapes = args.shape or [(18,63,23),(24,47,18)]
    num = max(r*c for r,b,c in shapes)
    eigenvalues, eigenvectors = eigh(
        target, subset_by_index=(len(target)-num, len(target)-1),
        check_finite=False, driver="evr",
    )
    if min(eigenvalues) < 0:
        raise ValueError("the requested retained chemical square roots must be positive")
    eigenvalues, eigenvectors = eigenvalues[::-1], eigenvectors[:, ::-1]
    result = []
    for r,b,c in shapes:
        started = time.monotonic()
        generator = np.sqrt(eigenvalues[:r*c, None]) * eigenvectors[:, :r*c].T
        components = from_packed(generator,p,q,scale,n)
        opt_unrestricted = np.linalg.norm(target - generator.T @ generator)
        members = affinity_clusters(components,p,q,scale,r,c)
        orbital_groups = []
        fitted = []
        traces = []
        for g in range(r):
            u, x, hist = greedy_atoms(components[members[g]],b,p,q,scale)
            orbital_groups.append(u)
            fitted.append(x)
            traces.append(hist)
        orbitals = np.concatenate(orbital_groups)
        features = orbitals[:,p]*orbitals[:,q]*scale
        x = np.concatenate(fitted)
        fixed_match = np.linalg.norm(target-x.T@x)
        lower = projection_lower_bound(target, features)
        row = {"shape":[r,b,c],"grouping":"balanced support-Gram clustering",
               "target_source":"packaged 76-orbital FeMoCo FCIDUMP and fixed shift",
               "kept_generators":r*c,"global_eigen_truncation_error_ha":float(opt_unrestricted),
               "greedy_grouped_error_ha":float(fixed_match),
               "optimistic_global_covariance_lower_bound_ha":float(lower),
               "threshold_ha":.02,"generator_group_membership":members.tolist(),
               "generator_residual_trace":traces,"seconds":time.monotonic()-started}
        result.append(row)
        args.output.write_text(json.dumps(result,indent=2)+"\n")
        print({k:v for k,v in row.items() if not k.startswith("generator_")},flush=True)

if __name__=="__main__":
    main()
