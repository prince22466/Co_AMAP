"""Research screen for compact FeMoCo group shapes on fixed S21 angle rows only."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve, qr, eigh


def split(graph, count, rng):
    """Balanced spectral bisection of squared row covariances plus swap refinement."""
    n = len(graph)
    lap = np.diag(graph.sum(0)) - graph
    _, vec = eigh(lap, subset_by_index=(1, 1))
    choices = [np.argsort(vec[:, 0]), np.argsort(-vec[:, 0]), rng.permutation(n)]
    best = None
    for order in choices:
        side = np.zeros(n, bool)
        side[order[:count]] = True
        for _ in range(2 * n):
            a, b = np.flatnonzero(side), np.flatnonzero(~side)
            score = graph[:, a].sum(1) - graph[:, b].sum(1)
            change = -score[a, None] + score[None, b] - 2*graph[np.ix_(a, b)]
            i, j = np.unravel_index(change.argmax(), change.shape)
            if change[i, j] <= 1e-14:
                break
            side[a[i]], side[b[j]] = False, True
        crossing = graph[np.ix_(side, ~side)].sum()
        if best is None or crossing < best[0]:
            best = (crossing, side)
    return best[1]


def partition(graph, rows, b, groups, rng):
    if groups == 1:
        assert len(rows) == b
        return [rows]
    k = groups // 2
    mask = split(graph[np.ix_(rows, rows)], k * b, rng)
    return (partition(graph, rows[mask], b, k, rng) +
            partition(graph, rows[~mask], b, groups - k, rng))


def lower_bound(features, blocks, target):
    """Certify a lower bound with cross projections, allowing any coefficients.

    Each group belongs to one side of a cut. Build Q_left orthonormal and
    orthogonal to *every* retained feature on the right, and Q_right vice
    versa. Shared features are in neither basis. Any same-group modeled
    matrix therefore disappears on Q_left.T @ fitted @ Q_right. This works
    even for unrestricted signed and unlimited-rank covariance weights.
    """
    r, b = blocks.shape
    rows, inv = np.unique(blocks, return_inverse=True)
    p = features[rows]
    gram = p @ p.T
    dual = cho_solve(cho_factor(gram), p)
    dual_error = float(np.max(np.abs(dual @ p.T - np.eye(len(p)))))
    if dual_error > 1e-8:
        raise RuntimeError(f"unreliable dual frame: {dual_error=}")
    # Conservative numerical diagnostics for leakage in the projected product:
    # write H=P.T M P with the union of allowed pairs. Its coefficient norm is
    # at most ||H||_F / lambda_min(PP.T); separate M into disjoint entries on
    # each side (assign shared entries to either), so each has norm <= ||M||_F.
    evmin = .5 * eigh(gram, subset_by_index=(0, 0), eigvals_only=True)[0]
    pnorm = 2 * np.sqrt(np.linalg.norm(gram, np.inf))
    target_norm = np.linalg.norm(target)
    cuts = [(np.arange(r) % 2 == 0), (np.arange(r) < r // 2)]
    cuts += [np.random.default_rng(seed).permutation(r)<r//2 for seed in range(2, 5)]
    owners = inv.reshape(r,b)
    witness = []
    for mask in cuts:
        left = np.unique(owners[mask])
        right = np.unique(owners[~mask])
        sole_left = np.setdiff1d(left, right, assume_unique=True)
        sole_right = np.setdiff1d(right, left, assume_unique=True)
        ql = qr(dual[sole_left].T, mode="economic", check_finite=False)[0]
        qr_ = qr(dual[sole_right].T, mode="economic", check_finite=False)[0]
        # Orthogonalize once more against the forbidden spans. The QR step
        # removes amplified residuals from the dual construction.
        bad_left = qr(p[right].T, mode="economic", check_finite=False)[0]
        bad_right = qr(p[left].T, mode="economic", check_finite=False)[0]
        ql = qr(ql - bad_left @ (bad_left.T @ ql), mode="economic", check_finite=False)[0]
        qr_ = qr(qr_ - bad_right @ (bad_right.T @ qr_), mode="economic", check_finite=False)[0]
        al, ar = ql.T @ p[right].T, qr_.T @ p[left].T
        error = max(np.max(np.abs(al)), np.max(np.abs(ar)))
        if error > 1e-8 or evmin <= 0:
            raise RuntimeError(f"unreliable numerical annihilation: {error=}, {evmin=}")
        alpha = (1 + np.linalg.norm(ql.T @ ql - np.eye(ql.shape[1]))) * (
                 1 + np.linalg.norm(qr_.T @ qr_ - np.eye(qr_.shape[1])))
        # pnorm includes ample slack for a slightly non-isometric Q.
        leak = pnorm * (np.linalg.norm(al) + np.linalg.norm(ar)) / evmin
        projected = np.linalg.norm((ql.T @ target) @ qr_)
        corrected = (projected - leak * target_norm) / (alpha + leak)
        witness.append({"groups_left": np.flatnonzero(mask).tolist(),
                        "lower_bound_ha": float(max(0, corrected - 1e-8)),
                        "raw_projected_target_ha": float(projected),
                        "annihilation_abs_max": float(error)})
    return {"lower_bound_ha": max(x["lower_bound_ha"] for x in witness),
            "biorthogonal_residual": dual_error,
            "cuts": witness,
            "lower_bound_relaxes_channel_rank_and_psd": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifier", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0,str(args.verifier.resolve().parent))
    from dfthcsos.verify import load_inputs
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    data = load_inputs(args.input)
    with np.load(args.input, allow_pickle=False) as f:
        u = reconstruct_u_vectors(f["angle_words"] / 64., f["tree_edges"])[76:]
    n = data.num_orbitals
    assert (data.w.shape,n)==((9,127,45),76)
    u /= np.linalg.norm(u,axis=1,keepdims=True)
    p,q = np.tril_indices(n)
    scale = np.where(p==q,1.,np.sqrt(2.))
    features = u[:,p]*u[:,q]*scale
    target = data.ref["tei"][p[:,None],q[:,None],p[None,:],q[None,:]]*scale[:,None]*scale[None,:]
    I,S = (p==q).astype(float),data.S[p,q]*scale
    target += .5*(np.outer(I,S)+np.outer(S,I))
    w = data.w
    cov = w @ w.transpose(0,2,1)
    graph = np.zeros((len(features),len(features)))
    for i in range(len(w)):
        graph[i*127:(i+1)*127,i*127:(i+1)*127] = cov[i]**2
    np.fill_diagonal(graph,0)
    xy = features @ features.T
    rng = np.random.default_rng(20261222)
    result = []
    specifications = [(18,63,23,9,0),(24,47,18,3,0),(18,63,23,9,4),(18,63,23,9,8),(18,63,23,9,16)]
    for r,b,c,clusters,anchors in specifications:
        for mode,metric in [('covariance',graph),('covariance-and-orbital',graph + 0.01 * graph.max() * xy**2)]:
            if anchors and mode != "covariance":
                continue
            blocks = []
            for cluster in np.array_split(np.arange(len(features)),clusters):
                relevance = graph[np.ix_(cluster,cluster)].sum(1)
                k = b*(r//clusters) - anchors*((r//clusters)-1)
                rows = cluster[np.argsort(-relevance,kind="stable")[:k]]
                parts = partition(metric,rows[anchors:],b-anchors,r//clusters,rng)
                blocks.extend([np.r_[rows[:anchors], i] for i in parts])
            blocks = np.array(blocks)
            removed = np.setdiff1d(np.arange(len(features)),blocks.ravel()).tolist()
            data = lower_bound(features, blocks, target)
            row = {"shape":[r,b,c],"mode":mode,"anchors_per_original_group":anchors,
                   "partition_rows":blocks.tolist(),"dropped_rows":removed,**data}
            result.append(row)
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(result,indent=2)+"\n")
            print({k:v for k,v in row.items() if k not in ('partition_rows','cuts')},flush=True)


if __name__=="__main__":
    main()
