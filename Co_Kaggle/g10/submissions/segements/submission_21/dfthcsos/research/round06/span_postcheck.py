"""After a compact real dictionary clears the relaxed FeMoCo screen, audit grouping and rounding separately."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve, qr


def angles_on_tree(orbitals, edges):
    """Inverse ordered Givens encoding of real unit rows on the supplied tree."""
    work = orbitals.copy()
    theta = np.empty((len(work),len(edges)))
    for i in range(len(edges)-1,-1,-1):
        p,c = edges[i]
        theta[:,i] = np.arctan2(work[:,c],work[:,p])/np.pi
        work[:,p] = np.hypot(work[:,p],work[:,c])
        work[:,c] = 0.
    if np.max(np.abs(work[:,0]-1.)) > 1e-10 or np.max(np.abs(work[:,1:])) > 1e-10:
        raise ValueError("the supplied edges are not a root-0 Givens tree")
    return theta


def pair_features(u,p,q,scale):
    return u[:,p]*u[:,q]*scale


def floor_for_features(target,feat):
    basis = qr(feat.T,mode="economic",check_finite=False)[0]
    return float(np.linalg.norm(target-basis @ (basis.T @ target @ basis) @ basis.T))


def import_screen(path):
    spec = importlib.util.spec_from_file_location("compact_partition",path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifier",type=Path,required=True)
    parser.add_argument("--input",type=Path,required=True,help="S21 NPZ for FeMoCo reference and the Givens tree only")
    parser.add_argument("--orbitals",type=Path,required=True,help="new real scratch orbitals from span_optimize.py")
    parser.add_argument("--partition-source",type=Path,required=True,help="prior compact_partition.py certificate")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(args.verifier.resolve().parent))
    from dfthcsos.verify import load_inputs
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    data = load_inputs(args.input)
    n = data.num_orbitals
    with np.load(args.input,allow_pickle=False) as archive:
        edges = archive["tree_edges"]
    rows = np.load(args.orbitals,allow_pickle=False)
    if rows.shape!=(18,63,76) or n!=76:
        raise ValueError("expected the new compact 18x63x76 FeMoCo real orbitals")
    u = rows.reshape(-1,n).copy()
    u /= np.linalg.norm(u,axis=1,keepdims=True)
    p,q = np.tril_indices(n)
    scale = np.where(p==q,1.,np.sqrt(2.))
    target = data.ref["tei"][p[:,None],q[:,None],p[None,:],q[None,:]]*scale[:,None]*scale[None,:]
    I,S = (p==q).astype(float),data.S[p,q]*scale
    target += .5*(np.outer(I,S)+np.outer(S,I))
    P = pair_features(u,p,q,scale)
    real_floor = floor_for_features(target,P)
    output = {"shape":[18,63,23],"global_relaxed_real_floor_ha":real_floor,"threshold_ha":.02}
    if real_floor <= .02:
        screen = import_screen(args.partition_source)
        initial = np.arange(len(P)).reshape(18,63)
        dual = cho_solve(cho_factor(P@P.T),P)
        w_cov = (dual @ target) @ dual.T
        w_graph = w_cov**2
        np.fill_diagonal(w_graph,0.)
        new_partition = np.array(screen.partition(w_graph,np.arange(len(P)),63,18,np.random.default_rng(20261222)))
        output["grouped_real_cuts"] = {name:screen.lower_bound(P,blocks,target)
                                       for name,blocks in [("origin_groups",initial),("learned_covariance",new_partition)]}
        theta = angles_on_tree(u,edges)
        inv = reconstruct_u_vectors(theta,edges)
        output["float_tree_vector_abs_max"] = float(np.max(np.abs(inv-u)))
        if output["float_tree_vector_abs_max"]>1e-10:
            raise RuntimeError("tree inversion failed")
        output["rounded_relaxed_floor_ha"]={}
        for bits in (7,8,9,10,11,12):
            units = 1 << (bits-1)
            words = np.rint(theta*units).astype(np.int64)%(2*units)
            uq = reconstruct_u_vectors(words/units,edges)
            output["rounded_relaxed_floor_ha"][str(bits)] = floor_for_features(target,pair_features(uq,p,q,scale))
    else:
        output["skip_reason"] = "real relaxed error exceeds 20 mHa; no quantization or grouped study"
    args.output.write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output,indent=2))

if __name__=="__main__":
    main()
