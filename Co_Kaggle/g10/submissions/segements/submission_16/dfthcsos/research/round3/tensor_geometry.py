"""Veronese atom and image-tangent diagnostics for the fixed FeMoCo Gram."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from sparse_shape import pair_target


def positive_energy(eig, cap):
    eig=eig[eig>0][::-1][:cap]
    return float(eig @ eig)


def row_span(rows):
    _,s,v=np.linalg.svd(rows,full_matrices=False)
    return v[s>s[0]*1e-10].T


def budget(t, q, cap):
    atq=t@q
    h=q.T@atq
    eig=eigvalsh(0.5*(h+h.T),check_finite=False)
    norm2=float(np.square(t).sum())
    family_residual=float(np.sqrt(max(0.,norm2-positive_energy(eig,cap))))
    # Ambient fixed-rank Gram tangent can change every block except Q⊥ × Q⊥.
    tangent_floor=float(np.sqrt(max(0.,norm2-2*np.square(atq).sum()+np.square(h).sum())))
    return {"span_dimension":q.shape[1],"best_psd_error_in_span_ha":family_residual,
            "irreducible_ambient_first_order_error_at_this_span_ha":tangent_floor}


def load(path):
    with np.load(path,allow_pickle=False) as d:
        if "u" in d:
            u,w=d["u"],d["w"]
            if "words" in d:
                decoded=reconstruct_u_vectors(d["words"].reshape(-1,u.shape[-1]-1)/2**(int(d["bits"])-1),d["tree_edges"])
                np.testing.assert_allclose(decoded.reshape(u.shape),u,rtol=0,atol=2e-10)
            return u,w
        # These are the continuous or polished diagnostics emitted by the
        # compact fit lane, not directly scorable submission archives.
        return d["U"],d["W"]


def check_small():
    a=np.diag([4.,3.,2.])
    q=np.array([[1.],[0.],[0.]])
    out=budget(a,q,1)
    np.testing.assert_allclose(list(out.values())[1:],[np.sqrt(13),np.sqrt(13)],atol=1e-14)
    z=np.array([[2.,0.,0.]])
    dz=np.array([[5.,7.,11.]])
    change=z.T@dz+dz.T@z
    n=np.eye(3)-q@q.T
    np.testing.assert_array_equal(n@change@n,np.zeros((3,3)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("seeds",type=Path,nargs="+")
    a=parser.parse_args()
    check_small()
    t,_,n,_=pair_target()
    i,j=np.tril_indices(n)
    scale=np.where(i==j,1,np.sqrt(2.))
    tall=eigvalsh(t,check_finite=False)
    norm2=float(np.square(t).sum())
    rows=[]
    for path in a.seeds:
        u,w=load(path)
        r,b,c=w.shape
        u=u/np.linalg.norm(u,axis=-1,keepdims=True)
        f=u[:,:,i]*u[:,:,j]*scale
        x=(w.swapaxes(1,2)@f).reshape(r*c,-1)
        atom=row_span(f.reshape(r*b,-1))
        channel=row_span(x)
        row={
            "source":path.name,
            "shape":[r,b,c],
            "actual_error_ha":float(np.linalg.norm(t-x.T@x)),
            "unrestricted_rank_cap":r*min(b,c),
            "unrestricted_psd_error_at_rank_cap_ha":float(np.sqrt(max(0.,norm2-positive_energy(tall,r*min(b,c))))),
            "current_channel_span":budget(t,channel,r*min(b,c)),
            "all_atoms_span_ignoring_group_constraints":budget(t,atom,r*min(b,c)),
        }
        rows.append(row)
        print(json.dumps(row),flush=True)
    report={
        "scope":"Real FeMoCo only. Optimistic projection and local tangent diagnostics; not a new fit, verifier pass or global lower bound.",
        "method":"Rank-one orbital projectors are Veronese atoms in the isometric packed-pair basis. The positive spectral truncation of Q^T T Q is an optimistic refit in any fixed subspace Q. Q-perp × Q-perp is invisible to first-order Gram-factor changes evaluated at the current factor.",
        "chemistry_gate_error_2_ha":0.020,
        "rows":rows,
    }
    with a.out.open("x",encoding="utf-8") as file:
        json.dump(report,file,indent=2,allow_nan=False);file.write("\n")


if __name__=="__main__":
    main()
