"""Combine independent group-partition cross witnesses for fixed FeMoCo charts."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh, norm, qr
from quantized_pursuit import read_target
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors


def sym(x):
    return (x+x.T)*.5


def q_full(x):
    return qr(x, mode="full", check_finite=False)[0]


def witnesses(H, groups, cuts):
    n=len(H)
    # Complete thin QR envelopes enlarge deficient physical group spans.
    local=[qr(g.T, mode="economic", check_finite=False)[0] for g in groups]
    cols=np.column_stack(local)
    Q=qr(cols, mode="economic", check_finite=False)[0]
    h=sym(Q.T@H@Q)
    bases=[Q.T@q for q in local]
    outside=H-(Q@h)@Q.T
    outside2=float(np.vdot(outside,outside))
    contain=max(float(norm(g.T-q@(q.T@g.T))) for g,q in zip(groups,local))
    envelope=float(norm(cols-Q@(Q.T@cols)))
    uerr=float(norm(Q.T@Q-np.eye(h.shape[0])))
    if max(contain,envelope,uerr)>1.e-9:
        raise ValueError((contain,envelope,uerr))
    # The inequality is also checked with the actual physical group envelope:
    # if W|g <= eps I for each g, shifting eps times U makes W polar to their PSD sum.
    def price(w):
        w=sym(w)
        ww=float(np.vdot(w,w))+outside2
        maxblk=max(float(eigvalsh(sym(p.T@w@p), check_finite=False)[-1]) for p in bases)
        # Numerical slack comfortably exceeds the measured envelopes, and
        # uses a full identity for leakage safety across the ambient space.
        eps=max(0.,maxblk)+1.e-9*max(1.,norm(H),norm(w))
        tr=float(np.trace(outside)+np.trace(w))
        prod=outside2+float(np.vdot(h,w))
        den=np.sqrt(ww-2*eps*tr+n*eps*eps)
        return dict(lower_Ha=max(0.,(prod-eps*float(np.trace(H))-eps)/den),
                    max_block_eigenvalue_Ha=maxblk, shift_Ha=eps,
                    correction_norm_Ha=eps*np.sqrt(n))
    ws=[]
    rec={}
    for name,pick in cuts.items():
        a=np.column_stack([p for p,v in zip(bases,pick) if v])
        b=np.column_stack([p for p,v in zip(bases,pick) if not v])
        u=q_full(b)[:,b.shape[1]:]
        v=q_full(a)[:,a.shape[1]:]
        x=(u@(u.T@h@v))@v.T
        w=sym(x)
        assert max(norm(u.T@b),norm(v.T@a))<1.e-9
        if norm(w)<1.e-13:
            continue
        w/=norm(w)
        ws.append(w)
        rec[name]=price(w*np.vdot(h,w))
    if not ws:
        ws.append(np.zeros_like(h))
    gram=np.array([[float(np.vdot(a,b)) for b in ws] for a in ws])
    dots=np.array([float(np.vdot(h,a)) for a in ws])
    alpha=np.linalg.pinv(gram,rcond=1.e-9,hermitian=True)@dots
    joint=price(sum(c*w for c,w in zip(alpha,ws)))
    return dict(packed_dim=n,union_dim=len(h),group_sizes=[p.shape[1] for p in bases],
                outside_floor_Ha=np.sqrt(outside2),single_cuts=rec,
                combined=joint,coefficients=alpha.tolist(),
                cuts={name:np.flatnonzero(pick).tolist() for name,pick in cuts.items()},
                group_containment_error=contain, union_envelope_error=envelope,
                union_orthogonality_error=uerr)


def partition(H, groups):
    r=len(groups)
    n=len(H)
    # Graph-independent spread and sequential blocks, plus a data-dependent
    # Fiedler partition using projected group group interactions.
    q=[qr(g.T, mode="economic", check_finite=False)[0] for g in groups]
    hp=[H@p for p in q]
    A=np.array([[norm(p.T@z)**2 for z in hp] for p in q])
    A=sym(A)
    np.fill_diagonal(A,0.)
    lap=np.diag(A.sum(axis=1))-A
    _,eig=np.linalg.eigh(lap)
    order=np.argsort(eig[:,1],kind="stable")
    fiedler=np.zeros(r,dtype=bool);fiedler[order[:r//2]]=True
    rng=np.random.default_rng(16)
    j=np.arange(r)
    return dict(alternating=(j%2==0), contiguous=j<r//2,fiedler=fiedler,
                dispersed=np.isin(j,rng.permutation(r)[:r//2]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("archive",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    h=np.array([[1.,.6,0.],[.6,1.,0.],[0.,0.,.7]])
    cases=np.eye(3)[:2].reshape(2,1,3)
    toy=witnesses(h,cases,{"one":np.array([True,False])})
    np.testing.assert_allclose(toy["combined"]["lower_Ha"],1.1,atol=2.e-8)
    H,pair,_=read_target(a.s14)
    d=np.load(a.archive,allow_pickle=False)
    r,b,c=d["w"].shape
    words=d["angle_words"] if "angle_words" in d else d["actual"]
    u=reconstruct_u_vectors(words[pair.n:]/(1<<(int(d["bits"])-1)),d["tree_edges"]).reshape(r,b,pair.n)
    np.testing.assert_allclose(u,d["u"],rtol=0.,atol=5.e-14)
    g=pair.feature(u).reshape(r,b,-1)
    rec=witnesses(H,g,partition(H,g))
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    rec.update(archive_sha256=sha(a.archive),s14_sha256=sha(a.s14),shape=[r,b,c],
               known_answer="2x2 off diagonal plus perpendicular 0.7 gives 1.1 Ha; PASS",
               scope="fixed packed group geometry only; no result for trainable groups")
    a.out.write_text(json.dumps(rec,indent=2)+"\n")
    print(json.dumps(rec),flush=True)


if __name__=="__main__":
    main()
