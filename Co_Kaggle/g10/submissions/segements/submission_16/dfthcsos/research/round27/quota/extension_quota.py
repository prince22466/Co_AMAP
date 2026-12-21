"""Optimistic extra-dimension quota for fixed retained FeMoCo packed rays."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, qr, norm
from quantized_pursuit import read_target

def quota(H, fixed, sizes, tolerance=.020):
    # Keep every column in the QR even if the input is dependent: giving
    # the relaxation extra directions can only weaken the lower bound.
    allQ=qr(fixed.T,mode="full",check_finite=False)[0]
    dim=min(len(fixed),len(H))
    U,V=allQ[:,:dim],allQ[:,dim:]
    miss=float(norm(fixed.T-U@(U.T@fixed.T)))
    assert miss<1.e-8
    if V.shape[1]==0:
        return dict(extra_needed_lower_bound_count=0,base_floor_Ha=0.,full_ambient_relaxation=True)
    m=V.T@H
    C=m@U;D=m@V
    D=.5*(D+D.T)
    S=2*(C@C.T)+D@D
    vals,Z=eigh(.5*(S+S.T),check_finite=False)
    vals=vals[::-1];Z=Z[:,::-1]
    eps=5.e-13*max(1.,norm(H)**2)
    assert min(vals)>=-eps
    vals=np.maximum(vals,0.)
    lower=np.sqrt(np.maximum(0.,np.r_[np.cumsum(vals[::-1])[::-1],0.]-eps))
    base=np.hypot(np.sqrt(2.)*norm(C),norm(D))
    assert abs(lower[0]-base)<1.e-8
    first=int(np.flatnonzero(lower<=tolerance)[0])
    rows=[]
    for k in sorted(set(sizes+[first,max(0,first-1)])):
        k=min(max(0,k),len(vals))
        a=Z[:,:k]
        # True residual of an unrestricted projection onto this particular
        # extension. Upper bound on the relaxed problem only, never on a
        # molecular chart with physically legal orbitals and grouped weights.
        cc=C-a@(a.T@C)
        dd=D-a@((a.T@D)@a)@a.T
        ub=np.hypot(np.sqrt(2.)*norm(cc),norm(dd))
        correction=norm(a.T@D - (a.T@D@a)@a.T)**2
        assert abs(ub**2 - (np.dot(vals[k:],np.ones(len(vals[k:])))+correction))<2.e-8
        rows.append(dict(extra_directions=k,lower_Ha=float(lower[k]),chosen_unrestricted_projection_Ha=ub,
                         rejects_append_only=bool(lower[k]>tolerance)))
    achieved=next((x for x in rows if x["chosen_unrestricted_projection_Ha"]<=tolerance),None)
    return dict(base_floor_Ha=base,basis_containment_error=miss,
        complement_dimension=len(vals),inherited_span_dimension=dim,
        extra_needed_lower_bound_count=first,first_sampled_unrestricted_witness=achieved,
        tolerance_Ha=tolerance,arithmetic_slack_squared_Ha=eps,samples=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("out",type=Path)
    p.add_argument("archives",type=Path,nargs="+")
    a=p.parse_args()
    # PSD toy used as a known-answer joint cross/outside screen.
    H=np.array([[1.,.3,0.],[.3,.09,0.],[0.,0.,.4]])
    ck=quota(H,np.eye(3)[:1],[1])
    row=next(x for x in ck["samples"] if x["extra_directions"]==1)
    np.testing.assert_allclose([row["lower_Ha"],row["chosen_unrestricted_projection_Ha"]],[.4,.4],atol=5.e-12)
    full,pair,_=read_target(a.s14)
    out=[]
    for p0 in a.archives:
        d=np.load(p0,allow_pickle=False);u=d["u"]
        shape=list(d["w"].shape); R,B,C=shape
        f=pair.feature(u).reshape(R*B,-1)
        res=quota(full,f,[j*B for j in (0,1,2,3,5)])
        res.update(shape=shape,archive_sha256=hashlib.sha256(p0.read_bytes()).hexdigest())
        out.append(res);print(json.dumps(res),flush=True)
    a.out.write_text(json.dumps(dict(s14_sha256=hashlib.sha256(a.s14.read_bytes()).hexdigest(),
                                    known_answer_psd_toy="PASS",results=out),indent=2)+"\n")
if __name__=="__main__":
    main()
