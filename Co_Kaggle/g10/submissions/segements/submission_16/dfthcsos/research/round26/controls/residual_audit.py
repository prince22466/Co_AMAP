"""Decompose fixed FeMoCo fit error into global span and within-span misses.

The witness is restricted to fixed orbital groups and does not bound new
physical charts or alternate assignments.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, qr, norm
from quantized_pursuit import read_target


def audit(t,pair,u,w):
    f=pair.feature(u);r,b,c=w.shape;nd=len(t)
    X=(w.transpose(0,2,1)@f).reshape(r*c,nd)
    g=X.T@X; res=t-g
    parts=[qr(v.T,mode="economic",check_finite=False)[0] for v in f]
    q=qr(np.column_stack(parts),mode="economic",check_finite=False)[0]
    h=q.T@t@q; fit=(X@q).T@(X@q)
    eres=h-fit
    orth_error=float(np.max(np.abs(q.T@q-np.eye(q.shape[1]))))
    contain=float(max(norm(v.T-z@(z.T@v.T)) for v,z in zip(f,parts)))
    span_res=float(norm(t-q@h@q.T))
    total=float(norm(res));inside=float(norm(eres))
    assert abs(total-np.hypot(span_res,inside))<1.e-9
    assert orth_error<1.e-10 and contain<1.e-9
    ev=eigh(h,eigvals_only=True,check_finite=False)
    rank_cap=min(r*c,len(h))
    free_tail=float(norm(np.minimum(ev,0.))**2+norm(np.maximum(ev[:-rank_cap],0.))**2)**.5
    support=[p.T@res@p for p in parts]
    leaks=np.asarray([eigh(v,subset_by_index=(len(v)-1,len(v)-1),eigvals_only=True,
                          check_finite=False)[0] for v in support])
    slack=1.e-8*max(1.,norm(t))
    # Shift on union span for sufficient dual feasibility in all local
    # subspaces. This certifies any sum of local PSD blocks, with no rank cap.
    shift=float(max(0.,max(leaks))+slack)
    adjusted_dot=float(np.vdot(res,t)-shift*np.trace(h)-slack)
    adjusted_norm=float(np.sqrt(max(0.,total**2-2*shift*np.trace(eres)+len(h)*shift**2))+slack)
    evr=eigh(eres,eigvals_only=True,check_finite=False)
    return dict(shape=[r,b,c],fitted_E2_Ha=total,global_span_floor_Ha=span_res,
        global_span_squared_error_share=span_res**2/total**2,
        within_union_residual_Ha=inside,best_in_union_rank_PSD_floor_Ha=float(np.hypot(free_tail,span_res)),
        maximum_group_positive_leak_Ha=float(max(leaks)),fitted_one_shot_group_certificate_Ha=max(0.,adjusted_dot/adjusted_norm),
        witness_shift=shift,projector_orthogonality_error=orth_error,checked_group_containment=contain,
        within_span_positive_spectral_Ha=float(norm(np.maximum(evr,0.))),
        within_span_negative_spectral_Ha=float(norm(np.minimum(evr,0.))),
        within_span_largest_16_abs_residual_Ha=float(norm(np.sort(np.abs(evr))[-16:])),
        possible_positive_group_direction_rank=sum(bool(x>0) for x in leaks))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("out",type=Path)
    p.add_argument("archives",type=Path,nargs="+")
    a=p.parse_args()
    t,pair,_=read_target(a.s14)
    recs=[]
    for f in a.archives:
        d=np.load(f,allow_pickle=False)
        z=audit(t,pair,d["u"],d["w"])
        z["archive_sha256"]=hashlib.sha256(f.read_bytes()).hexdigest()
        recs.append(z);print(z,flush=True)
    a.out.write_text(json.dumps(dict(s14_sha256=hashlib.sha256(a.s14.read_bytes()).hexdigest(),
                                    diagnostics=recs),indent=2)+"\n")
if __name__=="__main__":
    main()
