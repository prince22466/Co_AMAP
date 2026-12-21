"""Excluded cross-blocks in fixed FeMoCo group charts, via physical spans."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import qr, norm

from quantized_pursuit import read_target


def basis(f):
    q,r,_=qr(f,mode="economic",pivoting=True,check_finite=False)
    m=np.abs(np.diag(r))
    take=int(np.count_nonzero(m>2.e-10))
    return q[:,:take].copy()


def orth(f,q):
    return f-q@(q.T@f)


def lower(t,fa,fb,upper):
    # Any eligible M=Ma+Mb is PSD componentwise, with Ma/Mb supported
    # in the physical unions of their two disjoint group partitions.
    # Keep full thin QR envelopes, even if a bank has dependent rays.
    # Artificial columns only enlarge the model proof's allowed subspaces
    # and thus can only weaken its lower bound.
    a=qr(fa.T,mode="economic",check_finite=False)[0]
    b=qr(fb.T,mode="economic",check_finite=False)[0]
    p=qr(np.concatenate((a,b),axis=1),mode="economic",check_finite=False)[0]
    u=basis(orth(a,b))
    v=basis(orth(b,a))

    # U annihilates physical B, V annihilates physical A, up to measured
    # projection residue. Frobenius leakage bounds dominate spectral ones.
    err_a=norm(orth(fa.T,a))
    err_b=norm(orth(fb.T,b))
    assert max(err_a,err_b)<1.e-7
    span_dx=max(norm(orth(a,p)),norm(orth(b,p)))
    cross_dx=max(norm(u.T@b),norm(v.T@a))
    cross_envelope=norm(orth(u,p))+norm(orth(v,p))
    assert max(span_dx,cross_dx,cross_envelope)<1.e-6, (span_dx,cross_dx,cross_envelope)
    # trace(Ma)+trace(Mb)=trace(M), bounded by the incumbent error.
    # This makes the lower bound apply to every fit that can beat it.
    trace_bound=np.trace(t)+np.sqrt(len(t))*upper
    floor=norm(t-p@(p.T@t@p)@p.T)
    cross=norm(u.T@t@v)
    cross_blend=min(1.,norm(u.T@v)**2)
    span_floor=max(0.,floor-2.*span_dx*trace_bound-5.e-9)
    cross_floor=max(0.,cross-cross_dx*trace_bound-cross_envelope*upper-5.e-9)
    hardened=np.hypot(span_floor,cross_floor*np.sqrt(2./(1.+cross_blend)))
    assert hardened <= upper+2.e-8
    return dict(partition_rank=[int(a.shape[1]),int(b.shape[1])],
                span_floor_Ha=span_floor,cross_block_lower_Ha=cross_floor,
                cross_overlap_squared_upper=cross_blend,
                combined_lower_Ha=hardened,
                worst_span_leakage=span_dx,worst_cross_leakage=cross_dx,
                envelope_leakage=cross_envelope,trace_model_upper=trace_bound)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("archive",type=Path)
    p.add_argument("out",type=Path);p.add_argument("--upper",type=float,required=True)
    a=p.parse_args()
    toy=np.array([[1.,.6,0.],[.6,1.,0.],[0.,0.,.7]])
    ck=lower(toy,np.eye(3)[:1],np.eye(3)[1:2],1.2)
    np.testing.assert_allclose(ck["combined_lower_Ha"],1.1,rtol=0.,atol=2.e-8)
    d=np.load(a.archive,allow_pickle=False)
    t,pair,_=read_target(a.s14)
    f=pair.feature(d["u"])
    r=f.shape[0]
    rec={}
    for arm,ii in (("alternating",np.arange(r)%2==0),):
        f0=f[ii].reshape(-1,len(t))
        f1=f[~ii].reshape(-1,len(t))
        rec[arm]=lower(t,f0,f1,a.upper)
        print(arm,rec[arm],flush=True)
    sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    a.out.write_text(json.dumps(dict(archive_sha256=sha(a.archive),s14_sha256=sha(a.s14),
                                    known_answer_psd_toy="PASS",incumbent_upper_Ha=a.upper,arms=rec),indent=2)+"\n")

if __name__=="__main__":
    main()
