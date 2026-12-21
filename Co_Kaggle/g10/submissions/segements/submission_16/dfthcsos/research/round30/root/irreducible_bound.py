"""Orthogonal invariant FeMoCo tensor cuts with an exact complementary split."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh
from quantized_pursuit import PairBasis, read_target
from coupled_retract import x_from

def full_symmetry(A,p):
    """Orthogonal projection onto fully symmetric fourth-order tensors."""
    indices=np.zeros((p.n,p.n),dtype=np.int64)
    factors=np.zeros_like(indices,dtype=float)
    indices[p.i,p.j]=np.arange(len(A));indices[p.j,p.i]=np.arange(len(A))
    factors[p.i,p.j]=p.d;factors[p.j,p.i]=p.d
    out=np.empty_like(A)
    k=p.i[None,:];l=p.j[None,:]
    for start in range(0,len(A),64):
        ix=slice(start,start+64)
        i=p.i[ix,None];j=p.j[ix,None]
        # Crossing is done on unpacked entries, before reapplying the
        # independent symmetric-pair isometry factors.
        t1=A[indices[i,k],indices[j,l]]/(factors[i,k]*factors[j,l])
        t2=A[indices[i,l],indices[j,k]]/(factors[i,l]*factors[j,k])
        out[ix]=(A[ix]+p.d[ix,None]*p.d[None,:]*(t1+t2))/3
    return (out+out.T)*.5

def wedge(A,p):
    """Equivariant representation of the complementary tensor on wedge²."""
    ij=np.zeros((p.n,p.n),dtype=np.int64)
    mult=np.zeros_like(ij,dtype=float)
    ij[p.i,p.j]=np.arange(len(A));ij[p.j,p.i]=np.arange(len(A))
    mult[p.i,p.j]=p.d;mult[p.j,p.i]=p.d
    hi,lo=np.tril_indices(p.n,k=-1)
    k=hi[None,:];l=lo[None,:];out=np.empty((len(hi),len(hi)))
    for start in range(0,len(hi),64):
        ix=slice(start,start+64)
        i=hi[ix,None];j=lo[ix,None]
        a=A[ij[i,k],ij[j,l]]/(mult[i,k]*mult[j,l])
        b=A[ij[i,l],ij[j,k]]/(mult[i,l]*mult[j,k])
        out[ix]=(a-b)*np.sqrt(4./3.)
    return (out+out.T)*.5

def cuts(a,b,p,split=True):
    uv=np.asarray(p.i==p.j,dtype=float)/np.sqrt(p.n)
    h=uv.copy();h[0]+=1.;h/=np.linalg.norm(h)
    # A simultaneous Householder similarity sends -identity direction to e0.
    def transform(A):
        ah=A@h
        return A-2*(h[:,None]*ah[None,:]+ah[:,None]*h[None,:])+4*(h@ah)*h[:,None]*h[None,:]
    A=transform(a);B=transform(b)
    trace=float(A[0,0]-B[0,0])
    cross=float(np.linalg.norm(A[0,1:])-np.linalg.norm(B[0,1:]))
    spectra=(eigvalsh(A[1:,1:],check_finite=False) if split else eigvalsh(A,check_finite=False))-(eigvalsh(B[1:,1:],check_finite=False) if split else eigvalsh(B,check_finite=False))
    sq=float(np.vdot(spectra,spectra))
    if split:sq+=trace**2+2*cross**2
    exact=float(np.linalg.norm(a-b))
    assert np.sqrt(sq)<=exact+1.e-9
    return dict(scalar_difference_Ha=trace,trace_to_traceless_norm_difference_Ha=cross,
                traceless_spectrum_distance_Ha=float(np.linalg.norm(spectra)),squared_bound_Ha2=sq,
                actual_E2_Ha=exact)

def audit(a,b,p):
    ap=full_symmetry(a,p);bp=full_symmetry(b,p)
    ar=a-ap;br=b-bp
    cuts_a=cuts(ap,bp,p)
    cuts_b=cuts(ar,br,p)
    uncut=cuts(a,b,p)
    a_w=wedge(ar,p);b_w=wedge(br,p)
    np.testing.assert_allclose(np.linalg.norm(a_w-b_w),np.linalg.norm(ar-br),rtol=2.e-10,atol=2.e-12)
    w_floor=float(np.linalg.norm(eigvalsh(a_w,check_finite=False)-eigvalsh(b_w,check_finite=False)))
    total=cuts_a['squared_bound_Ha2']+max(cuts_b['squared_bound_Ha2'],w_floor**2)
    orig=np.linalg.norm(a-b)
    np.testing.assert_allclose(orig**2,cuts_a['actual_E2_Ha']**2+cuts_b['actual_E2_Ha']**2,
                               rtol=2.e-10,atol=2.e-12)
    return dict(whole_scalar_traceless=uncut,totally_symmetric=cuts_a,complement=cuts_b,
                split_combined_floor_Ha=float(np.sqrt(total)),
                wedge_complement_spectrum_floor_Ha=w_floor,
                best_lower_bound_Ha=float(np.sqrt(max(total,uncut['squared_bound_Ha2']))),
                current_E2_Ha=float(orig))

def test():
    p=PairBasis(4)
    d=len(p.i)
    rng=np.random.default_rng(8149)
    z=rng.normal(size=(d,d));a=z+z.T
    z=rng.normal(size=(d,d));b=z+z.T
    x=full_symmetry(a,p)
    np.testing.assert_allclose(full_symmetry(x,p),x,rtol=0.,atol=2.e-14)
    assert abs(np.vdot(x,a-x))<2.e-13
    q=np.linalg.qr(rng.normal(size=(p.n,p.n)))[0]
    sym=p.unpack(np.eye(d))
    mat=q.T@sym@q
    L=mat[:,p.i,p.j]*p.d
    np.testing.assert_allclose(full_symmetry(L.T@a@L,p),L.T@x@L,rtol=0.,atol=4.e-14)
    assert audit(a,L.T@a@L,p)['best_lower_bound_Ha']<3.e-13
    assert audit(a,b,p)['best_lower_bound_Ha']>0

def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument('source',type=Path);q.add_argument('archive',type=Path);q.add_argument('output',type=Path)
    a=q.parse_args()
    test()
    t,p,_=read_target(a.source)
    d=np.load(a.archive,allow_pickle=False)
    x=x_from(d['u'],d['w'],p).reshape(-1,len(t))
    rec=audit(t,x.T@x,p)
    sha=lambda p:sha256(p.read_bytes()).hexdigest()
    rec.update(seed_sha256=sha(a.archive),source_sha256=sha(a.source),known_answer='PASS',
               scope='Common exact continuous coordinate conjugation with fixed starting group coefficients. No restriction on moving different groups, changing coefficients or rounding errors that can change tensor invariants.')
    a.output.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    print(rec,flush=True)
if __name__=='__main__':main()
