"""Orthogonal-orbit invariant error floor on a fixed FeMoCo factorization."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh
from quantized_pursuit import PairBasis, read_target
from coupled_retract import x_from

def lower(t,xx,p):
    # Packed symmetric-pair action of a shared orbital rotation is orthogonal.
    # Hoffman–Wielandt allows all pair-space orthogonal maps, a relaxation.
    ref=eigvalsh(t,check_finite=False)
    spectrum=eigvalsh(xx@xx.T,check_finite=False)
    fit=np.pad(spectrum,(len(ref)-len(spectrum),0))
    by_spectrum=float(np.linalg.norm(ref-fit))
    # Single contraction C(T)[i,k] = sum_j T[i,j,k,j] is paired-space
    # equivariant and has norm <= sqrt(n) as a map on full Frobenius tensors.
    n=p.n
    packed=np.zeros((n,n),dtype=int);packed[p.i,p.j]=np.arange(len(t));packed[p.j,p.i]=np.arange(len(t))
    norms=np.zeros((n,n));norms[p.i,p.j]=p.d;norms[p.j,p.i]=p.d
    ref_c=np.zeros((n,n))
    for j in range(n):
        pos=packed[:,j];d=norms[:,j]
        ref_c+=t[np.ix_(pos,pos)]/(d[:,None]*d[None,:])
    xs=p.unpack(xx)
    fit_c=(xs.reshape(-1,n).T@xs.reshape(-1,n))
    by_contraction=float(np.linalg.norm(eigvalsh(ref_c)-eigvalsh(fit_c))/np.sqrt(n))
    combined=max(by_spectrum,by_contraction)
    actual=float(np.linalg.norm(t-xx.T@xx))
    assert combined<=actual+3.e-10
    return dict(packed_spectrum_floor_Ha=by_spectrum,contraction_spectrum_floor_Ha=by_contraction,
                combined_floor_Ha=combined,input_E2_Ha=actual,gate_Ha=.020,
                exclude_every_shared_rotation_with_fixed_coefficients=combined>.020+1.e-9)

def test():
    p=PairBasis(4)
    x=np.arange(20).reshape(2,10)/10
    t=x.T@x
    assert lower(t,x,p)['combined_floor_Ha']<2.e-14
    r=np.eye(10)*.02
    assert lower(t+r,x,p)['combined_floor_Ha']>.062

def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument('source',type=Path);q.add_argument('archive',type=Path);q.add_argument('output',type=Path)
    a=q.parse_args()
    test()
    t,p,_=read_target(a.source)
    d=np.load(a.archive,allow_pickle=False)
    x=x_from(d['u'],d['w'],p).reshape(-1,len(t))
    rec=lower(t,x,p)
    rec.update(seed_sha256=sha256(a.archive.read_bytes()).hexdigest(),
               source_sha256=sha256(a.source.read_bytes()).hexdigest(),known_answer='PASS',
               scope='Unquantized shared orbital rotations with every physical channel fixed in the starting coordinate system. Does not cover changing coefficients, independently moving groups, or re-rounding.')
    a.output.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    print(rec,flush=True)
if __name__=='__main__':main()
