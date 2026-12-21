#!/usr/bin/env python3
"""Verify the frozen FeMoCo B=10 rank witness without fitting the probe."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy.linalg import eigh
from shape_congruence import data
from dual_rank import test_synthetic


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--g10',type=Path,required=True)
    arg.add_argument('--fcidump',type=Path,required=True)
    arg.add_argument('--probe',type=Path,default=Path(__file__).with_name('b10_probe.json'))
    arg.add_argument('--out',type=Path,required=True)
    a=arg.parse_args()
    test_synthetic()
    n,i,j,ns,H,Hp=data(a.g10,a.fcidump)
    del Hp
    p=json.loads(a.probe.read_text())
    assert p["dimension"]==n and p["scale"] > 0
    vals=np.asarray(p['packed_entries'],dtype=np.float64)/p['scale']
    assert vals.shape==i.shape
    P=np.zeros((n,n));P[i,j]=vals;P[j,i]=vals
    eP=np.linalg.eigvalsh(P)
    assert eP[0]>.06  # generically all that is needed is PSD
    v=vals*ns
    D=.5*(P[i[:,None],i[None,:]]*P[j[:,None],j[None,:]]+
          P[i[:,None],j[None,:]]*P[j[:,None],i[None,:]])
    D*=ns[:,None];D*=ns[None,:]
    W=np.outer(v,v)-10*D
    cross=float(np.sum(H*W));norm2=float(np.sum(W**2))
    t=.0036
    M=H-t*W
    eigen,V=eigh(M,check_finite=True)
    orthogonality=float(np.linalg.norm(V.T@V-np.eye(len(eigen))))
    reconstruction=float(np.linalg.norm(M-(V*eigen)@V.T))
    assert orthogonality < 1e-9 and reconstruction < 1e-9
    # Account for deviation from exact orthogonality using the nearby
    # orthogonal polar factor. 1e-10 extra covers measured roundoff scale
    # generously, rather than claiming a formal interval arithmetic proof.
    spectrum_error=reconstruction+3*np.max(np.abs(eigen))*orthogonality+1e-10
    neg_res2=np.sum(eigen[eigen<0]**2)
    positive=eigen[eigen>0]
    offset=2*t*cross-t*t*norm2
    checks={}
    for k in (290, 1170, 1171):
        psd_res=float(np.sqrt(neg_res2+np.sum(positive[:-k]**2)))
        lb=float(np.sqrt(max(0.,max(0.,psd_res-spectrum_error)**2+offset)))
        checks[k]=dict(psd_residual=psd_res,lower_bound_mha=lb*1000)
    assert checks[1170]["lower_bound_mha"]>20.
    result={
       "scope":"FeMoCo fixed Hamiltonian; this is a numerical necessary rank bound for B=10, not a scored submission",
       "probe_sha256":hashlib.sha256(a.probe.read_bytes()).hexdigest(),
       "probe_min_eigenvalue":float(eP[0]),
       "B":10,"rank_at_least":1171,"chosen_fixed_multiplier":t,
       "trace_cross":cross,"stencil_norm_sq":norm2,
       "orthogonality_residual":orthogonality,"reconstruction_residual":reconstruction,
       "spectrum_error_reserve":float(spectrum_error),"checks":checks
    }
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(a.out.read_text(),end="")

if __name__=="__main__":
    main()
