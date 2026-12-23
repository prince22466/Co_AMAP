"""Cross-check a locally reconstructed QAT checkpoint using full four-index tensors.

No QROM, one-body fit or score is tested here. Compare to the output JSON from
quant_ste.py (not a competition submission). Only the official FeMoCo data are used.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--verifier',required=True,type=Path)
    a.add_argument('--input',required=True,type=Path)
    a.add_argument('--fit',required=True,type=Path)
    a.add_argument('--receipt',required=True,type=Path)
    opt=a.parse_args()
    sys.path.insert(0,str(opt.verifier.resolve().parent))
    from dfthcsos.verify import load_inputs
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_x, reconstruct_h2, reconstruct_u_vectors
    inp=load_inputs(opt.input)
    s=json.loads(opt.receipt.read_text())
    with np.load(opt.fit,allow_pickle=False) as f:
        words,w,edges=(f[k] for k in ('words','coefficients','tree_edges'))
    r,b,c=18,63,23
    if w.shape!=(r,b,c) or words.shape!=(r*b,75) or words.dtype!=np.uint8 or (words>127).any():
        raise ValueError("unexpected word/weight shape or codes")
    sha=hashlib.sha256(words.tobytes()).hexdigest()
    if sha!=s['best_word_sha256']: raise ValueError("mismatched training receipt")
    u=reconstruct_u_vectors(words/64.,edges)
    x=reconstruct_x(u.reshape(r,b,76),w)
    x=np.tril(x)+np.swapaxes(np.tril(x,k=-1),-1,-2)
    d=reconstruct_h2(x)
    d-=inp.ref['tei']
    ii=np.arange(76)
    d[:,:,ii,ii]-=.5*inp.S[:,:,None]
    d[ii,ii,:,:]-=.5*inp.S[None,:,:]
    e2=float(np.linalg.norm(d.ravel()))
    del d, x
    # Lower bound for ANY covariance refit on these fixed orbital projectors.
    # Economic QR gives an orthonormal superspace even in a rank-deficient case.
    from scipy.linalg import qr
    u=u/np.linalg.norm(u,axis=1,keepdims=True)
    lo,hi=np.tril_indices(76)
    metric=np.where(lo==hi,1.,np.sqrt(2.))
    feat=u[:,lo]*u[:,hi]*metric
    Q=qr(feat.T,mode="economic",check_finite=False)[0]
    target=inp.ref["tei"][lo[:,None],hi[:,None],lo[None,:],hi[None,:]]*metric[:,None]*metric[None,:]
    I,S=(lo==hi).astype(float),inp.S[lo,hi]*metric
    target+=.5*(np.outer(I,S)+np.outer(S,I))
    floor=float(np.linalg.norm(target-Q@(Q.T@target@Q)@Q.T))
    orig=float(s['best_grouped_PSD_word_E2_ha'])
    if abs(e2-orig)>1e-8: raise RuntimeError(f"E2 mismatch {e2} {orig}")
    print(json.dumps({'shape':[r,b,c],'precision_bits':7,'word_sha256':sha,
                      'full_tensor_E2_ha':e2,'training_packed_E2_ha':orig,
                      'abs_discrepancy':abs(e2-orig),'competition_limit_ha':.02,
                      'fixed_orbitals_unrestricted_refit_error_floor_ha':floor,
                      'scope':'independent two-body reconstruction only; not a score'},indent=2))


if __name__=='__main__': main()
