"""Reconstruct the native-codebook final E2 with the official four-index math functions."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from codebook import compute_target

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for key in ('verifier','candidate','initial','trained','receipt','out'):
        a.add_argument('--'+key,type=Path,required=True)
    opt=a.parse_args()
    res=opt.candidate/'research'
    sys.path[:0]=[str(opt.verifier.resolve().parent),str((res/'round07').resolve())]
    from dfthcsos.verify import load_inputs
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_x,reconstruct_h2,reconstruct_u_vectors
    from grouped_train import orthonormalize_groups,pack_orbitals,project_initial
    m=load_inputs(opt.candidate/'submission.npz')
    r,b,c=m.w.shape
    n=m.num_orbitals
    with np.load(opt.candidate/'submission.npz',allow_pickle=False) as d:
        edges=d['tree_edges'];raw=d['angle_words']
    with np.load(opt.initial,allow_pickle=False) as d:initial=d['angle_words'].copy()
    initial[:,:5]=raw[:,:5]
    t,p,q,s=compute_target(m)
    orbit=reconstruct_u_vectors(initial[n:]/64.,edges).reshape(r,b,n)
    frame,V=orthonormalize_groups(pack_orbitals(orbit,p,q,s))
    coef,signs,_=project_initial(t,V,c,10,False)
    assert np.all(signs==1)
    w=frame.transpose(0,2,1)@coef
    del t,V,coef
    with np.load(opt.trained,allow_pickle=False) as d:final=d['angle_words']
    orbit=reconstruct_u_vectors(final[n:]/64.,edges).reshape(r,b,n)
    x=reconstruct_x(orbit,w)
    x=np.tril(x)+np.swapaxes(np.tril(x,k=-1),-1,-2)
    dh=reconstruct_h2(x)
    dh-=m.ref['tei'];diag=np.arange(n)
    dh[:,:,diag,diag]-=.5*m.S[:,:,None]
    dh[diag,diag,:,:]-=.5*m.S[None,:,:]
    e=float(np.linalg.norm(dh.ravel()))
    packed=json.loads(opt.receipt.read_text())['final_grouped_E2_ha']
    assert abs(e-packed)<1.e-8
    out=dict(official_four_index_math_E2_ha=e,packed_training_E2_ha=packed,
             abs_difference_ha=abs(e-packed),n_orbitals=n,shape=list(m.w.shape),
             scope='independent full ERI reconstruction on official packaged FeMoCo data; not a full verifier score')
    opt.out.write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':main()
