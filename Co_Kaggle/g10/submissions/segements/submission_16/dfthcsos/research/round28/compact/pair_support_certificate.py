"""Optimistic chemistry rejection certificates for restricted FeMoCo group support."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from quantized_pursuit import read_target
from coupled_pair_chart import TARGET_SHA,Geometry,pair_hadamard,sha

def value_grad(A,m,v):
    ss=np.dot(v,v)
    eps=m*m-2*m
    den=np.sqrt(ss*ss+eps*np.sum(v**4))
    if den<=1.e-30:return 0.,np.zeros_like(v)
    Av=A@v
    top=v@Av
    dv=(2*ss*v+2*eps*v**3)/den
    return top/den,2*Av/den-top*dv/(den*den)

def witness(H,m):
    A=H-m*np.diag(np.diag(H))
    _,V=eigh(A,subset_by_index=(len(H)-1,len(H)-1),check_finite=False)
    starts=[np.ones(len(H)),V[:,0],np.sqrt(np.maximum(np.diag(H),1.e-16))]
    vals=[]
    for b in starts:
        b=b/np.linalg.norm(b)
        def obj(vec):
            f,d=value_grad(A,m,vec)
            return -f,-d
        sol=minimize(obj,b,method='L-BFGS-B',jac=True,
                     bounds=[(-5.,5.)]*len(b),options=dict(maxiter=120,ftol=1.e-14))
        vals.append((value_grad(A,m,b)[0],b))
        vals.append((value_grad(A,m,sol.x)[0],sol.x))
    t,v=max(vals,key=lambda x:x[0])
    M=np.outer(v,v)-m*np.diag(v*v)
    np.testing.assert_allclose(t,np.vdot(M,H)/np.linalg.norm(M),atol=5.e-13,rtol=0.)
    return dict(max_support=m,lower_Ha=max(0.,float(t)),witness_overlap_Ha=float(t),
                uniform_witness_Ha=float(value_grad(A,m,starts[0])[0]),
                support_certificate_vector=v.tolist())

def toy():
    H=np.ones((4,4));m=2
    z=witness(H,m)
    np.testing.assert_allclose(z['lower_Ha'],2.,atol=2.e-12)
    w=np.array(z['support_certificate_vector'])
    Q=np.outer(w,w)-m*np.diag(w*w)
    for i in range(len(w)):
        for j in range(i+1,len(w)):
            assert np.linalg.eigvalsh(Q[np.ix_([i,j],[i,j])])[-1]<1.e-12

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--width',type=int,nargs='+',default=[8,18,24,29,31,42,59])
    p.add_argument('--rotate',action='store_true')
    a=p.parse_args()
    toy()
    assert sha(a.s14)==TARGET_SHA
    T,pair,_=read_target(a.s14);g=Geometry(pair)
    rot_info=None
    if a.rotate:T,_,_,rot_info=pair_hadamard(T,g)
    ix=g.diag
    H=T[np.ix_(ix,ix)]
    items=[witness(H,m) for m in a.width]
    hs=H.sum()
    # Optional universal witness from rank(X)<=B and |tr X|²<=B ||X||_F².
    # This is much weaker than coordinate support and may be inconclusive.
    n=pair.n
    tr=np.trace(T)
    universal=[dict(max_group_row_rank=m,lower_Ha=float(max(0.,hs-m*tr)/
                        np.sqrt(n*n-2*m*n+m*m*len(T)))) for m in a.width]
    q=dict(scope=__doc__,s14_sha256=TARGET_SHA,known_answer_toy='PASS',
           restriction='Diagonal coefficients of every channel have at most m active orbital labels in the selected coordinate frame; arbitrary lateral mixing within those supports is allowed.',
           geometric_relaxation='Ignoring all other packed coordinates and grouping constraints only weakens the lower bound.',
           target_trace=float(tr),diagonal_block_sum=float(hs),rotation=rot_info,
           lower_bounds=items,rank_only_universal_bounds=universal)
    a.out.write_text(json.dumps(q,indent=2,allow_nan=False)+'\n')
    print([(x['max_support'],round(x['lower_Ha'],9)) for x in items],flush=True)

if __name__=='__main__':main()
