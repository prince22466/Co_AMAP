"""Compare loss, b7-angle gradient and reconstructed PSD Gram to tall SVD."""
import numpy as np
from fast_profile import profile
from profiled_angles import profile as oracle
from quantized_pursuit import PairBasis


def check():
    rng=np.random.default_rng(108)
    n=7
    p=PairBasis(n)
    edges=np.array([(0,i) for i in range(1,n)])
    a=rng.uniform(-2,2,(11,n-1))
    D=n*(n+1)//2
    b=rng.normal(size=(D,D))
    target=(b+b.T)/2
    k=rng.uniform(.25,1.5,a.shape)
    h=np.pi/64
    for A in [a,np.concatenate([a,a[:2]],axis=0)]:
        for rank in [1,6,30]:
            c=k if len(A)==len(a) else np.vstack([k,k[:2]])
            for pen in [0.,.30]:
                f,g=profile(A,target,p,edges,rank,pen,c,h)
                f0,g0=oracle(A,target,p,edges,rank,pen,c,h)
                np.testing.assert_allclose(f,f0,atol=2.e-10,rtol=0.)
                np.testing.assert_allclose(g,g0,atol=2.e-10,rtol=0.)
                f,u,w,x,_=profile(A,target,p,edges,rank,pen,c,h,True)
                f0,u0,w0,x0,_=oracle(A,target,p,edges,rank,pen,c,h,True)
                np.testing.assert_allclose(x.T@x,x0.T@x0,atol=2.e-10,rtol=0.)
                np.testing.assert_array_equal(u,u0)
                np.testing.assert_allclose(w.T@p.feature(u),x,atol=2.e-10,rtol=0.)
    print("PASS: Cholesky profile matches tall-SVD loss, gradients, and physical PSD Gram with rank-deficient fallback")


if __name__=="__main__":
    check()
