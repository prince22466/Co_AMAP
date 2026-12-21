"""Known-answer finite-difference gradient on the molecular packed basis."""
import numpy as np
from quantized_pursuit import PairBasis
from projective_cohort import active_value_grad,retraction,tangent,rounding_merit,score_rounding

def main():
    rng=np.random.default_rng(4807)
    n=7
    p=PairBasis(n)
    u=rng.normal(size=(6,n))
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    x=rng.normal(size=(3,len(p.i)))
    target=x.T@x/12.
    js=np.arange(len(u))
    _,g,_,_=active_value_grad(u,p,target,4,js)
    s=rng.normal(size=u.shape)
    s=tangent(u,s)
    s/=np.linalg.norm(s)
    e=1.e-6
    xp,_=retraction(u,e*s); xm,_=retraction(u,-e*s)
    vp=active_value_grad(xp,p,target,4,js)[0]
    vm=active_value_grad(xm,p,target,4,js)[0]
    fd=(vp-vm)/(2*e)
    analytic=float(np.sum(g*s))
    np.testing.assert_allclose(analytic,fd,rtol=2.e-8,atol=2.e-9)
    print(f"PASS: physical-envelope directional derivative {analytic:.10g}; centered finite difference {fd:.10g}")
    W=rng.normal(size=(len(u),3))
    X=W.T@p.feature(u)
    old=target-X.T@X
    new,_=retraction(u,.17*rng.normal(size=u.shape))
    D=p.feature(new)-p.feature(u)
    pred=rounding_merit(target,D,W,X)
    b=W@X
    ub,_=score_rounding(D,np.linalg.norm(W,axis=1)**2,b,b@old,np.linalg.norm(old))
    for ids in ([0],[2],[3],[0,2],[0,2,4,5]):
        X2=X+W[ids].T@D[ids]
        dv=np.sum((target-X2.T@X2)**2)-np.sum(old**2)
        np.testing.assert_allclose(pred(ids),dv,rtol=0.,atol=2.e-11)
        if len(ids)==1: assert ub[ids[0]]>=dv-1.e-12
    print("PASS: fixed-weight subset price matches full reconstructed Gram and single-row bounds dominate.")
if __name__=="__main__":
    main()
