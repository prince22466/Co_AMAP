"""Known-answer exact matched Gram reconstruction and disjoint edge assignment."""
import numpy as np
from bridge_focus import select_edges,exact_triple

def main():
    rng=np.random.default_rng(12873)
    f=rng.normal(size=(3,5,12))
    w=rng.normal(size=(3,5,2))
    t=(w.transpose(0,2,1)@f).reshape(-1,12)
    target=t.T@t
    x=.7*t.reshape(3,2,12)
    ww,xx,trace=exact_triple(target,f,None,x,2,7)
    np.testing.assert_allclose(ww.transpose(0,2,1)@f,xx,atol=2.e-11,rtol=0.)
    assert trace[0]>trace[-1] and np.max(np.diff(trace))<1.e-9
    X=rng.normal(size=(9,2,12))
    edge=select_edges(X,target,6,3)
    assert len({g for j,k,h in edge for g in (j,k)})==6
    print("PASS: fixed-support three-group profile reproduces Gram and selected mentoring edges are disjoint.")
if __name__=="__main__":
    main()
