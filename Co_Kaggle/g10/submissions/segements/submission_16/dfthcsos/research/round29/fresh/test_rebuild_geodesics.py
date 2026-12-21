"""Known-answer leave-one-out weight and signed-cross lookahead."""
import numpy as np
from rebuild_geodesics import keep_scores,compressed_ray,pair_value,select


def main():
    H=np.array([[2.,0.,0.],[0.,-1.,2.],[0.,2.,-1.]])
    Q=np.array([[1.,0.,0.]])
    Z=np.eye(3)[1:]
    RQ=Q@H
    ZR=Z@H
    for i in range(2):
        a,b=compressed_ray(Q,Z,ZR,i)
        np.testing.assert_allclose(pair_value(Q,RQ,a,b,2),4.,rtol=0.,atol=1.e-13)
    a,b=compressed_ray(Q,Z,ZR,0,1)
    np.testing.assert_allclose(pair_value(Q,RQ,a,b,2),5.,rtol=0.,atol=1.e-13)
    ws=np.array([[1],[2]])
    selected,events=select(H,Z,Q,set(),2,ws,[(0,1)],2)
    assert selected==[0,1] and events[0]["paired"]
    F=np.array([[1.,.4,0.],[0.,1.,.2]])
    w=np.array([[.4,.8],[.9,.2]])
    cap,proof=keep_scores(F,w)
    X=w.T@F
    assert proof=="exact_leave_one_out"
    for i in range(len(F)):
        v=F[1-i]/np.linalg.norm(F[1-i])
        norm2=np.square(X-(X@v)[:,None]*v[None]).sum()
        np.testing.assert_allclose(cap[i],norm2,rtol=0.,atol=1.e-13)
    print("PASS: neither single ray gains; the paired signed cross term raises capture 4→5.")
    print("PASS: inverse Gram leave-one-out formula agrees with direct projection.")
if __name__=="__main__":
    main()
