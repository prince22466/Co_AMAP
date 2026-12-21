"""Known-answer exact local PSD swap and global residual arithmetic."""
import numpy as np
from joint_reassign import compress, fit_pair


def main():
    H=np.array([[1.,0.,1.,0.],[0.,1.,0.,1.],[1.,0.,1.,0.],[0.,1.,0.,1.]])
    F=np.eye(len(H))
    q,B,h=compress(F,H)
    init=np.zeros((2,2,4))
    a=np.array([[0,1],[2,3]])
    b=np.array([[0,2],[1,3]])
    for ids,want in [(a,2.),(b,0.)]:
        score,w,x=fit_pair(B,h,ids,init,2,2)
        z=(w.transpose(0,2,1)@F[ids]).reshape(-1,4)
        xr=x.reshape(-1,4)
        np.testing.assert_allclose(z,xr@q.T,rtol=0.,atol=1.e-12)
        np.testing.assert_allclose(np.linalg.norm(H-z.T@z),want,rtol=0.,atol=1.e-12)
        np.testing.assert_allclose(score+np.sum(H**2),want**2,rtol=0.,atol=1.e-12)
    print("PASS: fixed physical ownership error 2; admissible swap reaches 0")


if __name__=="__main__":
    main()
