"""Known-answer conditional fitting for the spare FeMoCo ray slots."""
import numpy as np
from scipy.linalg import eigh
from donor_reallocation import select

def main():
    rg=np.random.default_rng(42)
    n=13
    w=rg.normal(size=(6,n))
    v=rg.normal(size=(4,n))
    h=w.T@w; residual=h-v.T@v
    u=np.linalg.qr(rg.normal(size=(n,4)))[0].T
    bank=rg.normal(size=(5,n))
    ind,report=select(1,bank,u,3,h,residual,v,2)
    truth=[]
    for row in bank:
        uu=np.linalg.qr(np.vstack((u,row)).T)[0]
        ev=eigh(uu.T@residual@uu,eigvals_only=True)
        truth.append(float(np.square(np.maximum(ev[-2:],0.)).sum()))
    assert int(ind[0])==int(np.argmax(truth))
    assert abs(report[0][2]-max(truth))<1e-10
    print("PASS: exact packed rank-c marginal candidate and score")
if __name__=="__main__":
    main()
