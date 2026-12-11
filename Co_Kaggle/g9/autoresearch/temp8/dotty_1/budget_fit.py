"""Matched ablation of a global necessary rotation budget in pose fitting.

From g9: python -m autoresearch.temp8.dotty_1.budget_fit submissions/submission_13.csv out
Test both the 138-square chevron and a four-region vortex field. Enforce
the proved aggregate tilt rule at the target, not individual lower bounds.
A numerical augmented penalty cannot certify infeasibility.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from autoresearch.common.geometry import save_candidates
from .chevron_seed import start as chevron
from .ultra_transfer.line_budget import threshold
from .vacancy_relax import check, repair_fixed_axis, residual

L=11.99
N=138
REQ=threshold(N,L)['spacing_limit_screen']['unit_discount_required']

def discount_grad(a):
    c,s=np.cos(a),np.sin(a)
    w=abs(c)+abs(s)
    dw=-s*np.sign(c)+c*np.sign(s)
    return float(((w-1)/(w+1)).sum()),2*dw/(w+1)**2

def vortex(seed):
    rng=np.random.default_rng(815220+seed)
    x,y=np.meshgrid(np.arange(12),np.arange(12))
    x,y=x.ravel().astype(float),y.ravel().astype(float)
    x0,y0=np.where(x<6,2.5,8.5),np.where(y<6,2.5,8.5)
    d=np.stack((x-x0,y-y0),axis=-1)
    sign=np.where((x<6)==(y<6),1.,-1.)
    angle=sign*(.09+.025*(seed%4))
    c,s=np.cos(angle),np.sin(angle)
    points=np.column_stack((x0+c*d[:,0]-s*d[:,1],y0+s*d[:,0]+c*d[:,1],angle))
    # Drop vacancies near the four-way interface, not in a frozen donor.
    w=np.exp(-.65*np.minimum(abs(x-5.5),abs(y-5.5)))+.04
    points=np.delete(points,rng.choice(len(x),6,False,w/w.sum()),axis=0)
    points[:,:2]+=.51
    return points+rng.normal(0,[.01,.01,.006],points.shape)

def fit(p,weights,steps):
    records=[]
    q=p.copy()
    for weight in weights:
        def fun(z):
            loss,grad,_=residual(z,L)
            amount,deriv=discount_grad(z[2::3])
            defect=max(0.,REQ-amount)
            grad[2::3]-=2*weight*defect*deriv
            return loss+weight*defect**2,grad
        r=minimize(fun,q.ravel(),jac=True,method="L-BFGS-B",
                   options=dict(maxiter=steps,ftol=1e-18,gtol=1e-10,maxls=40))
        q=r.x.reshape(-1,3)
        loss,_,peak=residual(r.x,L)
        d,_=discount_grad(q[:,2])
        records.append(dict(weight=weight,nit=r.nit,loss=loss,peak=peak,discount=d,
                            rms_tilt=float(np.mean(((q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)**2)**.5)))
    repaired,side=repair_fixed_axis(q)
    verified=None
    rows=None
    if side is not None and side<12:
        rows,verified=check(repaired)
    return dict(stages=records,repaired_side=side,verified_side=verified),rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path); parser.add_argument("out",type=Path)
    parser.add_argument("--trials",type=int,default=5)
    parser.add_argument("--steps",type=int,default=600)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(121379)
    t=rng.uniform(-1.5,1.5,138); d=rng.normal(size=len(t))
    _,g=discount_grad(t)
    err=abs((discount_grad(t+1e-7*d)[0]-discount_grad(t-1e-7*d)[0])/2e-7-g@d)
    assert err<1e-6
    receipts=[]; offers={}
    for family,gen in (("chevron",lambda seed:chevron(seed)[0]),("vortex",vortex)):
        for t in range(a.trials):
            p=gen(t)
            for label,weights in (("free",(0.,0.,0.)),("angle_budget",(.02,.2,2.))):
                receipt,rows=fit(p,weights,a.steps)
                receipts.append(dict(family=family,trial=t,arm=label,**receipt))
                if rows is not None and (N not in offers or receipt["verified_side"]<offers[N][0]):
                    offers[N]=(receipt["verified_side"],rows)
                print(family,t,label,receipt["stages"][-1],receipt["repaired_side"],flush=True)
    save_candidates(a.out/"offers.csv",{n:r for n,(_,r) in offers.items()})
    result=dict(n=N,L=L,required_discount=REQ,gradient_error=err,steps=a.steps,
        baseline_sha256=hashlib.sha256(a.baseline.read_bytes()).hexdigest(),
        receipts=receipts,offers={n:x[0] for n,x in offers.items()})
    (a.out/"receipt.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":
    main()
