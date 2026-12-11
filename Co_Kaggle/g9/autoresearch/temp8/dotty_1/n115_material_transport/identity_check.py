"""Full-scale n109/n110 transport identity control; not an n115 trial."""
import argparse, json, math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import bounds
from autoresearch.temp8.dotty_1.n115_material_transport.transport import donors,assign,update,exact,wrap,CAPACITY

def sample(q):
    grid=np.array([(u,v)for u in (-.375,-.125,.125,.375)for v in (-.375,-.125,.125,.375)])
    X=np.tile(grid,(len(q),1));A=np.repeat(q[:,2],CAPACITY);c,s=np.cos(A),np.sin(A)
    return np.repeat(q[:,:2],CAPACITY,axis=0)+np.c_[c*X[:,0]-s*X[:,1],s*X[:,0]+c*X[:,1]],A
def one(n,p,D):
    z=np.asarray(p,float)
    l,b,r,t=bounds(z);W=10.999999
    z[:,:2]+=[W/2-(l+r)/2,W/2-(b+t)/2]
    z[:,2]=wrap(z[:,2])
    P,B=sample(z)
    runs=[]
    for arm in (False,True):
        q=z.copy();hist=[]
        for k in range(6):
            owner,loss=assign(q,P,B,arm)
            expected=np.repeat(np.arange(n),CAPACITY)
            agree=int(np.count_nonzero(owner==expected))
            assert agree==len(owner)
            q,weight=update(q,P,B,owner,W)
            hist.append(dict(assigned_to_source=agree,assignments=len(owner),
                             center_drift=float(np.max(abs(q[:,:2]-z[:,:2]))),
                             angle_drift=float(np.max(abs(wrap(q[:,2]-z[:,2]))))))
        assert hist[-1]['center_drift']<1e-12
        M=exact(q,W,D,f'n{n}_{"balanced" if arm else "unconstrained"}_identity')
        assert M['side'] is not None and M['side']<W
        runs.append(dict(balanced=arm,trace=hist,exact=M))
    return dict(n=n,runs=runs)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);a.add_argument('out',type=Path);z=a.parse_args();D=z.out
    D.mkdir(exist_ok=True,parents=True)
    (D/'receipt.json').write_text(json.dumps(dict(control='six material reconstruction cycles from an exact, matched-count own layout; not n115',
                runs=[one(n,p,D)for n,p in donors(z.baseline).items()]),indent=2)+'\n')
if __name__=='__main__':main()
