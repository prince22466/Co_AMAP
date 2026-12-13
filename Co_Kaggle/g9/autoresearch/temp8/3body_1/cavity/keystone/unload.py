"""Loss of one square in a complete n+1 donor versus geometric/center recovery."""
from pathlib import Path
import math, json, hashlib, sys, itertools
import numpy as np
from decimal import Decimal
from scipy.optimize import linprog, minimize_scalar
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from choose import align
from transfer import length, read
from transfer_patch import verify,group,serialize
from cavity import half
from precision import polish

class Bank:
    def __init__(self,p,R):
        self.p=align(p);self.R=R; n=self.n=len(p)
        self.top=length(p)
        # All poses at fixed bearings fit in a disk of radius sqrt(1/2), so
        # more distant pairs cannot intersect anywhere within either center box.
        self.i,self.j=cKDTree(self.p[:,:2]).query_pairs(math.sqrt(2)*(1+2*R)+1e-8,output_type='ndarray').T
    def faces(self,q):
        # q supplies the bearings; separator choice is frozen from each start.
        i,j=self.i,self.j;a=q[i,2];b=q[j,2];ang=np.c_[a,a+np.pi/2,b,b+np.pi/2]
        U=np.stack((np.cos(ang),np.sin(ang)),axis=2); D=np.einsum('ic,ikc->ik',self.p[i,:2]-self.p[j,:2],U)
        H=half(a[:,None]-ang)+half(b[:,None]-ang)
        best=(abs(D)-H).argmax(1); ix=np.arange(len(i))
        return U[ix,best]*np.where(D[ix,best]>=0,1,-1)[:,None], H[ix,best]
    def make(self,q):
        n=self.n; i,j=self.i,self.j; u,hp=self.faces(q)
        ix=np.arange(len(i)).repeat(4);jx=np.c_[2*i,2*i+1,2*j,2*j+1].ravel()
        mat=coo_matrix((np.c_[-u,u].ravel(),(ix,jx)),shape=(len(i),2*n+1)).tocsr()
        K=2*n; wall=coo_matrix((np.tile([1,-1],K),(np.arange(K).repeat(2),np.c_[np.arange(K),np.full(K,K)].ravel())),shape=(K,K+1)).tocsr()
        from scipy.sparse import vstack
        self.A=vstack([mat,wall],format='csr')
        ht=np.repeat(half(q[:,2]),2); pos=self.p[:,:2].ravel()
        pad=1e-8
        self.rhs=np.r_[-hp-pad,-ht-pad]
        lo=np.maximum(pos-self.R,ht+pad);hi=pos+self.R
        self.bounds=np.r_[np.c_[lo,hi],[[0,self.top+2]]]
        self.q=q
    def solve(self,remove=None):
        n=self.n
        keep=np.ones(len(self.rhs),bool)
        if remove is not None:
            keep[:len(self.i)]=(self.i!=remove)&(self.j!=remove)
            keep[len(self.i)+2*remove:len(self.i)+2*remove+2]=False
        bb=self.bounds.copy()
        if remove is not None:bb[2*remove:2*remove+2]=[0.,0.]
        if np.any(bb[:,0]>bb[:,1]):return None
        lp=linprog(np.r_[np.zeros(2*n),1.],A_ub=self.A[keep],b_ub=self.rhs[keep],bounds=bb,method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'threads':1})
        if not lp.success:return None
        q=np.c_[lp.x[:-1].reshape(-1,2),self.q[:,2]]
        return (float(lp.fun),q if remove is None else np.delete(q,remove,axis=0))
def control(out):
    p=np.array([(x+.5,.5,0) for x in range(4)]+[(.5,1.5,0),(2.,1.5,0),(3.5,1.5,0)])
    z=Bank(p,1.25);z.make(z.p)
    rows=[]
    for i in range(len(p)):
        r=z.solve(i);assert r is not None
        bb=serialize(r[1]); ck=verify(bb,len(p)-1)
        assert all(x['reason']=='ok' for x in ck.values())
        crop=length(np.delete(p,i,axis=0))
        rows.append(dict(remove=i,crop=crop,side=r[0],v20=ck))
        if i==1:(out/'positive_control.csv').write_bytes(bb)
    assert min(x['crop'] for x in rows)>3.99 and rows[1]['side']<3.01 and rows[5]['side']>3.99
    return rows
def benchmark(src,out):
    out.mkdir(exist_ok=True,parents=True)
    (out/'controls.json').write_text(json.dumps(control(out),indent=2))
    donors=read(src,[151,152,290,291])
    screen=[]
    for target,donor in [(151,152),(290,291)]:
        p=donors[donor];base=length(donors[target]);q=Bank(p,.40);q.make(q.p)
        rows=[]
        for i in range(donor):
            r=q.solve(i);rows.append({'remove':i,'crop':length(np.delete(p,i,axis=0)),'side':None if r is None else r[0]})
        vals=[x for x in rows if x['side'] is not None];rank=sorted(vals,key=lambda v:v['side'])
        rec=dict(n=target,donor=donor,donor_side=length(p),target_side=base,finite_min=rank[0],release=length(p)-rank[0]['side'],rows=rows)
        screen.append(rec);print(target,rank[:3],rec['release'],flush=True)
    (out/'screen.json').write_text(json.dumps(screen,indent=2))
if __name__=='__main__':benchmark(*map(Path,sys.argv[1:3]))
