"""Nonlinear signed SAT branch swaps around an independently recovered n18 witness."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from autoresearch.common.geometry import groups,save_candidates,bounds
from autoresearch.common.score_official import verify

GUARD=3e-8
REF=4.8228756555322985
CORNERS=np.array([[-.5,-.5],[-.5,.5],[.5,-.5],[.5,.5]])
def perpendicular(p):return np.stack((-p[...,1],p[...,0]),axis=-1)
def vectors(t):return np.stack((np.cos(t),np.sin(t)),axis=-1)
def centered(p):
    q=p.copy()
    l,b,r,t=bounds(q.tolist());L=max(r-l,t-b)
    q[:,:2]+=np.array([(L-l-r)/2,(L-b-t)/2])
    return q,L

class Branch:
    def __init__(self,n,choices):
        self.n=n;self.i,self.j=np.triu_indices(n,1)
        ch,s=choices.T
        self.i,self.j=np.where(ch<2,self.i,self.j),np.where(ch<2,self.j,self.i)
        self.s=s;self.o=ch%2
        k=len(ch)
        self.pi=np.repeat(np.arange(k),4)
        w=np.arange(n*16)
        self.wi=np.repeat(np.arange(n),16)
        self.wx=np.tile(np.repeat([0,1],2),n*4)
        self.wh=np.tile([0,1],n*8)
        self.ww=np.tile(np.repeat(np.arange(4),4),n)
    def calc(self,z,jac=False):
        L=z[-1];p=z[:-1].reshape(self.n,3);xy=p[:,:2]
        t=p[:,2]
        N=vectors(t[self.i]+self.o*np.pi/2)*self.s[:,None]
        U=vectors(t);V=perpendicular(U)
        H=U[:,None,:]*CORNERS[None,:,0,None]+V[:,None,:]*CORNERS[None,:,1,None]
        d=xy[self.j,None]+H[self.j]-xy[self.i,None]
        pair=np.einsum('nck,nk->nc',d,N)-.5
        points=xy[:,None]+H
        wall=np.stack((points,L-points),axis=-1).ravel()
        if not jac:return np.r_[pair.ravel(),wall]-GUARD
        r=np.arange(pair.size);I=self.i[self.pi];J=self.j[self.pi]
        dN=perpendicular(N)
        dh=perpendicular(H)
        R=np.zeros((len(r)+len(wall),len(z)))
        for k in (0,1):
            R[r,3*I+k]=-N[self.pi,k]
            R[r,3*J+k]=N[self.pi,k]
        R[r,3*I+2]=np.einsum('nck,nk->nc',d,dN).ravel()
        R[r,3*J+2]=np.einsum('nck,nk->nc',dh[self.j],N).ravel()
        wr=pair.size+np.arange(len(wall));ws=1-2*self.wh
        R[wr,3*self.wi+self.wx]=ws
        R[wr,3*self.wi+2]=ws*dh[self.wi,self.ww,self.wx]
        R[wr,-1]=self.wh
        return R

def edges(p):
    i,j=np.triu_indices(len(p),1)
    D=p[j,:2]-p[i,:2]
    A=vectors(p[:,2]);B=perpendicular(A)
    W=np.stack((A[i],B[i],A[j],B[j]),axis=1)
    vals=np.einsum('nij,nj->ni',W,D)
    g=abs(vals)-.5*(1+abs(np.cos(p[j,2]-p[i,2]))+abs(np.sin(p[j,2]-p[i,2])))[:,None]
    signs=np.where(vals>=0,1,-1); signs[:,2:]*=-1
    k=g.argmax(1)
    data=np.c_[k,signs[np.arange(len(i)),k]]
    return i,j,g,signs,data

def fit(p,L,choices,rad=.24,step=200):
    b=Branch(len(p),choices)
    radius=np.tile([rad,rad,1.2*rad],len(p))
    h=np.r_[p.ravel(),L+.001]
    cost=np.zeros_like(h);cost[-1]=1.
    res=minimize(lambda x:x[-1],h,jac=lambda x:cost,method='SLSQP',
                 bounds=[*zip(h[:-1]-radius,h[:-1]+radius),(L-1.,L+.5)],
                 constraints=[{'type':'ineq','fun':b.calc,'jac':lambda x:b.calc(x,True)}],
                 options={'maxiter':step,'ftol':8e-13})
    q=res.x[:-1].reshape(-1,3)
    worst=float(min(b.calc(res.x)))
    return res,q,worst

def serialization(out,q):
    n=len(q)
    save_candidates(out,{n:[[format(v,'.17g') for v in x]for x in q]})
    n,rows=list(groups(out))[0]
    routes={'direct':rows,'python':[[repr(float(v)) for v in r]for r in rows]}
    for k,m in [('pandas',None),('round_trip','round_trip')]:
        tmp=out.with_suffix('.parser_roundtrip.csv')
        pd.read_csv(out,float_precision=m).to_csv(tmp,index=False)
        routes[k]=list(groups(tmp))[0][1]
        tmp.unlink()
    return {k:verify((n,r))[2] for k,r in routes.items()}

def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('seed',type=Path);cli.add_argument('out',type=Path);cli.add_argument('--reference',type=float,default=REF);a=cli.parse_args()
    o=a.out;o.mkdir(exist_ok=True,parents=True)
    t=np.array([[.5,.5,0],[1.5,.5,0],[2.5,.5,0]])
    t,L=centered(t)
    _,_,_,_,choices=edges(t)
    mod=choices.copy();mod[2]=[1,1]
    fixed,_,f=fit(t,L,choices,rad=1.1)
    swap,u,s=fit(t,L,mod,rad=1.1)
    ctrl=serialization(o/'branch_control.csv',u)
    assert np.isclose(fixed.fun,3.,atol=2e-6) and np.isclose(swap.fun,2.,atol=2e-6) and min(f,s)>-1e-8 and all(ctrl.values())
    B=Branch(len(t),choices);t=np.r_[t.ravel()+np.random.default_rng(42).normal(0,.01,9),L]
    dv=np.random.default_rng(52).normal(0,1,len(t))
    err=np.max(abs((B.calc(t+1e-6*dv)-B.calc(t-1e-6*dv))/2e-6-B.calc(t,True)@dv))
    assert err<2e-8,err
    n,rows=list(groups(a.seed))[0]
    p,L=centered(np.asarray(rows,float));i,j,g,sg,choices=edges(p);pos=np.arange(len(i))
    base=g[pos,choices[:,0]]
    alternatives=[]
    for m in np.flatnonzero(base<.12):
        for k in range(4):
            c0=choices[m,0]
            if k%2==c0%2 or g[m,k]<-.37:continue
            alternatives.append((base[m]-g[m,k]+.3*abs(base[m]),m,k))
    primary=sorted(alternatives)[:24]
    couples=[(one,two)for a0,one in enumerate(primary[:12])for two in primary[a0+1:12]
             if len({i[one[1]],j[one[1]],i[two[1]],j[two[1]]})==3][:12]
    results=[]
    best=(99.,None)
    sets=[('base',[],.24)]+[('swap1',[b],.27)for b in primary]+[('swap2',list(q),.32)for q in couples]
    for lane,alt,rad in sets:
        choice=choices.copy()
        for _,k,c in alt: choice[k]=[c,sg[k,c]]
        res,q,v=fit(p,L,choice,rad)
        row=dict(arm=lane,changes=[[int(i[k]),int(j[k]),int(c),float(g[k,c])]for _,k,c in alt],
                 min_constraint=v,solver_side=float(res.fun),solver_status=int(res.status),iter=int(res.nit))
        if v>=-1e-8:
            cert=serialization(o/'trial.csv',q);row['cert']=cert
            if all(cert.values()):
                worst=max(map(float,cert.values()))
                if worst<best[0]:
                    (o/'best.csv').write_bytes((o/'trial.csv').read_bytes());best=(worst,alt)
        results.append(row)
        print(lane,len(results),res.status,round(float(res.fun),8),round(v,8),flush=True)
    report=dict(method='fixed seed; one/two alternate signed separators in near-contact neighborhood',n=n,
       reference=a.reference,seed_side=L,seed_hash=hashlib.sha256(a.seed.read_bytes()).hexdigest(),
       control={'stay':fixed.fun,'switch':swap.fun,'routes':ctrl,'jacobian_check':float(err)},
       results=results,best_exact_side=best[0],meaningful_score_offer=best[0]<a.reference-1e-7)
    (o/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
