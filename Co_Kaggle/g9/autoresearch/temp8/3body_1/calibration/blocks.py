"""Move coherent contact blocks before releasing individual tiles."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from closure import load
from pilot import center,half,margin
from refit import checks,refit
from relax import relax

def group_labels(p,cap,seed):
    i,j=cKDTree(p[:,:2]).query_pairs(1.43,output_type="ndarray").T
    same=np.abs(np.sin(2*(p[i,2]-p[j,2])))<.15
    contact=margin(p[i],p[j])<.08
    edges=np.c_[i[same&contact],j[same&contact]]
    weight=np.linalg.norm(p[edges[:,0],:2]-p[edges[:,1],:2],axis=1)
    rng=np.random.default_rng(seed)
    order=np.argsort(weight+rng.uniform(0.,.04,len(weight)))
    parent=list(range(len(p)))
    members=[1]*len(p)
    def root(index):
        while parent[index]!=index:
            index=parent[index]
        return index
    for k in order:
        a,b=map(root,edges[k])
        if a!=b and members[a]+members[b]<=cap:
            parent[b]=a
            members[a]+=members[b]
    _,labels=np.unique([root(i) for i in range(len(p))],return_inverse=True)
    return labels

def block_model(p,labels):
    count=1+int(labels.max())
    mid=np.array([p[labels==i,:2].mean(axis=0) for i in range(count)])[labels]
    d=p[:,:2]-mid
    def transform(theta):
        x,y,a=theta.reshape(-1,3)[labels].T
        c,s=np.cos(a),np.sin(a)
        u=d[:,0]*c-d[:,1]*s
        v=d[:,0]*s+d[:,1]*c
        return np.c_[mid[:,0]+u+x,mid[:,1]+v+y,p[:,2]+a],np.c_[-v,u]
    return transform

def fit_blocks(p,labels,L):
    n=len(p)
    k=1+int(labels.max())
    transform=block_model(p,labels)
    i,j=np.triu_indices(n,1)
    use=labels[i]!=labels[j]
    i,j=i[use],j[use]
    eps=1e-6
    D=np.eye(3)*eps
    def loss(x):
        q,lever=transform(x)
        a,b=q[i],q[j]
        e=np.maximum(3e-8-margin(a,b),0.)
        live=e>0
        ap,bp=a[live],b[live]
        gradient=np.zeros_like(q)
        da=np.array([(margin(ap+d,bp)-margin(ap-d,bp))/(2*eps) for d in D]).T
        db=np.array([(margin(ap,bp+d)-margin(ap,bp-d))/(2*eps) for d in D]).T
        np.add.at(gradient,i[live],-2*e[live,None]*da)
        np.add.at(gradient,j[live],-2*e[live,None]*db)
        h=half(q[:,2,None])
        hgrad=(half(q[:,2]+eps)-half(q[:,2]-eps))/(2*eps)
        low=np.maximum(h-q[:,:2]+3e-8,0.)
        high=np.maximum(q[:,:2]+h-L+3e-8,0.)
        gradient[:,:2]+=2*(high-low)
        gradient[:,2]+=2*(high+low).sum(axis=1)*hgrad
        grad=np.zeros((k,3))
        np.add.at(grad,labels,np.c_[gradient[:,:2],gradient[:,2]+(gradient[:,:2]*lever).sum(axis=1)])
        return float(e@e+np.sum(low*low)+np.sum(high*high)),grad.ravel()
    bounds=[(-.25,.25),(-.25,.25),(-.16,.16)]*k
    r=minimize(loss,np.zeros(3*k),method="L-BFGS-B",jac=True,bounds=bounds,
               options={"maxiter":500,"ftol":1e-13})
    return transform(r.x)[0]

def run(job):
    p,n,old,L,limit,seed=job
    q=center(p,old)
    labels=group_labels(q,limit,seed)
    if limit>1:
        q=fit_blocks(q,labels,(old+L)/2)
    else:
        q,_,_=relax(q,(old+L)/2,500,.25,.16)
    q,o,w=relax(center(q,L),L,1000,.25,.20)
    r=refit(center(q,old),old-2e-8,.14)
    row={"n":n,"cap":limit,"blocks":len(set(labels)),"seed":seed,"residual":max(o,w),
         "lp_side":None if r is None else r[0]}
    if r is not None:
        v=checks(r[1])
        row["v20"]=v
        if all(c["side"] is not None for c in v.values()):
            row["side"]=max(float(c["side"]) for c in v.values())
            row["beats_gate"]=row["side"]<=L
    return row

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    d=load(args.archive)
    jobs=[]
    gates={28:5.824842912843968,106:10.823460047538225}
    olds={28:5.828427578373095,106:10.828428078186548}
    for n in gates:
        jobs.extend((d[n],n,olds[n],gates[n],k,s) for k,s in [(1,0),*product((2,4,8,16),range(5))])
    with ProcessPoolExecutor(5) as pool:
        report=list(pool.map(run,jobs))
    args.out.write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    main()
