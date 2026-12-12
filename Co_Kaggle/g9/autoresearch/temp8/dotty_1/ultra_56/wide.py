"""Continuously refine void anchors and travel through the weakest edge as a small porter."""
import argparse, heapq, json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from autoresearch.common.geometry import bounds,groups
from ..vacancy_relax import check,repair_uniform,repair_fixed_axis
from ..ultra_exchange.multi_exchange import gate
from .transport import clearance,cloud,coherent,derive_groups,free,evaluate
S=Path(__file__).parent
def active_route(p,L):
    c,a,m,neighbors=cloud(p,L)
    # Anchor refinement is continuous, but bounded near the actual triangulation nodes;
    # neither its optimum nor edge samples constitute a global stationary-packing upper bound.
    zs=[]
    for i,base in enumerate(c):
        def obj(v):return -float(clearance(v[None,:2],v[2:3],p,L)[0])
        z0=np.r_[base,a[i]]
        b=[(v-.47,v+.47) for v in base]+[(a[i]-.37,a[i]+.37)]
        options=dict(maxiter=200,xatol=2e-6,fatol=1e-8,initial_simplex=np.vstack((z0,z0+np.diag([.09,.09,.13]))))
        opt=minimize(obj,z0,bounds=b,options=options,method='Nelder-Mead')
        z=opt.x if opt.fun<obj(z0) else z0
        zs.append([*z,-obj(z)])
    z=np.array(zs)
    # Sample actual linear path segments as well as optimized Voronoi centers.
    tt=np.linspace(.0,1.,15)
    A=np.radians(np.arange(-45.,46.,5.))
    caps={}
    for i,row in enumerate(neighbors):
        for j in row:
            if j<0 or (j,i) in caps:continue
            pp=(1-tt[:,None])*z[i,:2]+tt[:,None]*z[j,:2]
            w=clearance(np.repeat(pp,len(A),axis=0),np.tile(A,len(pp)),p,L).reshape(-1,len(A)).max(axis=1)
            caps[(i,j)]=caps[(j,i)]=float(w.min())
    order=np.argsort(-z[:,3])
    dest=[]
    for i in order:
        if all(np.linalg.norm(z[i,:2]-z[j,:2])>.63 for j in dest):dest.append(int(i))
    routes=[]
    for e in dest[:9]:
        best={}
        heap=[(-float(z[e,3]),0.,e,[e])]
        while heap:
            d,l,i,path=heapq.heappop(heap)
            if i in best:continue
            best[i]=(-d,l,path)
            for k in neighbors[i]:
                if k>=0 and k not in best:
                    width=caps[(i,k)]
                    heapq.heappush(heap,(-min(-d,width),l+float(np.linalg.norm(z[i,:2]-z[k,:2])),int(k),path+[int(k)]))
        rank=[(value[0]-.025*value[1]+.10*z[st,3],st) for st,value in best.items() if z[st,3]>.3 and 1.15<np.linalg.norm(z[st,:2]-z[e,:2])<3.6]
        if not rank:continue
        start=max(rank)[1];wide,dist,path=best[start];path=list(reversed(path))
        iz=np.rint(np.linspace(0,len(path)-1,4)).astype(int)
        need=z[np.array(path)[iz]]
        routes.append((start,e,wide,need,path))
    return z,routes
def run(p,L,R,trial,arm):
    start,end,wide,need,path=R
    A=(need[0] if arm=='guided' else need[-1])
    q=np.r_[p,[A[:3]]];labels=derive_groups(p,trial%3);history=[]
    # Nominally closed door: only a seed no larger than 0.24 traverses it, as
    # opposed to the fixed 0.30–0.61 size increase en route in the initial test.
    porter=min(.24,max(.10,.83*wide))
    for j,(step,w) in enumerate(((porter,.76),(porter,.70),(porter,.62),(porter,.53),(.42,.12),(.59,.07),(.73,.03),(.85,.015),(.93,.006),(.975,.001),(1.,0.))):
        aim=(need[min(j,3)] if arm=='guided' else need[-1])
        sizes=np.r_[np.ones(len(p)),step]
        q=coherent(q,sizes,L,labels,aim[:2],155,w)
        q,k=free(q,sizes,L,aim[:2],520 if step<1. else 1800,w)
        e,gg,peak=evaluate(q,sizes,L)
        history.append(dict(size=step,error=e,peak=peak,it=k,dist=float(np.linalg.norm(q[-1,:2]-aim[:2])),cap=float(clearance(q[-1:,:2],q[-1:,2],q[:-1],L)[0])))
    pp,span=repair_fixed_axis(np.c_[q[:,:2]+L/2,q[:,2]])
    r,w=check(pp) if span else (None,None)
    if r is None:
        pp,span=repair_uniform(q);r,w=check(pp)
    return r,w,history
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--baseline',required=True,type=Path);a.add_argument('--out',required=True)
    arg=a.parse_args()
    o=Path(arg.out);o.mkdir(parents=True,exist_ok=True)
    L=7.99975
    p=np.asarray(dict(groups(arg.baseline))[55],float)
    b=bounds(p);p[:,:2]-=[(b[0]+b[2])/2,(b[1]+b[3])/2]
    z,rs=active_route(p,L)
    receipt=dict(L=L,best_fixed_pose=z[np.argmax(z[:,3])].tolist(),routes=[],best={})
    print('max fixed-profile stationary sampled optimization',z[np.argmax(z[:,3])],flush=True)
    for t,R in enumerate(rs):
        for arm in ('guided','static'):
            r,w,history=run(p,L,R,t,arm)
            rec=dict(route=t,arm=arm,nodes=R[-1],original_bottleneck=R[2],history=history,side=w)
            print('r',t,arm,'bottleneck',R[2],'side',w,flush=True)
            if r is not None and (arm not in receipt['best'] or w<receipt['best'][arm]['side']):
                receipt['best'][arm]=dict(side=w,stats=gate(o/f'best56_{arm}.csv',56,r),route=t)
            receipt['routes'].append(rec)
            (o/'receipt.json').write_text(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
