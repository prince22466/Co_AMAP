"""Retile an entire contact strand with one additional unit square and elastically advect both domains."""
import argparse, json, math, hashlib
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from autoresearch.common.geometry import bounds,groups
from ..vacancy_relax import check,repair_uniform,repair_fixed_axis
from ..ultra_exchange.multi_exchange import gate
from ..ultra_56.transport import coherent,evaluate,free

def fold(a):
    return (a+np.pi/4)%(np.pi/2)-np.pi/4
def strand_candidates(p):
    a=fold(p[:,2])
    ids=np.flatnonzero(abs(a)>.12)
    alpha=np.median(a[ids])
    out=[]
    for arm in (0,1):
        angle=alpha+arm*np.pi/2
        u=np.array([np.cos(angle),np.sin(angle)])
        v=np.array([-u[1],u[0]])
        D=p[ids,:2]@u;W=p[ids,:2]@v
        graph={}
        for i,k in enumerate(ids):
            l=D-D[i];d=abs(W-W[i])
            good=np.flatnonzero((l>.72)&(l<1.38)&(d<.65))
            rank=np.argsort(abs(l[good]-1)+.70*d[good])
            graph[int(k)]=ids[good[rank[:3]]].tolist()
        seen=set()
        def step(path):
            if len(path)>=3:
                key=tuple(path)
                if key not in seen:
                    seen.add(key)
                    xy=p[path,:2]
                    span=np.linalg.norm(xy[-1]-xy[0])
                    projection=np.diff(xy,axis=0)@v
                    regular=np.linalg.norm(projection)/np.sqrt(len(path)-1)
                    score=span+.17*len(path)-.72*regular
                    out.append((score,arm,np.array(path,dtype=int),angle))
            if len(path)>13:return
            for j in graph[path[-1]]:step(path+[j])
        for i in ids:step([int(i)])
    boards=[]
    for arm in (0,1):
        rank=sorted((r for r in out if r[1]==arm),key=lambda q:-q[0])
        keep=[]
        for r in rank:
            s=set(r[2])
            if all(len(s&set(x[2]))/max(len(s),len(x[2]))<.80 for x in keep):
                keep.append(r)
            if len(keep)>=12:break
        boards.append(keep)
    return [s for q in zip(*boards) for s in q]

def retile(p,ids,axis,amplitude,control=False,seed=0):
    ids=np.asarray(ids,dtype=int)
    m=len(ids);arc=p[ids,:2]
    base0,base1=arc[0],arc[-1]
    u=(base1-base0)/np.linalg.norm(base1-base0);v=np.array([-u[1],u[0]])
    longitudinal=(arc-base0)@u
    if np.min(np.diff(longitudinal))<.10:
        longitudinal=np.r_[0,np.cumsum(np.linalg.norm(np.diff(arc,axis=0),axis=1))]
    a=longitudinal/longitudinal[-1]
    zz=(arc-base0)@v
    s=CubicSpline(a,zz,bc_type='natural')
    grid=np.linspace(0,1,1001)
    # Exact center arc reindexing samples rather than inserting one tile at a
    # static void. A sin² bow has zero offset and zero slope at both end tips.
    x=base0+grid[:,None]*(base1-base0)+(s(grid)+amplitude*np.sin(np.pi*grid)**2)[:,None]*v
    length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))]
    t=np.interp(np.linspace(0,length[-1],m+1),length,grid)
    loc=base0+t[:,None]*(base1-base0)+(s(t)+amplitude*np.sin(np.pi*t)**2)[:,None]*v
    angle0=np.arctan2(u[1],u[0])
    angle=angle0+np.arctan2(s.derivative()(t)+amplitude*np.pi*np.sin(2*np.pi*t),np.linalg.norm(base1-base0))
    if control:
        angle=np.interp(t,[0.,.5,1.],[0.,angle0,0.])
    else:
        nalpha=fold(angle)
        median=np.median(fold(p[ids,2]))
        nalpha=median+fold(nalpha-median)
        angle=median+np.clip(nalpha-median,-.44,.44)
    angle[[0,-1]]=p[ids[[0,-1]],2]
    rest=np.delete(p,ids,axis=0)
    q=rest.copy()
    d=q[:,:2]-base0
    xx=d@u;orig_t=np.clip(xx/np.linalg.norm(base1-base0),0,1)
    yy=d@v-s(orig_t)
    bend=amplitude*np.sin(np.pi*orig_t)**2
    # The entire cross seam moves together, continuous across the interface.
    # A shorter transverse decay allows the distant axis domains to retain
    # their initial integer contacts while still remaining mobile later.
    decay=1.30+(seed%3)*.33
    w=np.exp(-np.abs(yy)/decay)
    q[:,:2]+=(bend*w)[:,None]*v
    q[:,2]+=np.clip(amplitude*np.pi*np.sin(2*np.pi*orig_t)/max(np.linalg.norm(base1-base0),.5),-.3,.3)*w*.36
    A=(orig_t>.5).astype(int);B=(yy>0).astype(int)
    C=(abs(fold(rest[:,2]))>.12).astype(int)
    labels=np.r_[4*C+2*A+B,np.full(len(loc),8,dtype=int)]
    allp=np.r_[q,np.c_[loc,angle]]
    return allp,labels,np.arange(len(q),len(allp)),dict(original_length=float(np.linalg.norm(np.diff(arc,axis=0),axis=1).sum()),new_arc=float(length[-1]),step_spacing=float(np.min(np.linalg.norm(np.diff(loc,axis=0),axis=1))),axis=axis)

def optimize(p,L,idx,ref,weight,steps):
    ss=np.ones(len(p))
    def f(z):
        q=z.reshape(-1,3)
        v,g,_=evaluate(q,ss,L)
        if weight:
            da=fold(q[idx,2]-ref[idx,2]);dx=q[idx,:2]-ref[idx,:2]
            v+=weight*(.27*np.sum(da*da)+np.sum(dx*dx))
            g[idx,2]+=.54*weight*da
            g[idx,:2]+=2*weight*dx
        return v,g.ravel()
    v=minimize(f,p.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=steps,ftol=1e-17,gtol=4e-9,maxls=40))
    q=v.x.reshape(-1,3);E,gg,peak=evaluate(q,ss,L)
    return q,dict(it=int(v.nit),loss=E,peak=peak)
def proof(q,L):
    q=np.c_[q[:,:2]+L/2,q[:,2]]
    lp,W=repair_fixed_axis(q)
    r,s=check(lp) if W else (None,None)
    if r is None:
        lp,W=repair_uniform(q);r,s=check(lp)
    return r,s
def control(path):
    s=2+1/np.sqrt(2)+2e-6;L=s+1
    p=np.asarray([[.5,.5,0],[s-.5,s-.5,0],[.5,s-.5,0],[s-.5,.5,0]]+
                  [[s+.5,y+.5,0] for y in range(3)]+[[x+.5,s+.5,0] for x in range(2)])
    p[:,:2]-=L/2
    q,g,j,geo=retile(p,[0,1],np.pi/4,.038,True)
    R=[]
    for w in (.014,.003,0.,0.):
        q,rec=optimize(q,L,j,q.copy(),w,880);R.append(rec)
    r,side=proof(q,L)
    assert side is not None and side<3.707125,(side,R)
    return dict(control=gate(path/'control10.csv',10,r),start_count=len(p),fit=R,geometry=geo)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--baseline',default='submission_13.csv')
    a.add_argument('--out',required=True)
    a.add_argument('--strands',type=int,default=10)
    args=a.parse_args()
    o=Path(args.out);o.mkdir(parents=True,exist_ok=True)
    L=11.992;start=L+.05
    p=np.asarray(dict(groups(Path(args.baseline)))[132],float)
    b=bounds(p);p[:,:2]-=[(b[0]+b[2])/2,(b[1]+b[3])/2]
    raw=strand_candidates(p);D=dict(target=L,baseline_sha=hashlib.sha256(Path(args.baseline).read_bytes()).hexdigest(),control=control(o),stages=[],best={})
    print('control10',D['control']['control']['raw'][2],flush=True)
    for t,(rank,ax,ids,ang) in enumerate(raw[:args.strands]):
        for arm,signed in (('straight',0.),('bow_positive',1.),('bow_negative',-1.)):
            amplitude=signed*((.55,.88,1.12)[(t//2)%3])
            q,labels,idx,geo=retile(p,ids,ang,amplitude,False,t)
            seed=q.copy()
            log=[]
            ssize=np.ones(len(q))
            for j,(box,weight,it) in enumerate(((12.048,.032,350),(12.022,.010,420),(12.002,.003,600),(L,0.,900),(L,0.,1200))):
                if j<3:q=coherent(q,ssize,box,labels,np.zeros(2),150,0.)
                q,r=optimize(q,box,idx,seed,weight,it);log.append(r|dict(box=box,weight=weight))
            r,s=proof(q,L)
            res=dict(trial=t,axis=ax,arm=arm,geom=geo,amplitude=amplitude,members=ids.tolist(),trace=log,side=s)
            print(t,ax,arm,'len',len(ids),'arc',round(geo['new_arc'],3),'res',round(log[-1]['peak'],6),'side',s,flush=True)
            if r is not None and (arm not in D['best'] or s<D['best'][arm]['side']):
                D['best'][arm]=dict(side=s,route=gate(o/f'best133_{arm}.csv',133,r),trial=t)
            D['stages'].append(res)
            (o/'receipt.json').write_text(json.dumps(D,indent=2))
if __name__=='__main__':main()
