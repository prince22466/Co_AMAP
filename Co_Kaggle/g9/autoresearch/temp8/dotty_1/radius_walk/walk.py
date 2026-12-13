"""Common-size billiard assessment with matched independent and coherent moves."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from ..contact_branches.branches import centered,edges,fit,serialization

def radius(p,L):
    n=len(p);i,j=np.triu_indices(n,1)
    xy=p[:,:2];ti=p[:,2]
    u=np.stack((np.cos(ti),np.sin(ti)),axis=-1);v=u[:,::-1]*[-1,1]
    d=xy[j]-xy[i]
    R=np.stack((u[i],v[i],u[j],v[j]),axis=1)
    delta=ti[j]-ti[i]
    g=2*abs(np.einsum('pi,pki->pk',d,R)).max(axis=1)/(1+abs(np.sin(delta))+abs(np.cos(delta)))
    hh=(abs(u)).sum(axis=1)/2.
    w=np.minimum(xy,L-xy).min(axis=1)/hh
    pos=np.argmin(g); k=np.argmin(w)
    return (w[k],int(k)) if w[k]<g[pos] else (g[pos],int(i[pos]))

def launch(p,L,seed,arm,sweeps,mag):
    rng=np.random.default_rng(seed)
    q=p.copy();f,_=radius(q,L);best=(f,q.copy())
    accepted=0
    moved=(-1.,None)
    nav=.058 if mag is None else mag
    for s in range(sweeps):
        f,idx=radius(q,L)
        if f<=0:raise ValueError(f)
        dist=np.linalg.norm(q[:,:2]-q[idx,:2],axis=1)
        ids=np.argsort(dist)[:rng.integers(2,7)]
        c=q[ids,:2].mean(0)
        t=(1-s/sweeps)
        a=nav*(.04+t)
        vx,vy,th=rng.normal(size=3)*a
        j=rng.normal(size=(len(ids),3))
        take=rng.random()
        q2=q.copy()
        if arm=='collective':
            ca,sa=np.cos(th),np.sin(th)
            q2[ids,:2]=(q2[ids,:2]-c)@np.array([[ca,sa],[-sa,ca]])+c+[vx,vy]
            q2[ids,2]+=th
        else:
            q2[ids]+=a*j
        f2,k=radius(q2,L)
        temperature=.009*t*t+.00023
        if f2>0 and (f2>=f or take<math.exp(max(-700,(f2-f)/temperature))):
            q=q2;f=f2;accepted+=1
            if f>moved[0] and np.max(np.linalg.norm(q[:,:2]-p[:,:2],axis=1))>.04:
                moved=(f,q.copy())
        if f>best[0]:best=(f,q.copy())
    return best,accepted,moved

def normalized(p,L):
    z,_=centered(p)
    # Center of the actual unit-shape bounding box, not centroid.
    from autoresearch.common.geometry import bounds
    l,b,r,t=bounds(z.tolist())
    z[:,:2]+=np.array([(L-l-r)/2,(L-b-t)/2])
    return z

def check_best(p,L,out):
    value=float(radius(p,L)[0])
    q=p.copy()
    q[:,:2]/=value*(1-2e-8)
    un=serialization(out,q)
    assert all(un.values()),un
    q,W=centered(q);_,_,_,_,b=edges(q)
    r,v,s=fit(q,W,b,rad=.20,step=200)
    d=dict(raw=un,raw_scale=value,polish_status=int(r.status),strict_margins=s)
    if s>=-1e-8:
        x=serialization(out.with_name('polished_'+out.name),v)
        assert all(x.values())
        d['polished']=x
    return d

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('seed',type=Path);a.add_argument('out',type=Path);z=a.parse_args()
    o=z.out;o.mkdir(exist_ok=True,parents=True)
    # Pure analytic control derives five pose coordinates, no external data.
    W=2+math.sqrt(.5)+2e-6
    pin=np.array([[.5,.5,0],[.5,W-.5,0],[W-.5,.5,0],[W-.5,W-.5,0],[W/2,W/2,np.pi/4]])
    exact=radius(pin,W)[0];assert abs(exact-1.)<2e-12
    start=pin+np.random.default_rng(855).normal(0,.021,(5,3))
    ctrl={}
    for arm in ('independent','collective'):
        b=max([launch(start,W,100238+101*t,arm,1100,.058)[0]for t in range(12)],key=lambda z:z[0])
        ctrl[arm]=check_best(b[1],W,o/f'control_{arm}.csv')
        assert max(map(float,ctrl[arm]['polished'].values()))<2.707109,ctrl
    n,rows=list(groups(z.seed))[0];assert n==29
    L=5.9338334626769332
    P=normalized(np.array(rows,float),L);f0=float(radius(P,L)[0])
    D=dict(reference=L,seed_hash=hashlib.sha256(z.seed.read_bytes()).hexdigest(),initial_scale=f0,control=ctrl,arms={})
    for arm in ('independent','collective'):
        records=[];bb=(-1,None)
        for t in range(12):
            amp=(.058,.026,.008)[t%3]
            b,k,moved=launch(P,L,100238+101*t,arm,1100,amp)
            row=dict(seed=100238+101*t,accepted=k,amplitude=amp,scale=float(b[0]))
            if moved[1] is not None:
                row['max_move']=float(np.max(np.linalg.norm(moved[1][:,:2]-P[:,:2],axis=1)))
                row['moved']=check_best(moved[1],L,o/f'{arm}_moved_{t}.csv')
            records.append(row)
            if b[0]>bb[0]:bb=b
        # Both selected states must beat their common seed before optional
        # polish could be credited to that intervention.
        result=check_best(bb[1],L,o/f'{arm}_best.csv')
        D['arms'][arm]=dict(runs=records,actual=result,selected_improved=bool(bb[0]>f0+1e-10))
        print(arm,bb[0],result,flush=True)
    (o/'receipt.json').write_text(json.dumps(D,indent=2)+'\n')
if __name__=='__main__':main()
