"""One articulated seam bridge, with a guarded all-bearing dissection screen."""
import argparse,itertools,json,math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import side,bounds,groups,grid_side
from .calibrate import seam,cert,cross
from .production import SHOOT,PHI,rect,area,clip,cell_cap,pose_models,central_ranges,shell,windows,carpet,carve,fit_cell,sat

INTERVALS=np.linspace(0,PHI,33)
def existence(p):
    """Necessary condition for a unit square at any angle in a convex window.

    For each angular subinterval, use the exact smallest directional support
    attained anywhere on that subinterval (independently for each edge).
    Feasibility of the resulting relaxed translation polygon is necessary;
    simultaneous relaxed supports need not come from any one angle.
    """
    if not cell_cap(p):return False
    _,U,B=seam(p)
    raw=np.arctan2(U[:,1],U[:,0])
    D=INTERVALS[:,None]-raw
    h=.5*(abs(np.cos(D))+abs(np.sin(D)))
    LB=np.minimum(h[:-1],h[1:])
    a=raw%PHI
    at_break=(a>=INTERVALS[:-1,None]-1e-12)&(a<=INTERVALS[1:,None]+1e-12)
    B=B-LB+5e-8
    B[at_break]=np.broadcast_to(seam(p)[2],B.shape)[at_break]-.5+5e-8
    i,j=np.triu_indices(len(p),1)
    d=cross(U[i],U[j]);cond=abs(d)>2e-13;i,j,d=i[cond],j[cond],d[cond]
    if not len(d):return True
    b=B[:,i];c=B[:,j]
    Z=np.stack(((b*U[j,1]-c*U[i,1])/d,(c*U[i,0]-b*U[j,0])/d),axis=-1)
    return bool(np.any(np.max(Z@U.T-B[:,None,:],axis=2)<=3e-9))

def strong(p):
    return cell_cap(p) if existence(p) else 0

def chart(word,h,L,arm,first,w):
    u,n,b,spec=central_ranges(word,h)
    cells=[h]
    nominal_area=0.
    for i,(m,a,z,_z) in enumerate(spec):
        q=clip(rect(L),-n[i],-b[i])
        for j in range(4):
            if j!=i:q=clip(q,n[j]-n[i],b[j]-b[i])
        cells.extend([clip(q,u[i],a),clip(q,-u[i],-z)])
        intervals=[(a,z,True)] if i!=arm else [(a,a+first,True),(a+first,a+first+w,False),(a+first+w,z,True)]
        for l,r,kept in intervals:
            if r-l<1e-10:continue
            R=clip(clip(q,-u[i],-l),u[i],r)
            if kept:
                nominal_area+=area(clip(R,n[i],b[i]+1))
                R=clip(R,-n[i],-(b[i]+1))
            cells.append(R)
    if abs(sum(map(area,cells))+nominal_area-L*L)>2e-7: raise AssertionError(('dissection loss',arm,first,w))
    return cells,nominal_area

def bridge(word,h,L,arm,first,w,k):
    u,n,b,spec=central_ranges(word,h)
    m,a,z,b0=spec[arm]
    if first<0 or first+w>m:return
    U,N=u[arm],n[arm]
    z0=U[None,:]*(a+first+np.array([0.,w]))[:,None]+N[None,:]*b0
    d=n@N
    mask=d<-1e-11
    ni=min(np.min((b[None,mask]-z0@n[mask].T)/(-d[mask])[None,:]),k)
    wall=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    wall_rhs=np.array([L,0,L,0])
    d=wall@N;mask=d>1e-11
    no=min(np.min((wall_rhs[None,mask]-z0@wall[mask].T)/(d[mask])[None,:]),k)
    lo=max(1e-6,k-no+1e-8)
    hi=min(ni-1e-8,k-1e-6)
    if not lo<hi:return
    return lo,hi,z0.mean(axis=0),U,N

def subtract(q,z,u,n,w,k):
    r=q
    for v,h in ((u,w),(-u,w),(n,k),(-n,k)):
        r=clip(r,v,z@v+h/2)
        if not len(r):return [q]
    return carve(q,z,u,n,w,k,0)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('first',type=Path);a.add_argument('out',type=Path);a.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'));args=a.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    # Continuous one-square control: exact-width box must be admitted,
    # and a triangle with sufficient area/slab width but inadequate support is rejected.
    sq=rect(1.)
    tri=np.array([[0.,0.],[2.,0.],[1.,math.sqrt(3)]])
    assert existence(sq) and not existence(tri) and cell_cap(tri)==1
    pack=[r for r in json.loads(args.first.read_text())['pool'] if r['drop'] is None]
    assert len(pack)==24
    locked=[];models={}
    for key,w,p,q in pose_models(SHOOT):
        C,_=windows(w,p,SHOOT)
        limit=len(q)+sum(map(strong,C))
        locked.append(dict(key=key,w=w,guarded_cap=limit,count=len(q)))
        models[key]=(w,p,q,limit)
    print('all angle cell caps',len(locked),max(f['guarded_cap'] for f in locked),sum(f['guarded_cap']>=56 for f in locked),flush=True)
    ranked=sorted(pack,key=lambda g:(-g['gate']['n'],g['gate']['width']))
    chosen=[];sig=set()
    for r in ranked:
        k=tuple(r['key']);s=k[:3]
        if s in sig:continue
        chosen.append((r,k));sig.add(s)
        if len(chosen)>=6:break
    base={n:side(bounds([tuple(map(float,p)) for p in rows])) for n,rows in groups(args.baseline)}
    records=[]
    for i,(r,key) in enumerate(chosen):
        w,P,keep,lim=models[key]
        us,ns,bs,m=central_ranges(w,P)
        lat=[];probes=0;closed=0
        for arm in range(4):
            for width in (1,2):
                for first in range(m[arm][0]-width+1):
                    C,sarea=chart(w,P,SHOOT,arm,first,width)
                    if abs(sarea-(len(keep)-width))>3e-7:raise AssertionError((arm,first,width,sarea))
                    for k in (2,3):
                        feasible=bridge(w,P,SHOOT,arm,first,width,k)
                        if feasible is None:continue
                        lo,hi,z,U,N=feasible
                        for f in (0.25,.5,.75):
                            t=lo+(hi-lo)*f;Z=z+N*(k/2-t)
                            cells=[c for q in C for c in subtract(q,Z,U,N,width,k)]
                            if abs(sum(map(area,cells))+sarea+width*k-SHOOT**2)>3e-7:raise AssertionError(('bridge covers wrong area',width,k))
                            cap=len(keep)-width+width*k+sum(map(strong,cells))
                            probes+=1;closed+=cap<56
                            lat.append((cap,width*k,arm,first,width,k,t,Z,U,N,cells))
        lat.sort(key=lambda t:(-t[0],-t[1],t[2],t[3],t[4],t[5],t[6]))
        tests=[];sig=set()
        for row in lat:
            ub,_,arm,first,w0,k,t,Z,U,N,cells=row
            signature=(arm,first,w0,k)
            if signature in sig:continue
            sig.add(signature)
            if len(tests)>=3:break
            core=shell(w,P,[(arm,j) for j in range(first,first+w0)])
            theta=math.atan2(U[1],U[0]);j0=math.floor(t)
            bridge_P=carpet(Z,U,-N,w0,k,theta)
            assert sat(np.r_[core,bridge_P])>=-3e-8
            A=np.r_[0.,np.pi/4,np.arctan2(ns[:,1],ns[:,0])%PHI]
            caps=[fit_cell(c,A,1) if existence(c) else np.zeros((0,3)) for c in cells]
            q=np.r_[core,bridge_P,*caps];assert sat(q)>=-5e-8
            ctr=np.array([SHOOT/2,SHOOT/2]);q[:,:2]=ctr+(q[:,:2]-ctr)*(1+2e-7)
            g=cert(q,args.out/f'recut{i}_{len(tests)}.csv')
            assert g['width']<8. and np.any((bridge_P[:,:2]@N-bs[arm])<-1e-6)
            tests.append(dict(gate=g,cap=ub,bridge=[arm,first,w0,k,t],baseline=base.get(len(q),grid_side(len(q)))))
        records.append(dict(key=key,links=w,locked_best=r['gate'],guarded_locked_cap=lim,probe=probes,closed=closed,tests=tests,highest_recut_cap=lat[0][0] if lat else None))
        print('shape',i,'count',r['gate']['n'],'bridge_modes',probes,'closed',closed,'best',max([t['gate']['n'] for t in tests],default=0),'cap',lat[0][0] if lat else None,flush=True)
    (args.out/'report.json').write_text(json.dumps(dict(locked=locked,reworking=records),indent=2)+'\n')
if __name__=='__main__':main()
