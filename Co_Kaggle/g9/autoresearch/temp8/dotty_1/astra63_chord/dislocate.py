"""n56: unit-chord exposed-endpoint dislocation with local rectangular face cuts.
Always pin BLAS to one thread. Never optimizes n58 or reads a submission.
"""
from pathlib import Path
import numpy as np
from itertools import product
from scipy.spatial import cKDTree
from scipy.optimize import minimize
import time, json, hashlib, argparse
from autoresearch.temp8.dotty_1.n115_material_transport.transport import exact,wrap
from autoresearch.temp8.dotty_1.n92_lobes.topology_audit import peak
from autoresearch.temp8.dotty_1.n56_soft_transfer.score import fixed_trust
from autoresearch.temp8.dotty_1.vacancy_relax import repair_uniform
from autoresearch.temp8.dotty_1.contact_branches.branches import centered,edges

W=7.99995
N=56
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'n56_soft_transfer'/'final'
SPEC=ROOT/'prereg.json'
def hsh(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def js(f,o):
    f.write_text(json.dumps(o,indent=2,allow_nan=False,default=lambda t:t.tolist())+'\n')

def read(f):
    p=np.loadtxt(f,delimiter=',',skiprows=1,usecols=(3,4,5))
    p,L=centered(p);p[:,:2]-=L/2
    p[:,2]=wrap(p[:,2])
    return p,L

def r1(t):
    c,s=np.cos(t),np.sin(t)
    C,S=abs(c),abs(s)
    r=.5*(C+S)-C*S
    dr=(-s*np.sign(c))*(.5-S)+(c*np.sign(s))*(.5-C)
    return r,dr

def chords(p,a,detail=False):
    r,_=r1(p[:,2])
    x=p[:,a]
    low=x-r;high=x+r
    z=np.unique(np.r_[low,high])
    t=(z[:-1]+z[1:])/2
    I=(low[None,:]<t[:,None])&(high[None,:]>t[:,None])
    counts=I.sum(1)
    masks=np.flatnonzero((counts>=8)&(np.diff(z)>1e-11))
    out=[]
    for q in masks:
        b=np.flatnonzero(I[q])
        i=b[np.argmax(low[b])];j=b[np.argmin(high[b])]
        out.append(dict(lo=z[q],hi=z[q+1],length=z[q+1]-z[q],labels=b.tolist(),pair=[int(i),int(j)]))
    deficits=np.maximum(0,np.sort(high)[:-7]-np.sort(low)[7:])
    assert abs(np.sum(np.maximum(0,counts-7)*np.diff(z))-deficits.sum())<1.e-9
    rec=dict(axis=a,blockers=len(out),integrated_excess=deficits.sum(),max_deficit=deficits.max(),max_depth=int(counts.max()))
    if detail:rec.update(intervals=out)
    return rec

def motion(p,angular_cap=np.pi/4):
    # Every square contains a central chord of length >=1 on an interval of
    # radius r1 >= r. A wall also forces center distance >=h, so the far
    # endpoint reaches >= b=min(h+r1) from that wall.
    c,s=np.cos(angular_cap),np.sin(angular_cap)
    r=.5*(c+s)-c*s
    b=c+s-c*s
    y=np.sort(np.c_[4+p[:,:2],4-p[:,:2]],axis=0)
    wall_need=np.maximum(0,b+r-y[7,:])
    # Any k + 1 centers require span (floor(k/7))*2r. Include the
    # corresponding wall versions. Bound applies to common centered boxes.
    far=max([0.]+[float(max(b+(2*j-1)*r-y[7*j])) for j in range(1,8)])
    both=max([0.]+[float(np.max(2*j*r-y[7*j:,:2]+y[:-7*j,:2]))/2 for j in range(1,8)])
    return dict(angle_cap=float(angular_cap),near_wall=wall_need,max_wall=far,max_interior=both,lower=max(far,both))

def rank():
    A=[]
    for f in sorted(SRC.glob('*tight_56.csv')):
        p,L=read(f)
        ch=[chords(p,a,True) for a in range(2)]
        A.append(dict(file=f.name,sha256=hsh(f),side=L,chords=ch,
                      polygon=[peak(p,a) for a in range(2)],motion=motion(p),motion_at_10_deg=motion(p,np.pi/18),
                      total_excess=sum(u['integrated_excess'] for u in ch)))
    A.sort(key=lambda t:(t['motion']['lower'],t['total_excess'],t['file']))
    assert len(A)==9 and A[0]['file']=='rounded_seed02_tight_56.csv'
    E=np.array([v['pair'] for v in A[0]['chords'][0]['intervals']],int)
    assert E.tolist()==[[40,31],[52,48],[7,49],[53,27],[29,53]]
    H=list(product(*E))
    m=min(len(set(h)) for h in H); H=[h for h in H if len(set(h))==m]
    assert len(H)==8 and m==4
    return A,E,H

def rect_fields(p,R,allpairs=False):
    """SAT gaps and their active axes. R = local half extents."""
    t=p[:,2]
    c,s=np.cos(t),np.sin(t)
    U=np.stack((c,s),axis=1);V=np.stack((-s,c),axis=1)
    a,b=R.T
    h=np.stack((a*abs(c)+b*abs(s),b*abs(c)+a*abs(s)),axis=1)
    dc=-s*np.sign(c);ds=c*np.sign(s)
    dh=np.stack((a*dc+b*ds,b*dc+a*ds),axis=1)
    i,j=np.triu_indices(len(p),1) if allpairs else cKDTree(p[:,:2]).query_pairs(1.42,output_type='ndarray').T
    d=p[j,:2]-p[i,:2]
    axes=np.stack((U[i],V[i],U[j],V[j]),axis=1)
    z=t[j]-t[i]
    C,S=np.cos(z),np.sin(z)
    def supp(C,S):
        return np.stack((a[j]*C+b[j]*S,b[j]*C+a[j]*S,a[i]*C+b[i]*S,b[i]*C+a[i]*S),axis=1)
    half=supp(abs(C),abs(S))+np.c_[R[i],R[j]]
    deriv=supp(-S*np.sign(C),C*np.sign(S))
    proj=np.einsum('nk,nak->na',d,axes)
    g=abs(proj)-half
    k=g.argmax(1); ix=(np.arange(len(i)),k)
    return h,dh,i,j,d,axes[ix],proj[ix],k,g[ix],deriv[ix],half[ix]

def loss(z,R,E,H,w,guard,guardseed,P0):
    p=z.reshape(N,3)
    h,dh,i,j,d,B,u,k,g,dg,_=rect_fields(p,R)
    wall=np.maximum(0.,abs(p[:,:2])+h-W/2+1e-7)
    G=np.zeros_like(p)
    G[:,:2]=2*np.sign(p[:,:2])*wall
    G[:,2]=2*(wall*dh).sum(1)
    v=np.maximum(0,1e-7-g)
    F=(wall**2).sum()+v@v
    ds=-2*v*np.sign(u)
    da=ds*(B[:,0]*d[:,1]-B[:,1]*d[:,0])
    def add(idx,wt):return np.bincount(idx,weights=wt,minlength=N)
    for o in (0,1):
        dv=ds*B[:,o]
        G[:,o]+=add(j,dv)-add(i,dv)
    G[:,2]+=add(i,-2*v*dg+(k<2)*da)+add(j,2*v*dg+(k>=2)*da)
    if w==0 and guard==0 and guardseed==0:
        return F,G.ravel()
    rad,dr=r1(p[:,2])
    for a in (0,1):
        x=p[:,a]; lo=x-rad; hi=x+rad
        def penalty(left,right,weight,pad):
            v=np.maximum(0.,hi[right]+pad-lo[left])
            gg=add(right,2*weight*v);hh=add(left,2*weight*v)
            G[:,a]+=gg-hh;G[:,2]+=(gg+hh)*dr
            return weight*(v@v)
        F+=penalty(np.argsort(lo)[7:],np.argsort(hi)[:-7],w,.0012)
        if a==0:
            F+=penalty(E[:,0],E[:,1],guard,.004)
            if guardseed:
                r0=r1(P0[:,2])[0]
                for (u,v),j0 in zip(E,H):
                    if j0==u:
                        deficit=max(0.,P0[v,0]+r0[v]+.004-lo[u])
                        slope=-1
                    else:
                        deficit=max(0.,hi[v]+.004-(P0[u,0]-r0[u]))
                        slope=1
                    F+=guardseed*deficit**2
                    G[j0,0]+=2*guardseed*deficit*slope
                    G[j0,2]+=2*guardseed*deficit*dr[j0]
    return F,G.ravel()

def check(E,H,P):
    rng=np.random.default_rng(8731)
    errors=[]
    for _ in range(80):
        q=P+rng.normal(0,.27,P.shape)
        z=q.ravel();v=rng.normal(size=len(z))
        R=rng.uniform(.17,.5,(N,2))
        args=R,E,H,.034,.051,.041,P
        f,g=loss(z,*args)
        u=1e-7
        numeric=(loss(z+u*v,*args)[0]-loss(z-u*v,*args)[0])/(2*u)
        errors.append(abs(numeric-g@v))
    assert max(errors)<2e-6,max(errors)
    return max(errors)

def receiving(P,E,H):
    V=set(H);info=[]
    for (i,j),k in zip(E,H):
        side=1 if i==k else -1
        d=(P[:,0]-P[k,0])*side
        y=abs(P[:,1]-P[k,1])
        ids=np.flatnonzero((d>.25)&(d<1.6)&(y<.85))
        if len(ids):
            z=ids[np.argmin(d[ids])]
            V.add(z);info.append([k,z])
    return sorted(V),info

def fit(q,R,E,H,weights,P,limit):
    r=minimize(lambda z:loss(z,R,E,H,*weights,P),q.ravel(),jac=True,method='L-BFGS-B',
               options=dict(maxiter=limit,ftol=1.e-18,gtol=5.e-11,maxls=38))
    assert np.isfinite(r.fun)
    return r.x.reshape(N,3),[int(r.nit),int(r.status),int(r.nfev)]

def trace(q,R,E):
    h,_,i,j,_,_,_,_,g,_,ht=rect_fields(q,R,True)
    lo=q[:,:2]-h;hi=q[:,:2]+h
    native=float(np.max(hi.max(0)-lo.min(0)))
    r=r1(q[:,2])[0]
    # Distance changes are diagnostic here. Strict credit never uses a proxy.
    s=max(1.,np.max((ht+2e-8)/(g+ht)))
    u=q[:,:2]*s
    feasible_width=float(np.max((u+h).max(0)-(u-h).min(0)))
    rad=r1(q[:,2])[0]
    deficits=q[E[:,1],0]+rad[E[:,1]]-q[E[:,0],0]+rad[E[:,0]]
    return dict(sat_min=g.min(),box_clearance=W/2-np.max(abs(q[:,:2])+h),width=native,
                safeguarded_rectangle_width=feasible_width,scale=s,
                preserved_unit_chord_endpoint_violations=deficits,virtual_unit_blockers=[chords(q,a) for a in (0,1)])

def audit_hard(q,D,name,P):
    A,L=repair_uniform(q)
    r=exact(A,float(L),D,name)
    assert r['side']
    x,l=read(D/r['csv'])
    i,j,g,_,_=edges(x)
    h=.5*(abs(np.cos(x[:,2]))+abs(np.sin(x[:,2])))
    ch=[chords(x,a,True) for a in (0,1)]
    polygon=[peak(x,a) for a in (0,1)]
    wall=r['side']/2-(abs(x[:,:2])+h[:,None]).max()
    assert np.min(np.max(g,axis=1))>-1e-11 and wall>-1e-11 and abs(l-r['side'])<1e-10
    assert all(v['explicit_polygon_load']<r['side']+1e-8 for v in polygon)
    r.update(sat_min=g.max(1).min(),wall_min=wall,unit_chords=ch,polygon_peaks=polygon,
             max_coord_change=np.max(abs(x[:,:2]-P[:,:2])),spin_count_above_10=int((abs(wrap(x[:,2]))>np.pi/18).sum()),
             mandatory_movement=motion(x))
    return r

def run(P,E,H,idx,arm,D):
    V,neighbors=receiving(P,E,H)
    q=P.copy()
    # Deterministic nudges break the exactly horizontal angular cusps. Each matched pair uses identical values.
    for j in V:
        q[j,2]+=(-1.)**int(j)*.025
    log=[]
    thin=[]
    for n,w in enumerate(json.loads(SPEC.read_text())['widths']):
        R=np.full((N,2),.5)
        R[V,arm]=w*.5
        steps=[]
        if n==0:
            q,m=fit(q,R,E,H,(.040,.080,.030),P,250);steps.append(m)
        q,m=fit(q,R,E,H,(.012,.025,.002*(1-w)),P,220);steps.append(m)
        q,m=fit(q,R,E,H,(.0006,.0012,0.),P,200);steps.append(m)
        q,m=fit(q,R,E,H,(0.,0.,0.),P,400);steps.append(m)
        t=trace(q,R,E)
        t.update(width_factor=w,steps=steps)
        if n==0:
            thin=q.tolist()
        log.append(t)
    tag=('across','along')[arm]+f'_{idx:02}'
    hard=audit_hard(q,D,tag+'_restored',P)
    z,l=read(D/hard['csv']);Q,L=centered(z)
    r,q,e,ct=fixed_trust(Q,L)
    tight=audit_hard(q,D,tag+'_polish',P)
    return dict(case=idx,arm=arm,picked=list(H),thin_labels=V,neighbors=neighbors,initial_thin_pose=thin,log=log,
                restored=hard,polish=tight,trust=dict(nit=int(r.nit),status=int(r.status),pre_repair_constraint_min=e,pairs=ct),
                best=min(hard['side'],tight['side']))

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("out",type=Path);args=a.parse_args()
    D=args.out;D.mkdir(parents=True,exist_ok=True)
    A,E,H=rank(); P,_=read(SRC/A[0]['file'])
    chk=check(E,H[0],P)
    js(D/'rank.json',dict(archives=A,gradient_error=chk,hits=H))
    print('leaders',[(t['file'],round(float(t['motion']['lower']),5)) for t in A], 'gradient',chk,flush=True)
    records=[];start=time.process_time()
    for idx,hh in enumerate(H):
        for arm in (0,1):
            t=run(P,E,hh,idx,arm,D)
            records.append(t)
            js(D/'receipt.json',dict(spec_sha256=hsh(SPEC),rank_sha256=hsh(D/'rank.json'),records=records,done=len(records)==2*len(H)))
            print(idx,arm,'thin',round(t['log'][0]['safeguarded_rectangle_width'],7),'virtual',
                [v['blockers'] for v in t['log'][0]['virtual_unit_blockers']],'restored',t['restored']['side'],
                'tight',t['polish']['side'],[v['blockers'] for v in t['polish']['unit_chords']],
                'CPU',round(time.process_time()-start,1),flush=True)

if __name__=='__main__': main()

