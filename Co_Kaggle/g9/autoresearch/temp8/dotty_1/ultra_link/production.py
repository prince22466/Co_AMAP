"""Fixed-box counted four-bar hinge dissection. No archived coordinates seed it."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import side,bounds,groups,grid_side
from ..caliper_audit import caliper,vertices
from .calibrate import hinges,seam,post,cert,V20_SHA,cross

PIN='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
TARGET=56
SHOOT=7.9996
PAD=2e-7
PHI=np.pi/2
EPS=2e-9
WORDS=[
 (5,5,5,5),(5,5,6,6),(5,6,6,5),(6,6,6,6),
 (4,5,5,5),(4,5,5,6),(4,5,6,5),(4,6,6,5),(4,6,6,4),
 (4.72,5.23,5.91,5.18),(5.24,5.24,5.76,5.76),
 (5.76,5.76,5.76,5.76),(5.72,5.72,6.00,6.00),
 (4.86,5.16,6.0,5.16),(4.8,5.8,5.8,4.8),
 (5.14,5.83,6.0,4.93),(4.2,5.85,5.85,4.5),
 (4.85,5.7,5.55,5.1),(5.,5.,5.,6.)]
DIAGONAL=(.31,.41,.49,.56,.61,.65,.685,.705,.725,.75,.78,.82,.865,.91)

def rect(L):return np.array([[0.,0.],[L,0.],[L,L],[0.,L]])
def area(p):
    return float(np.sum(cross(p,np.roll(p,-1,axis=0)))*.5) if len(p)>=3 else 0.

def clip(p,n,b):
    if not len(p):return p
    values=p@n-b
    a0=np.roll(p,1,axis=0);v0=np.roll(values,1)
    keep=values<=EPS
    q=[]
    for i in range(len(p)):
        if keep[i] != keep[i-1]:
            if abs(values[i]-v0[i])>1e-14:
                f=min(1.,max(0.,-v0[i]/(values[i]-v0[i])))
                q.append(a0[i]+f*(p[i]-a0[i]))
        if keep[i]:q.append(p[i])
    if not q:return np.zeros((0,2))
    q=np.asarray(q)
    q=q[np.linalg.norm(q-np.roll(q,1,axis=0),axis=1)>1e-9] if len(q)>1 else q
    return q if len(q)>=3 and area(q)>2e-10 else np.zeros((0,2))

def central_ranges(word,h):
    u,n,b=seam(h)
    spec=[]
    for i,k in enumerate(word):
        m=int(math.floor(k+1e-9));t=(k-m)*.5
        a=h[i]@u[i]+t
        spec.append((m,a,a+m,n[i]@h[i]))
    return u,n,b,spec

def shell(word,h,drop=()):
    u,n,b,spec=central_ranges(word,h)
    P=[]
    for i,(m,a,z,_z) in enumerate(spec):
        e=h[i]@u[i]
        for j in range(m):
            if (i,j) in drop:continue
            v=h[i]+u[i]*(a-e+j+.5)+n[i]*.5
            P.append(np.r_[v,math.atan2(u[i,1],u[i,0])])
    return np.asarray(P)

def windows(word,h,L,drop=()):
    u,n,b,spec=central_ranges(word,h)
    cells=[h]
    lost=[]
    tol=1e-7
    for i,(m,a,z,_z) in enumerate(spec):
        q=clip(rect(L),-n[i],-b[i])
        for j in range(4):
            if j!=i:q=clip(q,n[j]-n[i],b[j]-b[i])
        # Drop only a terminal group tile; give its outward bay to this same
        # exact dominance window. This recuts the outward contour without
        # imposing a seam-overlap candidate grid.
        if (i,0) in drop:a+=1
        if (i,m-1) in drop:z-=1
        cells.append(clip(q,u[i],a))
        cells.append(clip(q,-u[i],-z))
        r=clip(clip(q,-u[i],-a),u[i],z)
        cells.append(clip(r,-n[i],-(b[i]+1)))
        # Retained strip belongs entirely to its dominance region (projection on edge).
        lost.append(area(clip(r,n[i],b[i]+1)))
    return cells,lost

def minw(q):
    if len(q)<3:return 0.
    _,n,_=seam(q)
    return float(np.min(np.ptp(q@n.T,axis=0)))

def cell_cap(q):
    a=area(q)
    return int(math.floor(a+2e-7)) if minw(q)>=1.-2e-8 else 0

def inner_pose(q,a,w,h):
    _,n,b=seam(q)
    u=np.array([math.cos(a),math.sin(a)]);v=np.array([-u[1],u[0]])
    pb=b-(abs(n@u)*w+abs(n@v)*h)*.5
    i,j=np.triu_indices(len(q),1)
    den=cross(n[i],n[j]);take=abs(den)>2e-10
    i,j,den=i[take],j[take],den[take]
    z=np.c_[(pb[i]*n[j,1]-pb[j]*n[i,1])/den,(pb[j]*n[i,0]-pb[i]*n[j,0])/den]
    z=z[np.max(z@n.T-pb,axis=1)<=3e-10]
    return z,u,v

def carpet(ctr,u,v,w,h,a):
    return np.array([np.r_[ctr+(i+.5-w/2)*u+(j+.5-h/2)*v,a] for i,j in itertools.product(range(w),range(h))])

def carve(q,ctr,u,v,w,h,order):
    z=q;out=[]
    for M,H in ((u,w),(v,h)) if order==0 else ((v,h),(u,w)):
        for V in (M,-M):
            m=ctr@V+H*.5
            out.append(clip(z,-V,-m))
            z=clip(z,V,m)
    return out

BOXES=tuple(sorted(((i,j) for i in range(1,8) for j in range(i,8)),key=lambda w:(-w[0]*w[1],w[1]-w[0])))
def fit_cell(q,angles,depth):
    cap=cell_cap(q)
    if not cap:return np.zeros((0,3))
    u0,_,_=seam(q)
    geom_angles=np.arctan2(u0[:,1],u0[:,0])%PHI
    cand=np.unique(np.r_[angles,geom_angles].round(9))
    opt=[]
    top=0
    for w,h in BOXES:
        if w*h>cap:continue
        if w*h<top-max(1,min(3,top//3)):break
        for a in cand:
            for ww,hh in [(w,h),(h,w)] if w!=h else [(w,h)]:
                z,u,v=inner_pose(q,a,ww+PAD,hh+PAD)
                if len(z):
                    top=max(top,ww*hh)
                    opt.append((ww,hh,a,z,u,v))
        if top==cap and depth<1:break
    if not opt:return np.zeros((0,3))
    if depth<1:
        w,h,a,z,u,v=max(opt,key=lambda p:(p[0]*p[1],-p[1]+p[0]))
        return carpet(z.mean(axis=0),u,v,w,h,a)
    proposed=[]
    for w,h,a,Z,u,v in opt:
        if w*h+3<top:continue
        anchors=np.r_[Z.mean(axis=0)[None,:],Z[:1]]
        for ctr in anchors:
            for order in (0,1):
                Q=carve(q,ctr,u,v,w+PAD, h+PAD,order)
                ub=sum(cell_cap(x) for x in Q)+w*h
                proposed.append((min(cap,ub),w*h,ctr,u,v,w,h,a,Q))
    proposed.sort(key=lambda t:(t[0],t[1]),reverse=True)
    best=np.zeros((0,3))
    for ub,lb,ctr,u,v,w,h,a,Q in proposed[:10]:
        if ub<=len(best):continue
        trial=np.r_[carpet(ctr,u,v,w,h,a),*(fit_cell(x,angles,depth-1) for x in Q)]
        if len(trial)>len(best):best=trial
    return best

def sat(q):
    a=q[:,2];u=np.c_[np.cos(a),np.sin(a)];v=np.c_[-u[:,1],u[:,0]]
    i,j=np.triu_indices(len(q),1);d=q[j,:2]-q[i,:2]
    sep=np.maximum.reduce([abs(np.sum(d*u[i],axis=1)),abs(np.sum(d*u[j],axis=1)),
                           abs(np.sum(d*v[i],axis=1)),abs(np.sum(d*v[j],axis=1))])
    return float(np.min(sep-.5*(1+abs(np.cos(a[i]-a[j]))+abs(np.sin(a[i]-a[j]))))) if len(i) else 1.

def pose_models(L):
    ntry=0
    for ix,w in enumerate(WORDS):
        a,b,c,d=w
        dlo=max(abs(a-b),abs(c-d));dhi=min(a+b,c+d)
        for f in DIAGONAL:
            dd=dlo+(dhi-dlo)*f
            p=hinges(w,dd)
            if p is None:continue
            base=shell(w,p);ang,lo,_,_=caliper(vertices(base))
            if lo>L-6e-7:continue
            for turn in (0.,-.072,+.072):
                phi=-ang+turn
                cs,sn=np.cos(phi),np.sin(phi)
                M=np.array([[cs,sn],[-sn,cs]])
                ph=p@M
                q=post(base,phi)
                l,b,r,t=bounds(q);gap=np.array([L-(r-l),L-(t-b)])
                if min(gap)<6e-7:continue
                for drift in ((0.,0.),(.34,.34),(-.34,.34)):
                    delta=-(np.array([l,b]))+gap*(.5+np.array(drift))
                    ntry+=1
                    P=ph+delta
                    q0=shell(w,P)
                    yield (ix,dd,phi,*drift),w,P,q0

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);p.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'));args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for f,h in [(args.baseline,PIN),(Path('autoresearch/common/official_v20.ipynb'),V20_SHA)]:
        assert hashlib.sha256(f.read_bytes()).hexdigest()==h
    rows=[]
    for key,w,p,q in pose_models(SHOOT):
        C,lost=windows(w,p,SHOOT)
        if abs(sum(map(area,C))+sum(lost)-SHOOT**2)>3e-7 or abs(sum(lost)-len(q))>3e-7:raise AssertionError((key,lost,len(q)))
        cap=len(q)+sum(map(cell_cap,C))
        rows.append((cap,key,w,p,q,C))
    rows.sort(key=lambda v:(-v[0],v[1]))
    report=dict(target=TARGET,shoot=SHOOT,total_shapes=len(rows),top_cell_cap=rows[0][0],pool=[],refit=[])
    print('pose grid',len(rows),'max locked union bound',rows[0][0],flush=True)
    base={n:side(bounds([tuple(map(float,p)) for p in rows])) for n,rows in groups(args.baseline)}
    attempts=[]
    keep=[];counts={}
    for row in rows:
        k=row[1][0]
        if counts.get(k,0)>=3:continue
        counts[k]=counts.get(k,0)+1;keep.append(row)
        if len(keep)>=24:break
    for j,(cap,key,w,p,q,C) in enumerate(keep):
        stages=[(q,None,C,cap)]
        # Recut the unique most area-promising endpoint of each of the four arms.
        u,n,b,sp=central_ranges(w,p)
        for i,k in itertools.product(range(4),(-1,0)):
            drop=[(i,0 if k==0 else sp[i][0]-1)]
            U,ls=windows(w,p,SHOOT,drop)
            cap2=len(q)-1+sum(map(cell_cap,U))
            # Only upper improvements are eligible to replace the matched baseline;
            # keep at most its best 2 reshuffles (distinct arms).
            if cap2>=cap:stages.append((shell(w,p,drop),drop,U,cap2))
        stages=stages[:1]+sorted(stages[1:],key=lambda row:-row[-1])[:2]
        for a,(core,drop,cells,cmax) in enumerate(stages):
            _,n,_=seam(p);angle=np.r_[0.,np.pi/4,np.arctan2(n[:,1],n[:,0])%PHI]
            caps=[fit_cell(c,angle,1) for c in cells]
            P=np.r_[core,*caps]
            gap=sat(P)
            if gap<-5e-8:raise AssertionError((j,a,key,gap))
            ctr=np.array([(bounds(P)[0]+bounds(P)[2])*.5,(bounds(P)[1]+bounds(P)[3])*.5])
            P[:,:2]=ctr+(P[:,:2]-ctr)*(1+2e-7)
            g=cert(P,args.out/f'pose{j:02d}_{a}.csv')
            assert g['width']<=SHOOT+4e-6
            N=len(P)
            if N==TARGET and g['width']>=8:raise AssertionError(('not a score offer',g))
            record=dict(key=key,w=w,drop=drop,cap=cmax,counts=[len(core),*map(len,caps)],gate=g,incumbent=base.get(N,grid_side(N)))
            report['pool'].append(record);attempts.append((N,g['width'],j,a,P))
            print(j,a,'cap',cmax,'count',N,'width',g['width'],'links',w,flush=True)
        (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report,attempts
if __name__=='__main__':main()
