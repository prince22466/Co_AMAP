"""Count-paid right-triangular corner substitutions on a 49-tile diamond."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from ..ultra_318.strike import V20,verts,hv,intra,sat_pairs,validate
from ..ultra_58_crossweave.crossweave import graph

PAD=7e-7
EPS=2e-7
S=np.sqrt(2.)
H=1/S
ANGLES=(0.,7.5,-7.5,15.,-15.,22.5,-22.5,30.,-30.,37.5,-37.5,45.)
SHAPES=((),(0,),(-1,),(-2,),(-2,-1),(-1,0),(-2,1),(-2,0))
BOXES=(9.99995,9.98)

def axis():
    i=np.array([(i,j) for i in range(4) for j in range(4-i)],float)
    return np.c_[.5+PAD+(1+PAD)*i,np.zeros(len(i))]

def flower(L,dx):
    n=np.array(list(itertools.product(range(-3,4),repeat=2)),float)
    m=np.array([[H,H],[-H,H]])
    xy=n*(1+PAD)@m + [L/2+dx,L/2]
    return np.c_[xy,np.full(len(n),np.pi/4)],n

def depth(L,dx):
    # Diagonal supporting edge made by the lower-left side of the diamond.
    return L+dx-(7+6*PAD)*H

def notch(T,j,dx=0.):
    z=T+H;t=dx-S*j*(1+PAD)
    return np.array([.5*(z+t),.5*(z-t),np.pi/4])

def runs(shape,dx=0.):
    a=[]
    for j in shape:
        if a and a[-1][-1]==j-1:a[-1].append(j)
        else:a.append([j])
    return [[dx-S*max(r)*(1+PAD)-H+EPS,dx-S*min(r)*(1+PAD)+H-EPS] for r in a]

def inside(P,T,shape,dx=0.):
    # Clip each full-square protrusion to x+y>=T. Since that protrusion
    # is convex, all its extrema in t=x-y must fit in the SAME connected
    # recess interval. Checking only its original vertices would be unsafe.
    V=verts(P);z=V.sum(axis=2);t=V[:,:,0]-V[:,:,1]
    wall=np.min(V,axis=(1,2))>=.75*PAD
    fit=z.max(axis=1)<=T-PAD*.5
    if not shape:return wall&fit
    end=z.max(axis=1)<=T+S-2*EPS
    s0=np.roll(z,-1,axis=1);s1=np.roll(t,-1,axis=1)
    crossed=(z<T)!=(s0<T)
    u=np.divide(T-z,s0-z,out=np.zeros_like(z),where=crossed)
    clip=t+u*(s1-t)
    lo=np.minimum(np.where(z>=T,t,np.inf),np.where(crossed,clip,np.inf)).min(axis=1)
    hi=np.maximum(np.where(z>=T,t,-np.inf),np.where(crossed,clip,-np.inf)).max(axis=1)
    notch_ok=np.zeros(len(P),dtype=bool)
    for lower,upper in runs(shape,dx):
        notch_ok|=(lo>=lower)&(hi<=upper)
    notch_ok&=end
    return wall&(fit|notch_ok)

def normal(a):
    s,c=np.sin(a),np.cos(a)
    return np.array([[c,s],[-s,c],[-c,-s],[s,-c]])

def support(a,n):
    return .5*np.abs(normal(a)[:2]@n.T).sum(axis=0)

def anchors(T,shape,dx=0.):
    P=axis()
    if shape:P=np.r_[P,np.array([notch(T,b,dx) for b in shape])]
    assert intra(P)>2e-8
    return P

def contact_sites(T,shape,a,P):
    # Support intersections of optional baseline material and chamber
    # boundaries; collisions with unchosen baseline tiles do not exclude a site.
    n=np.array([[1.,0.],[0.,1.],[H,H]])
    b=np.array([support(a,n)[0]+PAD,support(a,n)[1]+PAD,T*H-support(a,n)[2]-PAD])
    keys=[]
    normals=normal(a)
    for j,p in enumerate(P):
        N=np.r_[normal(p[2]),normals]
        B=N@p[:2]+support(p[2],N)+support(a,N)+PAD
        keys.append((N,B))
    all_=[]
    for j,(A,v) in enumerate(keys):
        Q=(tuple(range(j+1,len(keys)))+(-1,))
        for k in Q:
            if k>=0 and np.linalg.norm(P[j,:2]-P[k,:2])>2.65:continue
            B,w=keys[k] if k>=0 else (n,b)
            U=np.repeat(A,len(B),axis=0);V=np.tile(B,(len(A),1))
            s=np.repeat(v,len(B));t=np.tile(w,len(A))
            d=U[:,0]*V[:,1]-V[:,0]*U[:,1]
            g=abs(d)>.24
            U,V,s,t,d=U[g],V[g],s[g],t[g],d[g]
            Z=np.c_[(s*V[:,1]-t*U[:,1])/d,(t*U[:,0]-s*V[:,0])/d,np.full(len(d),a)]
            ok=(Z[:,0]>.4)&(Z[:,1]>.4)&(Z[:,0]+Z[:,1]<T+S)
            if np.any(ok):all_.append(Z[ok])
    return np.concatenate(all_) if all_ else np.empty((0,3))

def pool(T,shape,rich=True,dx=0.):
    P=anchors(T,shape,dx);Q=[]
    for adeg in ANGLES:
        a=np.deg2rad(adeg);h=.5*(abs(np.cos(a))+abs(np.sin(a)))+PAD
        ca=T-max(abs(np.cos(a)),abs(np.sin(a)))-PAD
        # Boundary-latched arrival lattice, sampled separately in normal
        # and tangent coordinates so the sloping side gets actual contacts.
        v=np.unique(np.r_[h+np.arange(0.,max(.01,T-h),.229),h+np.arange(5)*(1+PAD)])
        G=np.array(list(itertools.product(v,v)))
        m=np.arange(h,ca-h+.03,.143)
        Z=[]
        for d in (0.,.045,.14,.27,.39,.61,.83,1.12):
            if len(m):Z.append(np.c_[m,ca-d-m])
        if shape:
            for j in shape:
                p=notch(T,j,dx)
                s=np.arange(-.50,.501,.13)
                Z.append(p[None,:2]+np.array(list(itertools.product(s,s))))
        all_=np.r_[G,*Z] if Z else G
        q=np.c_[all_,np.full(len(all_),a)]
        if rich:
            q=np.r_[q,contact_sites(T,shape,a,P)]
        q=q[inside(q,T,shape,dx)]
        if len(q):Q.append(q)
    Q=np.r_[P,*Q]
    _,i=np.unique(Q.round(6),axis=0,return_index=True)
    return P,Q[np.sort(i)]

def optimize(P,Q,k,seed,tries):
    n=len(Q);D=cKDTree(Q[:,:2]).query_pairs(1.415+PAD,output_type='ndarray')
    i,j=D.T
    valid=sat_pairs(Q,Q,i,j)<PAD*.31
    i,j=i[valid],j[valid]
    A=np.eye(n,dtype=bool);A[i,j]=True;A[j,i]=True
    assert np.sum(A[:len(P),:len(P)])==len(P)
    best=list(range(len(P)));curr=best.copy()
    rng=np.random.default_rng(seed)
    deg=A.sum(axis=1)
    a=np.abs(Q[:,2]);whole=np.arange(n)
    stable=0;edits=0;changes=0
    history=[]
    # Greedy exact coexistence followed by count-neutral graph changes.
    for t in range(tries):
        score=deg+rng.normal(0,14.+11.*(t%3),n)+(4.5-2.2*(t%7))*a
        if t%6!=0 and curr:
            row=np.array(curr);q=Q[int(rng.choice(row)),:2]
            distance=np.linalg.norm(Q[row,:2]-q,axis=1)
            near=np.argsort(distance+rng.uniform(0.,3.1,len(row)))
            keep=row[near[min(len(row),2+t%8):]].tolist()
        else:keep=[]
        live=~np.any(A[keep],axis=0) if keep else np.ones(n,bool)
        for j in np.argsort(score):
            if live[j]:
                keep.append(int(j));live[A[j]]=False
        if len(keep)>len(best):
            best=keep.copy();history.append((t,len(best)));stable=0
        if len(keep)>=len(curr) or (len(keep)>=len(best)-2 and rng.uniform()<.30):
            if len(keep)==len(curr) and set(keep)!=set(curr):changes+=1
            curr=keep
        stable+=1
        if stable>60:curr=best.copy();stable=0
    # Systematically open one, two or three cells of the current corner;
    # release low-order SAT compatibility exactly before any nonlinear fit.
    for rep in range(5):
        a0=A[:,best];z=a0.sum(axis=1)
        if not len(best):break
        mask=(a0*(1<<np.arange(len(best)))[None,:]).sum(axis=1)
        choices=[]
        for m in (1,2,3):
            W=[]
            for ids in itertools.combinations(range(len(best)),m):
                x=sum(1<<j for j in ids);U=whole[((mask&x)==mask)&(z<=m)]
                if len(U)<m+1:continue
                W.append((len(U),ids,U))
            W.sort(key=lambda t:-t[0])
            choices.extend(W[:18])
        better=None
        for _,ids,U in choices:
            degree=A[U][:,U].sum(axis=1)
            for t in range(10):
                selected=[]
                alive=np.ones(len(U),dtype=bool)
                for i in np.argsort(degree+rng.uniform(-7.,7.,len(U))):
                    if alive[i]:
                        selected.append(int(U[i]));alive[A[U[i],U]]=False
                        if len(selected)>len(ids):break
                if len(selected)>len(ids):
                    better=[q for i,q in enumerate(best) if i not in ids]+selected
                    break
            if better:break
        if better:best=better;edits+=1
        else:break
    R=Q[best]
    assert intra(R)>2e-8
    return R,dict(pool=len(Q),neutral_changes=changes,local_gains=edits,record=history,
                  retained_planted=int(np.sum(np.array(best)<len(P))))

def orient(x,L,which):
    P=x.copy()
    if which in (1,3):P[:,0]=L-P[:,0];P[:,2]=-P[:,2]
    if which in (2,3):P[:,1]=L-P[:,1];P[:,2]=-P[:,2]
    return P

def glue(L,dx,shape,Q):
    core,D=flower(L,dx);T=depth(L,dx)
    gone=[]
    for d in (0,2):
        for j in shape:
            a=orient(notch(T,j,dx)[None,:],L,d)[0]
            z=int(np.linalg.norm(core[:,:2]-a[:2],axis=1).argmin())
            assert np.linalg.norm(core[z,:2]-a[:2])<4e-9
            gone.append(z)
    assert len(set(gone))==2*len(shape)
    P=np.r_[np.delete(core,gone,axis=0),orient(Q,L,0),orient(Q,L,2),orient(axis(),L,1),orient(axis(),L,3)]
    assert len(P)==69-2*len(shape)+2*len(Q)
    P[:,:2]-=.5*L
    P[:,:2]*=1+1e-8
    P[:,:2]+=.5*L
    return P

def baseline(out):
    L=5+7*H+1.6e-5
    P=glue(L,0.,(),axis())
    assert len(P)==89
    return validate(out,P,len(P),L)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);a.add_argument('--tries',type=int,default=125);a.add_argument('--only-stretch',action='store_true')
    args=a.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    b=baseline(out);R=dict(official=V20,control=b,records=[])
    if args.only_stretch and (out/'report.json').exists():R=json.loads((out/'report.json').read_text())
    for L in ((BOXES[-1],) if args.only_stretch else BOXES):
        items=[]
        # Push the diamond nearly as far right as possible while both
        # opposite orthogonal corners still contain the exact ten control.
        shift=min(.5*(L-S*(7+6*PAD))-.001,depth(L,0)-5.-32*PAD)
        assert shift>0 and depth(L,-shift)>5+20*PAD
        for j,dx in enumerate((shift,0.)):
            T=depth(L,dx)
            for k,shape in enumerate(SHAPES):
                P,Q=pool(T,shape,dx=dx)
                Z,m=optimize(P,Q,k,30292+100*j+k,args.tries)
                m.update(dx=dx,T=T,shape=shape,plant=len(P),replacement=len(Z),
                         gain=len(Z)-len(P))
                G=glue(L,dx,shape,Z)
                if intra(G)>2e-8 and np.min(verts(G))>=0 and np.max(verts(G))<=L:
                    d0=out/f'{L:.5f}_{j}_{k}';d0.mkdir(exist_ok=True)
                    m['witness']=validate(d0,G,len(G),L)
                else:
                    m['glue_overlap']=intra(G)
                items.append(m)
                print(L,j,shape,m['pool'],len(Z),m.get('witness',{}).get('n'),flush=True)
            L0=dict(width=L,largest=max(m['witness']['n'] for m in items if 'witness' in m),
                    records=items,shape_count=len(SHAPES),placement_cut='left_pair')
            records=[r for r in R['records'] if r['width']!=L]+[L0]
            R['records']=records
            (out/'report.json').write_text(json.dumps(R,separators=(',',':'))+'\n')

if __name__=='__main__':main()
