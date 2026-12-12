"""True chord-segment bounds for a retained diamond or two moving oblique pieces."""
import argparse,collections,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import maximum_flow
from scipy.spatial import cKDTree
from autoresearch.common.geometry import groups
from ..ultra_318.strike import V20,verts,hv,intra,sat_pairs,validate,chain
from ..ultra_58_crop.crop import BASE

E=1.6e-7
STEP=1-7*E
S=1/np.sqrt(2.)
L0=7+5*S
LT=L0-.005
TARGET=76
SIG=np.array([[-1,-1],[1,-1],[1,1],[-1,1]],float)

def axes(a):
    s,c=np.sin(a),np.cos(a)
    return np.array([[c,s],[-s,c]])

def corners(r):
    return r[:2]+(SIG*r[2:4])@axes(r[4])

def invariant(r,rad,angle=0.):
    # All real rigid translates/spins contain this nominal subrectangle.
    # Uniform inward spin erosion follows from the rectangle diagonal radius.
    r=r.copy()
    shr=np.abs(axes(r[4]))@np.asarray(rad)+np.linalg.norm(r[2:4])*angle+2*E
    r[2:4]-=shr
    return r

def segments(R,x,axis,L):
    x=np.asarray(x,float);I=[]
    for p in R:
        U=axes(p[4])
        # |normal dot (point-center)| <= support is two constraints
        # on the free coordinate. Shrink obstacle section outwardly
        # for safe containing free-segment length.
        a=(x-p[axis])[:,None]*U[:,axis][None,:]
        s=U[:,1-axis]
        low=(-p[None,2:4]-a)/s[None,:]
        high=(p[None,2:4]-a)/s[None,:]
        ell=np.minimum(low,high).max(axis=1)+p[1-axis]+2*E
        ell=np.maximum(0.,ell)
        hi=np.maximum(low,high).min(axis=1)+p[1-axis]-2*E
        hi=np.minimum(L,hi)
        I.append((ell,hi,hi>ell))
    return I

def unary(R,x,axis,L):
    z=segments(R,x,axis,L)
    Q=lambda a:np.maximum(0,np.floor(a+2*E)).astype(int)
    if len(z)==1:
        a,b,v=z[0];return np.where(v,Q(a)+Q(L-b),math.floor(L+2*E))
    (a,b,f),(c,d,g)=z
    M=np.maximum.reduce((c-b,a-d,np.zeros(len(a))))
    v=np.where(f&g,Q(np.minimum(a,c))+Q(M)+Q(L-np.maximum(b,d)),0)
    v=np.where(f&~g,Q(a)+Q(L-b),v);v=np.where(g&~f,Q(c)+Q(L-d),v)
    return np.where(~f&~g,math.floor(L+2*E),v)

def rows(R,L,axis,sample=31):
    lo=L-9*STEP-1+7*E;hi=1-7*E
    P=np.linspace(lo,hi,sample)
    U=P[:,None]+STEP*np.arange(10)[None,:]
    Z=unary(R,U.ravel(),axis,L).reshape(len(U),10)
    Z0=Z.sum(axis=1)
    j=int(np.argmin(Z0))
    return U[j],int(Z0[j]),Z[j].tolist()

def events(R,L,axis):
    lines=[(0.,0.,0.,L),(0.,L,0.,L)]
    ch=[0.,L]
    for r in R:
        V=corners(r)
        a,b=V[:,axis],V[:,1-axis]
        for x,y,u,v in zip(a,b,np.roll(a,-1),np.roll(b,-1)):
            if abs(u-x)<1e-10:continue
            slope=(v-y)/(u-x)
            lines.append((slope,y-slope*x,min(x,u),max(x,u)))
        ch.extend(a.tolist())
    for i,j in itertools.combinations(lines,2):
        a,b,p,q=i;c,d,s,t=j
        if abs(a-c)<1e-10:continue
        lo=max(0.,p,s);hi=min(L,q,t)
        if lo>=hi:continue
        for k in range(-math.ceil(L),math.ceil(L)+1):
            e=(k-b+d)/(a-c)
            if lo<e<hi:ch.append(e)
    return np.unique(np.array(ch))

def open_segments(R,X,axis,L):
    S=segments(R,X,axis,L)
    out=[]
    for i,x in enumerate(X):
        obs=sorted((float(a[i]),float(b[i])) for a,b,q in S if q[i])
        loose=[];st=0.
        for a,b in obs:
            if a>st+E:loose.append([st,a])
            st=max(st,b)
        if L>st+E:loose.append([st,L])
        for lo,hi in loose:
            n=int(np.floor(hi-lo+3*E))
            if n:out.append((float(x),lo,hi,n))
    return out

def flow(R,X,Y,L):
    H=open_segments(R,X,0,L);V=open_segments(R,Y,1,L)
    x=len(H);y=len(V);A=np.zeros((x+y+2,x+y+2),dtype=np.int32)
    for i,(z,a,b,u) in enumerate(H):
        A[0,i+1]=u
        for j,(w,c,d,v) in enumerate(V):
            if a-2*E<=w<=b+2*E and c-2*E<=z<=d+2*E:A[i+1,x+j+1]=1
    for j,(_,_,_,v) in enumerate(V):A[x+j+1,-1]=v
    return int(maximum_flow(csr_array(A),0,x+y+1).flow_value)

def cap(R,L,detail=True):
    X,a,ux=rows(R,L,0);Y,b,uy=rows(R,L,1)
    if detail and min(a,b)>=TARGET:
        Q,X0=chain(events(R,L,0),L,lambda x:unary(R,x,0,L))
        Z,Y0=chain(events(R,L,1),L,lambda y:unary(R,y,1,L))
        if X0<a:X,a=Q,X0;ux=unary(R,X,0,L).tolist()
        if Y0<b:Y,b=Z,Y0;uy=unary(R,Y,1,L).tolist()
        F=flow(R,X,Y,L)
    else:F=min(a,b)
    return F,dict(cuts=[X.tolist(),Y.tolist()],unary=[a,b],lengths=[ux,uy],cap=F)

def rigid_box(L,r,branchmax=1800):
    h=2.5/np.sqrt(.5)
    mid=np.array([.5*L,.5*L]);todo=[(mid-np.array(r),mid+np.array(r),0)]
    closed=[];open_=[];seen=0
    while todo:
        lo,hi,depth=todo.pop();seen+=1
        m=(lo+hi)*.5;rad=(hi-lo)*.5
        R=np.array([invariant(np.r_[m,2.5,2.5,np.pi/4],rad)])
        C,T=cap(R,L,detail=True)
        a=dict(lo=lo.tolist(),hi=hi.tolist(),depth=depth,proof=T)
        if C<TARGET:closed.append(a);continue
        if seen>branchmax or np.max(rad)<.00025:
            open_.append(a);continue
        i=int(np.argmax(rad));a1=hi.copy();a1[i]=m[i];b1=lo.copy();b1[i]=m[i]
        todo.append((lo,a1,depth+1));todo.append((b1,hi,depth+1))
    return dict(radius=list(r),nodes=seen,closed=closed,unresolved=open_)

def pair_extent(Q,U):
    W=axes(Q[4])
    return np.abs(W@U)*Q[2:4] @ np.ones(2)

def split_core(L,p,slip,beta,gap,shift):
    c=np.array([L/2,L/2])+np.array(shift)
    u,v=axes(np.pi/4)
    A=np.r_[c+(p/2-2.5)*u-.5*slip*v,p/2,2.5,np.pi/4-beta]
    B=np.r_[c+(p+(5-p)/2-2.5)*u+.5*slip*v,(5-p)/2,2.5,np.pi/4+beta]
    # Minimum guaranteed physical edge separation along the old u.
    required=pair_extent(A,u)+pair_extent(B,u)
    span=(B[:2]-A[:2])@u
    g=max(gap,required-span+5*E)
    A[:2]-=.5*g*u;B[:2]+=.5*g*u
    R=np.array([A,B]);V=np.concatenate([corners(r) for r in R])
    if V.min()<3.e-6 or V.max()>L-3.e-6:return None,None
    return R,float(g)

def physical_core(R):
    Z=[]
    for r in R:
        # All dimensions integral, replacing internal exact touches with
        # tiny local guard on true-square center differences.
        m,n=(2*r[2:4]+1.e-7).astype(int);W=axes(r[4])
        u=np.arange(m)-.5*(m-1);v=np.arange(n)-.5*(n-1)
        shape=np.array(list(itertools.product(u,v)))*(1.+2e-7)
        y=r[:2]+shape@W
        Z.append(np.c_[y,np.full(len(y),r[4])])
    P=np.concatenate(Z)
    assert len(P)==25 and intra(P)>2e-8
    return P

def lower(P,L,seed):
    # A finite constructive upright atlas retained only as a guard
    # against mistaking a capacity upper for a physical count.
    h=.5+4*E+np.arange(10)*(1.+4*E)
    d=np.linspace(0,L-10-42*E,8)
    x=(h[:,None]+d[None,:]).ravel()
    Q=np.array(list(itertools.product(x,x)));Q=np.c_[Q,np.zeros(len(Q))]
    t=cKDTree(P[:,:2]).query_ball_tree(cKDTree(Q[:,:2]),1.415)
    i=np.repeat(np.arange(len(P)),list(map(len,t)));j=np.concatenate(t).astype(int)
    bad=j[sat_pairs(P,Q,i,j)<3*E]
    a=np.ones(len(Q),bool);a[bad]=False;Q=Q[a]
    n=len(Q)
    near=cKDTree(Q[:,:2]).query_pairs(1.415,output_type='ndarray')
    i,j=near.T
    valid=np.all(abs(Q[i,:2]-Q[j,:2])<1.+3*E,axis=1)
    A=np.eye(n,dtype=bool);A[i[valid],j[valid]]=True;A[j[valid],i[valid]]=True
    best=[];g=np.random.default_rng(seed);degree=A.sum(axis=1)
    for k in range(68):
        value=degree+g.normal(0.,8.+2*(k%5),n)
        live=np.ones(n,dtype=bool);z=[]
        for j in np.argsort(value):
            if live[j]:z.append(int(j));live[A[j]]=False
        if len(z)>len(best):best=z
    P1=np.r_[P,Q[best]]
    assert intra(P1)>2.e-8
    return P1

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);args=a.parse_args();out=args.out
    out.mkdir(exist_ok=True,parents=True)
    b=Path('submission_13.csv')
    assert hashlib.sha256(b.read_bytes()).hexdigest()==BASE
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    P=np.array(dict(groups(b))[101],float)
    V=verts(P).reshape(-1,2);P[:,:2]-=.5*(V.max(axis=0)+V.min(axis=0));P[:,:2]*=1+1.25e-7
    V=verts(P).reshape(-1,2);L=np.ptp(V,axis=0).max()+8*E
    U=P.copy();U[:,:2]+=.5*L
    original=validate(out,U,101,L)
    e=np.r_[L0*.5,L0*.5,2.5,2.5,np.pi/4]
    # Same chords at the incumbent and shrinking limit, reported
    # separately from cap's phase-min choices.
    points0=(np.arange(1,11)*STEP)
    top=[]
    for d in (0.,.005):
        b=L0-d;r=e.copy();r[:2]=b/2
        C,T=cap(np.array([r]),b)
        row=dict(width=b,cap=C,near_integer_vertical=unary(np.array([r]),points0,0,b).tolist(),
                 near_integer_horizontal=unary(np.array([r]),points0,1,b).tolist(),best=T)
        top.append(row)
    result=dict(baseline=BASE,official=V20,original=original,centered=top,rigid=[],profiles=[])
    for r,maxnodes in ((.025,800),(.075,2200),(LT*.5-5*S,3400)):
        q=rigid_box(LT,(r,r),branchmax=maxnodes)
        result['rigid'].append(q)
        print('rigid',r,q['nodes'],len(q['closed']),len(q['unresolved']),flush=True)
        (out/'report.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
        if q['unresolved'] and r>.1:break
    for p,slip,beta,gap,off in itertools.product((1,2),(-.08,0.,.08),(0.,.30,.65),(0.,.025,.06),
                                ((0.,0.),(.032,-.032),(-.032,.032),(.032,.032),(-.032,-.032))):
        R,g=split_core(LT,p,slip,np.deg2rad(beta),gap,off)
        if R is None:continue
        V=physical_core(R)
        Q=np.array([invariant(r,[.001,.001],np.deg2rad(.018)) for r in R])
        X,Y=cap(Q,LT)
        result['profiles'].append(dict(split=[p,5-p],slip=slip,beta_deg=beta,gap=g,phase=off,capacity=X,
              proof=Y,guaranteed_rects=Q.tolist(),nominal_rects=R.tolist(),span=float(np.ptp(verts(V).reshape(-1,2),axis=0).max())))
    result['leading_physical']=[]
    C=sorted((z for z in result['profiles'] if z['capacity']>=76),
              key=lambda r:(-r['capacity'],-abs(r['slip']),-r['beta_deg']))
    # Only assess finite construction where guarded capacity admits it.
    if not C:
        C=sorted(result['profiles'],key=lambda r:-r['capacity'])[:4]
    for i,q in enumerate(C[:12]):
        P=physical_core(np.array(q['nominal_rects']))
        z=lower(P,LT,19101+i)
        w=out/f'physical_{i}';w.mkdir(exist_ok=True)
        r=validate(w,z,len(z),LT);r.update(path=f'{w.name}/{r["file"]}',parameters=q)
        result['leading_physical'].append(r)
        if len(z)>=101:break
    (out/'report.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
    print('split',len(result['profiles']),collections.Counter(r['capacity'] for r in result['profiles']),
           [q['n'] for q in result['leading_physical']],flush=True)

if __name__=='__main__':main()
