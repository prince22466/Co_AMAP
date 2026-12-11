"""Nonuniform strike lines + capacitated marker flow for fixed coherent n318 cores."""
import argparse,hashlib,io,itertools,json,math
from collections import deque
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_array
from scipy.sparse.csgraph import maximum_flow
from scipy.spatial import cKDTree
from autoresearch.common.geometry import bounds,side,save_candidates,groups
from autoresearch.common.score_official import verify

V20='62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703'
N=318
LVAL=(17.9844,17.99995)
G=1.-3e-8
E=1.5e-7
PAD=1.6e-7
F=np.pi/2
SIGNS=np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]])
ANGLES=((4.5,-11.),(8.,-8.),(12.,-19.),(19.,-29.),(29.,-43.))
PHASE=((0.,0.),(.19,.43),(.47,.13))
KINDS=('double_fork','nested_collar','s_braid','square_bay','whole_rack')

def fold(a):return abs((a+np.pi/4)%F-np.pi/4)
def hv(p):return .5*(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))
def verts(q):
    c=np.cos(q[:,2]);s=np.sin(q[:,2]);u=np.c_[c,s];v=np.c_[-s,c]
    return q[:,None,:2]+u[:,None,:]*SIGNS[None,:,0,None]+v[:,None,:]*SIGNS[None,:,1,None]

def sat_pairs(p,q,i,j):
    a=p[i,2];b=q[j,2];d=q[j,:2]-p[i,:2]
    A=np.stack((a,a+F,b,b+F),axis=1)
    U=np.stack((np.cos(A),np.sin(A)),axis=2)
    return np.max(abs(np.einsum('nk,nak->na',d,U)),axis=1)-.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)))

def intra(q):
    i,j=cKDTree(q[:,:2]).query_pairs(1.415,output_type='ndarray').T
    return float(np.min(sat_pairs(q,q,i,j))) if len(i) else 1.

def joins(a,b):
    if not len(a) or not len(b):return b
    near=cKDTree(a[:,:2]).query_ball_tree(cKDTree(b[:,:2]),1.415)
    bad=np.zeros(len(b),bool)
    i=np.repeat(np.arange(len(a)),list(map(len,near)));j=np.concatenate(near).astype(int)
    if len(i):bad[j[sat_pairs(a,b,i,j)<PAD*.25]]=True
    return b[~bad]

def rack(L,a,phase,slipped):
    ind=np.array(list(itertools.product(range(-14,15),repeat=2)),float)
    I,J=ind.T
    z=ind*(1+PAD)+np.array(phase)
    if slipped:
        # Opposite monotonic offsets preserve in-frame separation; every
        # actual retained pair is also checked after rotation and trimming.
        z[:,0]+=.16*np.tanh(J/3.5)+.011*J
        z[:,1]-=.17*np.tanh(I/3.8)+.012*I
    t=np.radians(a);R=np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]])
    z=z@R+L/2
    P=np.c_[z,np.full(len(z),t)]
    h=hv(P)
    return P[np.all(z>=h[:,None]+PAD,axis=1)&np.all(z<=L-h[:,None]-PAD,axis=1)]

def zone(q,L,kind):
    X,Y=(q[:,:2]-L/2).T
    if kind=='double_fork':
        d=Y-.34*X-1.10*np.sin(X/3.7)
        arm=((X>=0)&(abs(Y)<2.1))|((X<0)&(abs(Y+3.72)<2.))
        return (d<-1.08)|arm, (d>1.08)&~arm
    if kind=='nested_collar':
        d=np.maximum(abs(X),abs(Y))
        return d>=5.74+.28*np.cos((X+Y)/2.8),((abs(Y-.44*X)<3.15)&(d<4.96))
    if kind=='s_braid':
        d=Y-.44*X-2.15*np.sin(X/4.15)
        return abs(d)<2.55,((d>3.32)&(Y>-.75))|((d< -3.27)&(Y<.75))
    if kind=='square_bay':
        d=Y-.25*X+.04*(X**2)-.4
        holes=((X<-2.9)&(Y>.3)&(Y<4.75))|((X>2.65)&(Y<-1.65)&(Y> -5.72))
        return (d<-.51)&~holes,(d>.51)&~holes
    if kind=='whole_rack':
        return np.ones(len(q),bool),np.zeros(len(q),bool)
    raise ValueError(kind)

def bank(L):
    for ki,kind in enumerate(KINDS):
        for ai,(a,b) in enumerate(ANGLES):
            for si,phase in enumerate(PHASE):
                for slip in (False,True):
                    p=rack(L,a,phase,slip)
                    if kind=='whole_rack':q=p
                    else:
                        q=rack(L,b,tuple(reversed(phase)),slip)
                        p=p[zone(p,L,kind)[0]]
                        q=q[zone(q,L,kind)[1]]
                        q=np.r_[p,joins(p,q)]
                    if len(q)<73:continue
                    gap=intra(q)
                    if gap<-3e-9:raise AssertionError((ki,ai,si,slip,gap))
                    yield (kind,ai,si,slip),q

def slices(q,X,axis):
    X=np.asarray(X).reshape(-1)
    t=fold(q[:,2]);s=np.sin(t);c=np.cos(t)
    h=(c+s)*.5
    k=(c-s)*.5
    z=abs(X[:,None]-q[None,:,axis])
    return np.minimum(np.maximum(0.,(h-z)/(c*s)),(1./c)[None,:]).sum(axis=1)

def slice_breaks(P,L,axis):
    V=verts(P)[:,:,axis].ravel()
    E0=np.unique(np.r_[0.,L,V].round(12))
    R=L-slices(P,E0,axis)
    pieces=[]
    for a,b,y,z in zip(E0[:-1],E0[1:],R[:-1],R[1:]):
        if abs(z-y)<5e-12:continue
        for k in range(math.floor(min(y,z))+1,math.ceil(max(y,z))):
            r=(k-y)/(z-y)
            if 0.<r<1.:pieces.append(a+(b-a)*r)
    return np.unique(np.r_[E0,pieces]),E0,R

def chain(events,L,cost):
    # Candidate right/left event phases plus integer translates; a
    # found chain is a valid certificate regardless of discretization.
    shifts=G*np.arange(-19,20,dtype=float)
    points=np.r_[((events[:,None]-E)+shifts).ravel(),((events[:,None]+E)+shifts).ravel(),
                  np.linspace(0,L,19)]
    X=np.r_[0.,np.unique(points[(points>E)&(points<L-E)].round(11)),L]
    c=np.r_[0.,np.asarray(cost(X[1:-1]),int),0.]
    D=np.full(len(X),10**8,dtype=np.int64)
    T=np.full(len(X),-1,dtype=np.int64);D[0]=0;Q=deque([0])
    for i,x in enumerate(X[1:],1):
        while Q and x-X[Q[0]]>G+1e-10:Q.popleft()
        if not Q:continue
        k=Q[0];D[i]=D[k]+c[i];T[i]=k
        while Q and D[Q[-1]]>D[i]:Q.pop()
        Q.append(i)
    assert T[-1]>=0
    k=T[-1];ans=[]
    while k>0:
        ans.append(k);k=T[k]
    R=X[ans[::-1]]
    assert max(np.diff(np.r_[0.,R,L]))<1.-2e-8
    return R,int(D[-1])

def chrom(P,L,axis):
    E0,X,R=slice_breaks(P,L,axis)
    return chain(E0,L,lambda x:np.floor(np.interp(x,X,R)+3*E))

def mark_free(p,X,Y):
    Q=np.array(list(itertools.product(X,Y)),float)
    d=Q[:,None,:]-p[None,:,:2]
    a=p[:,2]
    co=np.cos(a);si=np.sin(a)
    A=d[:,:,0]*co[None,:]+d[:,:,1]*si[None,:]
    B=-d[:,:,0]*si[None,:]+d[:,:,1]*co[None,:]
    return (~np.any(np.maximum(abs(A),abs(B))<.5-2*E,axis=1)).reshape(len(X),len(Y))

def flow(P,X,Y,L,free=None):
    if free is None:free=mark_free(P,X,Y)
    cx=np.floor(L-slices(P,X,0)+3*E).astype(int)
    cy=np.floor(L-slices(P,Y,1)+3*E).astype(int)
    nx=len(X);ny=len(Y);A=np.zeros((nx+ny+2,nx+ny+2),dtype=np.int32)
    A[0,1:1+nx]=cx;A[1:1+nx,1+nx:1+nx+ny]=free
    A[1+nx:1+nx+ny,-1]=cy
    assert min(cx)>=0 and min(cy)>=0 and max(np.diff(np.r_[0.,X,L]))<1. and max(np.diff(np.r_[0.,Y,L]))<1.
    z=int(maximum_flow(csr_array(A),0,len(A)-1).flow_value)
    return dict(bound=z,line_caps=[cx.tolist(),cy.tolist()],markers=int(free.sum()),strikes=[X.tolist(),Y.tolist()])

def marker_intervals(P,other,axis):
    angle=P[:,2]-(np.pi/2 if axis==1 else 0.)
    # For axis==1 swap x and y; reflection has no effect after abs.
    if axis==1:angle=np.pi/2-P[:,2]
    C=np.cos(angle)[None,:];S=np.sin(angle)[None,:]
    dy=other[:,None]-P[None,:,1-axis]
    lo=np.full(dy.shape,-np.inf);hi=np.full(dy.shape,np.inf)
    for a,b in [(C,S),(-S,C)]:
        aa=(-.5+2*E-b*dy)/a;bb=(.5-2*E-b*dy)/a
        lo=np.maximum(lo,np.minimum(aa,bb));hi=np.minimum(hi,np.maximum(aa,bb))
    valid=lo<hi
    return (P[None,:,axis]+lo)[valid],(P[None,:,axis]+hi)[valid]

def nail(P,other,L,axis):
    lo,hi=marker_intervals(P,other,axis)
    q=np.r_[lo,hi]
    q=q[(q>0)&(q<L)]
    lo=np.sort(lo);hi=np.sort(hi)
    return chain(np.r_[0.,q,L],L,lambda x:len(other)-np.searchsorted(lo,x,side='left')+np.searchsorted(hi,x,side='right'))

def standard(L):
    h=.5*(1.+L/18)
    return (L-16*h)/2+h*np.arange(17)

def detail(P,L):
    X=standard(L)
    x,_=chrom(P,L,0);y,_=chrom(P,L,1)
    r0=flow(P,X,X,L)
    options=[('uniform',r0),('chord_xy',flow(P,x,y,L)),('chord_x',flow(P,x,X,L)),('chord_y',flow(P,X,y,L))]
    z,_=nail(P,X,L,0);t,_=nail(P,z,L,1);u,_=nail(P,t,L,0)
    options.extend([('nail_x',flow(P,z,X,L)),('nail_xy',flow(P,z,t,L)),('nail_xyx',flow(P,u,t,L))])
    label,best=min(options,key=lambda k:k[1]['bound'])
    return dict(winner=label,best=best,arms={k:v['bound'] for k,v in options})
    
def validate(out,p,n,L):
    path=out/f'assembly_{n}_{L:.5f}.csv'
    save_candidates(path,{len(p):[tuple(repr(float(t)) for t in s) for s in p]})
    [(n,direct)]=list(groups(path));d={'decimal':direct,'python':[[repr(float(x)) for x in r] for r in direct]}
    for label,mode in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        raw=pd.read_csv(path,float_precision=mode).to_csv(index=False);D=pd.read_csv(io.StringIO(raw),dtype=str)
        d[label]=list(map(tuple,D[['x','y','angle']].to_numpy()))
    receipts={}
    for label,rows in d.items():
        P=np.asarray(rows,float)
        v=verts(P).reshape(-1,2);r=verify((n,rows))
        if v.min()<-1e-10 or v.max()>L+1e-10 or intra(P)<2e-8 or r[2] is None:raise AssertionError((label,path,r))
        receipts[label]=dict(v20=r,wall_min=float(v.min()),wall_max=float(v.max()))
    return dict(file=path.name,n=n,side=max(float(v['v20'][2]) for v in receipts.values()),routes=receipts)

def axis_lower(P,L):
    k=np.arange(17)*(1+PAD)
    best=np.empty((0,3))
    # No upper uses this limited construction. It only supplies legal
    # lower witnesses at the identical box from nine declared phases.
    free=L-1-k[-1]
    for a,b in itertools.product((.08,.5,.92),repeat=2):
        Q=np.c_[np.array(list(itertools.product(.5+k+a*free,.5+k+b*free))),np.zeros(17*17)]
        q=joins(P,Q)
        if len(q)>len(best):best=q
    return np.r_[P,best]

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);args=a.parse_args();out=args.out
    out.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    report=[]
    for L in LVAL:
        P0=standard(L);cores=[]
        for tag,p in bank(L):
            v=flow(p,P0,P0,L)
            cores.append(dict(tag=list(tag),t=len(p),standard_cap=len(p)+v['bound']))
        lookup={tuple(t):p for t,p in bank(L)}
        chosen=[r for r in cores if r['standard_cap']>=N]
        if len(chosen)<22:
            extras=sorted((r for r in cores if r['standard_cap']<N),key=lambda q:-q['standard_cap'])
            chosen+=extras[:22-len(chosen)]
        # Preregistered cap prevents this checkpoint growing into a sweep.
        chosen=sorted(chosen,key=lambda r:-r['standard_cap'])[:40]
        lower=[]
        for row in chosen:
            p=lookup[tuple(row['tag'])]
            ans=detail(p,L)
            row['irregular']=ans
            row['irregular_cap']=len(p)+ans['best']['bound']
            candidate=axis_lower(p,L)
            lower.append((len(candidate),L,tuple(row['tag']),candidate))
        low=max(lower,key=lambda row:(row[0],-side(bounds(row[-1]))))
        W=validate(out,low[-1],len(low[-1]),L)
        component=dict(L=L,cores=cores,standard_survivors=sum(r['standard_cap']>=N for r in cores),
            open_survivors=sum(r.get('irregular_cap',r['standard_cap'])>=N for r in cores),
            detailed=len(chosen),constructed=W,source_tag=low[-2])
        report.append(component)
        print('box',L,'tested',len(cores),'standard max',max(r['standard_cap'] for r in cores),'standard surviving',component['standard_survivors'],
              'details',len(chosen),'best unresolved',max(r.get('irregular_cap',r['standard_cap']) for r in cores),'survivors',
              component['open_survivors'],'constructed',W['n'],W['side'],flush=True)
        for r in sorted(cores,key=lambda r:-r.get('irregular_cap',r['standard_cap']))[:5]:
            print('remaining',r['tag'],r['t'],r['standard_cap'],r.get('irregular_cap'),r.get('irregular',{}).get('winner'),flush=True)
        (out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
