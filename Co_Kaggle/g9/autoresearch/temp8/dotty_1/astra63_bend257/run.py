"""257: cold bent footprint. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
import warnings
from scipy.optimize import OptimizeWarning
warnings.filterwarnings("ignore",message="Unrecognized options detected.*",category=OptimizeWarning)
W=16.530533905932784
L=16.535533905932784
def sha(path):return hashlib.sha256((Path("submissions")/path if path=="submission_13.csv" else Path(path)).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
def donor(n):
    assert n in (257,)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(open('submissions/submission_13.csv')) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(257)
C=16.530526
ii=np.arange(len(q))
T=ii[np.abs(q[:,2])>.01]
A=ii[np.abs(q[:,2])<.01]
# Integer units 1/35,000,000 ensure .1, /7 and all site centers exact.
K=35_000_000;L0=K//10
def corner_sites():
    a=16_530_526*35-K
    return np.array([((a-2*i*K)*sx//2+(a-2*(m-i)*K)*sy//2,
                      (a-2*i*K)*sx//2-(a-2*(m-i)*K)*sy//2,0)
             for sx,sy,n in [(1,-1,14),(-1,1,14),(1,1,6),(-1,-1,6)]
             for m in range(n+1)for i in range(m+1)],dtype=np.int64)
def frame(bend):
    # signed registration r=x+y, s=x-y
    # Delta s = .7 on elbow. Delta r = 1.5 if bent, 93/70 if straight.
    P=corner_sites().tolist();anchors=[];labels=[]
    for arm in [0,1]:
        a=1 if (not arm or not bend)else -1
        z=-1 if not arm else 1
        dr=15*L0 if bend else 93*K//70
        r0=z*dr//2
        s0=(7*z-28)*L0//2
        forced={(i*z,j) for i in range(3)for j in [0,-1,-2]}
        forced.update((i*z,j)for i in [7,8] for j in [a*z,a*z-1])
        forced.update((i*z,min(0,a*z))for i in range(3,7))
        for i in range(-16,17):
          for j in range(-12,13):
            r=r0+(14*i+2*a*j)*L0
            s=s0+(2*a*i-14*j)*L0
            if z*r< -2*K or abs(s)>7*K or abs(r)+abs(s)>17*K:continue
            if (i,j)in forced:anchors.append(len(P))
            labels.append((arm,i,j));P.append((r,s,a))
    assert len(anchors)==34
    return np.array(P,dtype=np.int64),np.array(anchors),labels
def forbidden(P,h=0):
    # h = uncertainty radius of common translation of both tilted arms in each of r,s.
    a,b=P[:,2,None],P[:,2][None,:]
    r,s=(P[:,None,:2]-P[None,:,:2]).transpose(2,0,1)
    A=abs(r);D=abs(s)
    straight=(a==0)&(b==0)
    mixed=(a==0)^(b==0)
    orientation=np.where(a==0,b,a)
    ua=abs(7*r+orientation*s)
    va=abs(7*s-orientation*r)
    upr=A+D<2*K
    ax=(A+D+2*h<24*L0)&(np.maximum(ua,va)+8*h<12*K)
    same=np.maximum(ua,va)<10*K
    cross=(7*np.maximum(A,D)+np.minimum(A,D)<112*L0)
    conflict=np.where(straight,upr,np.where(mixed,ax,np.where(a==b,same,cross)))
    np.fill_diagonal(conflict,False)
    return conflict
def chart(P,anchors,r,s,h):
    Z=P.copy()
    Z[Z[:,2]!=0,:2]+=[r,s]
    # Full wall C and radial slots.
    mask=(np.abs(Z[:,:2]).sum(1)<=np.where(Z[:,2]!=0,16_530_526*35-14*L0+2*h,16_530_526*35-K))
    if not mask[anchors].all():return None
    ids=np.flatnonzero(mask);F=forbidden(Z[mask],h)
    force=np.flatnonzero(np.isin(ids,anchors));assert len(force)==len(anchors)
    assert not F[force][:,force].any()
    allowed=~F[force].any(0)
    return ids[allowed],F[allowed][:,allowed],Z
def matching(g):
    # deterministic greedy matching and clique absorption
    opaque=set(range(len(g)))
    links=[set(map(int,np.flatnonzero(e)))for e in g]
    groups=[]
    for k in sorted(opaque,key=lambda i:(len(links[i]),i)):
        if k not in opaque:continue
        opaque.remove(k)
        clique=[k]
        legal=links[k]&opaque
        while legal:
            v=min(legal,key=lambda j:(len(links[j]&opaque),j))
            opaque.remove(v);clique.append(v)
            legal&=links[v]
        groups.append(clique)
    assert sorted(i for c in groups for i in c)==list(range(len(g)))
    assert all(g[i,j] for l in groups for i in l for j in l if i!=j)
    return groups
def pick(ids,F,Z):
    from scipy.optimize import milp,LinearConstraint,Bounds
    from scipy.sparse import csr_matrix
    u,v=np.where(np.triu(F,1));m=len(u)
    A=csr_matrix((np.ones(2*m), (np.tile(np.arange(m),2),np.r_[u,v])),shape=(m,len(F)))
    obj= -1.+(Z[ids,2]!=0)*1.e-4
    res=milp(obj,bounds=Bounds(0,1),integrality=1,constraints=LinearConstraint(A,ub=1),
            options={'threads':1,'mip_rel_gap':0.,'time_limit':2.})
    assert res.success
    take=res.x>.5
    assert not F[take][:,take].any()
    return ids[take]
def pay_line(X,axis,offset):
    # coordinate of each tilted center in world x,y integer half-micro
    sx,sy,ori=X.T
    x=sx+sy if not axis else sx-sy
    y=sx-sy if not axis else sx+sy
    # arctan(3/4) for first arm +; swap axes reflects, changing sign
    ori=ori if not axis else -ori
    D=24*K
    out=[]
    for j in range(16):
        # x,y and t in world units * 2K; 4x+3y interval extent 5K, -3x+4y extent 5K.
        t=(2*j-15)*K+offset
        p=ori*(t-x)
        lo=12*y+np.maximum(-20*K-16*p,-15*K+9*p)
        hi=12*y+np.minimum(20*K-16*p,15*K+9*p)
        it=sorted((a,b)for a,b in zip(lo,hi)if b>a)
        wall=16_535_540*35*12
        z=-wall;count=0
        for a,b in it+[(wall,wall)]:
            assert a>=z
            count+=(a-z)//D
            z=b
        out.append(int(count))
    return out
def stair(X,axis):
    lines=np.array([pay_line(X,axis,k*K//50)for k in range(-23,24)])
    rows=lines[:,0]
    path=[[k]for k in range(47)]
    for j in range(1,16):
        choice=[k+int(rows[k:].argmin())for k in range(47)]
        rows=rows[choice]+lines[:,j]
        path=[path[p]+[k]for k,p in enumerate(choice)]
    p=path[int(rows.argmin())]
    return dict(bound=int(rows.min()),phases=[k-23 for k in p],ranks=lines[p,range(16)].tolist())
def weighted_graph(g):
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    # enumerate all maximal cliques by Bron-Kerbosch bitsets
    N=len(g);adj=[sum(1<<int(i)for i in np.flatnonzero(row))for row in g]
    def walk(v,p,x):
        if not p:
            if not x:yield v
            return
        take=p&~adj[(p&-p).bit_length()-1]
        while take:
            idx=take&-take;take-=idx
            j=idx.bit_length()-1
            yield from walk(v+[j],p&adj[j],x&adj[j])
            p-=idx;x|=idx
    sets=list(walk([],2**N-1,0))
    assert all(g[i,j] for l in sets for i in l for j in l if i!=j)
    u,v=zip(*((a,j)for j,s in enumerate(sets)for a in s))
    M=csr_matrix((np.ones(len(u),np.int64),(u,v)),shape=(N,len(sets)))
    sol=linprog(np.ones(len(sets)),-M,-np.ones(N),bounds=(0,None),method='highs',options={'threads':1})
    assert sol.success and np.isfinite(sol.x).all() and sol.x.max()<1000
    W=np.maximum(np.ceil(sol.x*1e6),0).astype(np.int64)
    need=np.maximum(1_000_000-M@W,0)
    assert min(M@W+need)>=1_000_000
    return (int(sum(W)+sum(need))//1_000_000)
# Parameter box: both arms translated by (x,y) in r,s; their relative
# contact slide beta changes dr by -2 beta/7 and ds by 2 beta.
Kxy=26_000*35
def prepare(P,anchors,labels):
    z=np.r_[np.zeros(len(P)-len(labels),dtype=np.int64),
            np.array([2*arm-1 for arm,i,j in labels],dtype=np.int64)]
    ii,jj=np.triu_indices(len(P),1)
    # A pair too far apart can simply be omitted from this upper-bound graph.
    small=(np.abs(P[ii,:2]-P[jj,:2]).sum(1)<=6*K)
    i,j=ii[small],jj[small];a=P[i,2];b=P[j,2]
    dz=z[i]-z[j];dA=abs(z[i])-abs(z[j])
    r0,s0=(P[i,:2]-P[j,:2]).T
    same=(a==b)
    mixed=dA!=0
    arm=np.where(a==0,b,a)
    def graph(x,y,t,u,v,w):
        assert t%7==w%7==0
        # cell half-widths u,v,w in x,y,t
        R=P[:,0]+abs(z)*x-z*(t//7)
        S=P[:,1]+abs(z)*y+z*t
        inwall=(z==0)|(abs(R)+abs(S)<=16_535_540*35-14*L0+u+v+w+w//7)
        if not inwall[anchors].all():return None
        dr=r0+ dA*x-dz*(t//7)
        ds=s0+ dA*y+dz*t
        ur=abs(dA)*u+abs(dz)*(w//7)
        us=abs(dA)*v+abs(dz)*w
        upr=abs(dr)+abs(ds)+4*Kxy<2*K
        ax=(abs(dr)+abs(ds)+ur+us+2*Kxy<24*L0)&(abs(7*dr+arm*ds)+7*ur+us+14*Kxy<12*K)&(abs(7*ds-arm*dr)+ur+7*us+14*Kxy<12*K)
        par=(abs(7*dr+arm*ds)+7*ur+us<10*K)&(abs(7*ds-arm*dr)+ur+7*us<10*K)
        alt=(7*(abs(dr)+ur)+(abs(ds)+us)<112*L0)&(7*(abs(ds)+us)+(abs(dr)+ur)<112*L0)
        edge=np.where(mixed,ax,np.where(a==0,upr,np.where(same,par,alt)))
        ii=i[edge];jj=j[edge]
        G=np.zeros((len(P),len(P)),bool)
        G[ii,jj]=G[jj,ii]=True
        viable=inwall&~G[anchors].any(0)
        if not viable[anchors].all():return None
        return G[viable][:,viable]
    return graph
def continuous(P,A,T):
    from collections import Counter
    graph=prepare(P,A,T)
    stack=[(0,0,0,K,K,35*K//100,0)]
    hist=Counter();impossible=depth=weighted=0
    while stack:
        x,y,t,u,v,w,d=stack.pop()
        depth=max(depth,d)
        g=graph(x,y,t,u,v,w)
        if g is None:impossible+=1;continue
        n=len(matching(g))
        if n>252 and max(u,v,w)<K//6:
            n=min(n,len(matching(g[::-1,::-1])))
        if n>252 and max(u,v,w)<K//8:
            n=min(n,weighted_graph(g));weighted+=1
        if n<=252 or (d>=14 and n<=254):
            hist[n]+=1
            continue
        assert d<16
        m=int(np.argmax([10*u,10*v,13*w]))
        h=[u,v,w];assert h[m]%2==0
        h[m]//=2
        for sign in (-1,1):
            p=[x,y,t];p[m]+=sign*h[m]
            stack.append((*p,*h,d+1))
    return dict(maximum=max(hist),leaves=dict(hist),empty=impossible,depth=depth,weighted_checks=weighted)
def audit(out,X,W=W,C=C):
    # Positive margins while preserving side-one squares.
    Z=np.c_[X[:,:2]*(1+2.e-7)+1.e-6,X[:,2]]
    i,j=np.triu_indices(len(Z),1)
    raw=sat_pairs(X,X,i,j)
    p=sat_pairs(Z,Z,i,j);V=verts(Z);wall=np.minimum(V,W-V).min()
    assert np.minimum(verts(X),C-verts(X)).min()>-1e-10 and raw.min()>-1e-10 and p.min()>1.9e-7 and wall>2.e-7
    rec=audit_control(out,Z,W)
    assert rec['n']==len(Z) and len(rec['routes'])==4 and rec['side']<W
    return dict(n=len(Z),upright=int((abs(Z[:,2])<1e-8).sum()),pairs=len(i),
        nominal_min=raw.min(),min_sat=p.min(),min_wall=wall,
        v20=rec,sha256=sha(out/rec['file']))


root=Path(__file__).parent
# Compact masks preserve the selected maximizers of the two fixed rational
# graphs. Discovery used pick() once per deterministic arm/register; replay
# checks primal sets and constructs independent integer upper certificates.
selection=[
 0x1818020180601c0701e07800000003c0f03c0601806030181800004233f0000c4f00006007e23fffffffffffffffffff18087063e7bffbffffffffffffffff,
 0x3030100e0380e0380701c000000003c0f03e0781f07c3e1e1800000433f000844f00000006223fffffffffffffffffff000c00f03f87fbff7fffffffffffff]
def construct(bend):
    P,anchors,labels=frame(bend)
    ids,F,Z=chart(P,anchors,K//2,-K//2,0)
    take=np.array([i for i in range(len(P))if selection[bend]>>i&1])
    assert set(anchors)<=set(take)<=set(ids)
    assert not forbidden(Z[take]).any() and len(take)==weighted_graph(F)==245
    ranks={}
    for side,(a,b)in enumerate([(0,120),(120,240),(240,268),(268,296)]):
        ranks[['SE','NW','NE','SW'][side]]=int(np.count_nonzero((take>=a)&(take<b)))
    rows=[]
    for arm in [0,1]:
        hits=[labels[i-296][1:]for i in take if i>=296 and labels[i-296][0]==arm]
        ranks['upper'if arm else'lower']=len(hits)
        rows.append({j:sorted(b for a,b in hits if a==j)for j in sorted(set(a for a,b in hits))})
    assert sum(ranks.values())==245
    first=296+labels.index((0,0,0))
    second=296+labels.index((1,0,0))
    dr,ds=Z[second,:2]-Z[first,:2]
    assert 7*dr+ds==(112*L0 if bend else 10*K)
    T=Z[take][Z[take,2]!=0]
    lines=[stair(T,axis)for axis in [0,1]]
    assert min(row['bound']for row in lines)+len(T)==(245 if bend else 246)
    p=Z[take]
    X=np.c_[(p[:,0]+p[:,1])/(2*K),(p[:,0]-p[:,1])/(2*K),np.arctan(.75)*p[:,2]]
    return X,dict(count=len(X),graph_upper=245,sites=len(P),allowed=len(ids),
        active_tilt=len(T),banks=ranks,tilted_rows=rows,lines=lines,elbow=[int(dr),int(ds)])
def run():
    assert len(T)==85 and len(A)==172 and abs(verts(q).max()-L)<1e-10
    report=dict(pins=pins,gate=W,incumbent=L,calibration=audit(root/'calibration',q,L+8e-6,L))
    for bend,name in [(True,'bent'),(False,'straight')]:
        X,h=construct(bend)
        h['audited']=audit(root/name,X+[C/2,C/2,0])
        h['envelope']=continuous(*frame(bend))
        assert h['envelope']['maximum']<=254
        print(name,h['count'],h['banks'],h['envelope'],process_time()-tick,flush=True)
        report[name]=h
    f=root/'receipt.json'
    f.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(sha(f),'cpu',process_time()-tick)
if __name__=='__main__':run()

