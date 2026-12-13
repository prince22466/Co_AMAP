"""298: two-grain contact payment. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=17.7776
L=17.793636991743124
import lzma
def locate(p):
    p=str(p)
    if p=='submission_13.csv':return Path('submissions')/p
    if p.startswith('dotty_1/'):return Path(__file__).resolve().parent.parent/p.removeprefix('dotty_1/')
    return Path(p)
def sha(path):return hashlib.sha256(locate(path).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20,
      'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
      'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
      'dotty_1/astra63_offbound190/verifier.py':'240edc7168aacb4705d88a492b9ff98f24a61375ad6426e11005fe8b3b9b8fde'}
assert all(sha(k)==v for k,v in pins.items())
def donor(n):
    assert n in (299,)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(open('submissions/submission_13.csv')) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(299)
C=17.777594
def sat(H,P):
    i,j=np.indices((len(H),len(P)))
    return sat_pairs(H,P,i.ravel(),j.ravel()).reshape(len(H),len(P))
r=q-[L/2,L/2,0]
ii=np.arange(len(q))

from scipy.optimize import linprog
from scipy.sparse import coo_matrix,vstack
def bearing(z):
    return np.stack((np.cos(z),np.sin(z)),axis=-1)
def h(z):return 0.5*(abs(np.cos(z))+abs(np.sin(z)))
def matrix(P,F=None):
    if F is None:F=cKDTree(P[:,:2]).query_pairs(1.95,output_type='ndarray')
    i,j=F.T
    z=P[:,2]
    theta=np.c_[z[i],z[i]+np.pi/2,z[j],z[j]+np.pi/2]
    U=bearing(theta)
    d=P[j,:2]-P[i,:2]
    dU=np.einsum('nk,nak->na',d,U)
    U=U*np.where(dU[:,:,None]<0,-1.,1.)
    B=.5+h(z[i]-z[j])
    G=abs(dU)-B[:,None]
    return F,U,B,G
F,U,B,G=matrix(r)
M=len(F); N=len(r); I,J=F.T
w=np.array([[1.,0.],[-1.,0.],[0,1.],[0,-1.]])

def index(i,j):return int(np.flatnonzero((I==i)&(J==j))[0])
front=[(14,35,1),(59,121,1),(207,230,0),(262,280,0)]
flanks=[(34,47,2),(237,272,1),(136,164,3)]
def faces(arm,P=r):
    ix=matrix(P,F)[-1].argmax(1)
    for i,j,z in arm:ix[index(i,j)]=z
    return ix

chain=[14,36,45,82,59,57,55,53,51,47,56,84,90,125,136,164,159,209,242,237,239,241,203,205,207,260,235,261,262]
edges=[index(*sorted([i,j]))for i,j in zip(chain,chain[1:])]
arms=front+flanks
E=list(dict.fromkeys(edges+[index(i,j)for i,j,k in arms]))
def equations(roles=r,active=arms,R=.12,drop=[127],eq=E,cost=.002,cut=False):
    FF,UU,B0,G0=matrix(roles,F)
    ix=faces(active)
    n=UU[np.arange(M),ix]
    mat=coo_matrix((np.c_[n,-n].ravel(),(np.arange(M).repeat(4),np.c_[2*I,2*I+1,2*J,2*J+1].ravel())),shape=(M,2*N+1)).tocsr()
    ww=coo_matrix((np.tile(np.c_[w,-np.ones(4)*.5].ravel(),N),(np.arange(4*N).repeat(3),np.repeat(np.c_[2*ii,2*ii+1,np.full(N,2*N)],4,axis=0).ravel())),shape=(4*N,2*N+1))
    v0=r[:,:2].ravel()
    mask=~np.isin(ii,drop)
    good=np.r_[mask[I]&mask[J],mask.repeat(4)]
    X=vstack([mat,ww],format='csr')
    Y=np.r_[-B0,-h(roles[:,2]).repeat(4)]
    if cut:Y[[index(136,164),index(126,165)]]-=cost
    toss=[index(i,j)for i,j,k in active]
    if toss:
        m=len(toss)
        old=UU[toss,G.argmax(1)[toss]]
        oldm=coo_matrix((np.c_[-old,old].ravel(),(np.arange(m).repeat(4),np.c_[2*I[toss],2*I[toss]+1,2*J[toss],2*J[toss]+1].ravel())),shape=(m,2*N+1))
        X=vstack([X,oldm],format='csr')
        Y=np.r_[Y,B0[toss]-cost]
        good=np.r_[good,good[toss]]
    if eq:
        X=vstack([X,-mat[eq]],format='csr')
        Y=np.r_[Y,B0[eq]]
        good=np.r_[good,good[eq]]
    opt=linprog(np.r_[np.zeros(2*N),1],X[good],Y[good],bounds=list(zip(v0-R,v0+R))+[(0,None)],method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-9})
    if opt.success:
        row=np.zeros(len(Y))
        row[good]=-opt.ineqlin.marginals
    else:row=None
    return opt,row,X,Y
cut_edges=[j for j in E if j!=index(136,164)]

from collections import defaultdict
from ..astra63_offbound190.verifier import K,pt,cs,pi2,big,sm
import resource
def exact_donor():
    # Nominal x and y predictors defined by decimal CSV minus this
    # round anchor. They need not be rounded to an exact wall.
    data=[d for d in csv.DictReader(open('submissions/submission_13.csv'))if d['n']=='299']
    def fold(v):return pt(v)-pi2 if float(v)>.79 else pt(v)
    anchor=pt('8.896818485889')
    P=[([pt(d['x'])-anchor,pt(d['y'])-anchor],fold(d['angle']))for d in data]
    assert all(int(d['square_id'])==k for k,d in enumerate(data))
    assert max(abs(p.l/K-r[i,j]) for i,(v,z) in enumerate(P)for j,p in enumerate(v+[z]))<1e-10
    return P
def price(y):
    # Floating solves only find candidate multipliers; verify below.
    steps=[]
    ix=faces(arms)
    for key,m in y:
        u=int(round(m*1e12))
        if u<=0:continue
        if len(key)>2:
            steps.append(list(map(int,key))+[0,u]);continue
        k,br=key
        if M<=k<M+4*N:
            i,j=divmod(k-M,4);steps.append([int(i),int(j),br,u])
        else:
            l=k
            f=int(ix[l])
            i,j=int(I[l]),int(J[l])
            z=r[i if f<2 else j,2]+(np.pi/2 if f%2 else 0)
            s=1 if (bearing(z)@U[l,f])>0 else -1
            steps.append([i,j,f,s,br,u])
    return steps
def price0(z,br):
    c,s=cs(z);return (c+br*s)/2
def derivative(z,br):
    c,s=cs(z);return (br*c-s)/2
def verify(steps,tilt='.020',axial='.001',drift='.12',no_bank_face=False):
    # Force proof permits completely independent center and angle changes.
    P=exact_donor();rho=pt(drift)
    A=[pt(axial if z.l==z.h==0 else tilt)for v,z in P]
    assert sum(not(z.l==z.h==0)for v,z in P)==115
    force=defaultdict(lambda:pt(0));grad=defaultdict(lambda:pt(0))
    cross=defaultdict(lambda:pt(0));error=pt(0);base=pt(0);den=pt(0)
    active=set();ix=faces(arms)
    for rec in steps:
        assert all(type(v)is int for v in rec)
        if len(rec)==7:
            t,j,a,e,f,_,m=rec
            assert 0<=t<N and 0<=j<N and 127 not in (t,j) and a in (0,1) and abs(e)==abs(f)==1 and m>0
            active.update([t,j])
            force[j,a]+=m*f*A[t]
            grad[t]+=m*e*rho
            cross[t,j,a]+=m*e*f
            base+=m*A[t]*(f*P[j][0][a]-rho)
            continue
        if len(rec)==4:
            i,t,br,m=rec;assert br in (-1,1)
            assert 0<=i<N and 0<=t<4 and i!=127 and m>0
            active.add(i)
            v,z=P[i]
            den+=pt(m)/2
            base+=m*price0(z,br)
            force[i,t//2]+=m*(-1 if t%2==0 else 1)
            grad[i]-=m*derivative(z,br)
            error+=m*pt('.354')*A[i]*A[i]
            continue
        i,j,f,flip,br,m=rec;assert br in (-1,1)
        assert 0<=i<j<N and 127 not in (i,j) and f in range(4) and abs(flip)==1 and m
        k=index(i,j)
        assert m>0 and f==ix[k]
        active.update([i,j])
        t=i if f<2 else j
        c,s=cs(P[t][1])
        n=[c*flip,s*flip]if f%2==0 else [-s*flip,c*flip]
        dn=[-n[1],n[0]]
        d=[P[j][0][a]-P[i][0][a]for a in (0,1)]
        assert big(sum(x*y for x,y in zip(n,d)),0)

        if no_bank_face and all(P[l][1].h==P[l][1].l==0 for l in (i,j)):
            # An arbitrary geometric separator for a true pair suffices.
            perp=abs(d[1-(f%2)])+2*rho
            on=abs(d[f%2])+2*rho
            assert sm(perp+A[i]*on,1) and big(abs(d[f%2]),2*rho)
            base+=m*(1-A[i]*perp)
            for a in range(2):
                force[j,a]+=m*n[a];force[i,a]-=m*n[a]
            continue
        z=P[i][1]-P[j][1]
        if sm(abs(z),'.00000000001'):assert P[i][1].l==P[j][1].l and P[i][1].h==P[j][1].h
        base+=m*(pt('.5')+price0(z,br))
        for a in range(2):
            force[j,a]+=m*n[a];force[i,a]-=m*n[a]
            cross[t,j,a]+=m*dn[a];cross[t,i,a]-=m*dn[a]
            grad[t]+=m*dn[a]*d[a]
        grad[i]-=m*derivative(z,br);grad[j]+=m*derivative(z,br)
        limit=sum(abs(x)for x in d)+pt('2.829')*rho
        diff=A[i]+A[j]
        error+=abs(m)*(pt('.354')*diff*diff+limit*A[t]*A[t]/2)
    assert big(den,0)
    residual=sum(v*P[i][0][a]+abs(v)*rho for (i,a),v in force.items())
    linear=sum(abs(v)*A[i]for i,v in grad.items())
    mixed=sum(abs(v)*A[i]*rho for (i,_,_),v in cross.items())
    raw=(base-residual)/den
    lower=(base-residual-linear-mixed-error)/den
    assert big(den,0)
    return dict(supports=len(steps),roles=len(active),unneeded=298-len(active),
        pre_angle_floor_nano=(raw.l*10**9)//K,floor_nano=(lower.l*10**9)//K,
        cost_ceiling_nanos=[-(-(e/den).h*10**9//K)for e in [residual,linear,mixed,error]],
        selected=sorted(active),no_bank_face=no_bank_face,tilt=tilt,axial=axial,drift=drift)

def robust_price(tilt=.02,axial=.001,R=.12,cov=True,negative_only=False,no_ties=False):
    # Number each covariate by BOTH its owning angle and the seat
    # displacement component. Repeated occurrences share one variable.
    # This LP merely proposes multipliers. verify() is the exact check.
    vary=np.where(abs(r[:,2])>1e-8,tilt,axial)
    bounds=[(x-R,x+R)for x in r[:,:2].ravel()]+[(0,None)]
    bounds.extend([(-t,t)for t in vary])
    tags={};rr=[];cc=[];vv=[];rhs=[];order=[]
    def add(k,v):
        rr.append(len(rhs));cc.append(k);vv.append(v)
    def product_tag(t,j,a):
        key=(t,j,a)if cov else (len(rhs),t,j,a)
        if key not in tags:
            tags[key]=len(bounds);s=vary[t]*R;bounds.append((-s,s))
        return tags[key]
    def d(z):return .5*(-np.sin(z)+br*np.cos(z))
    def H0(z):return .5*(np.cos(z)+br*np.sin(z))
    ix=faces(arms)

    for k in range(M+4*N):
      for br in (-1,1):
        if M<=k<M+4*N:
            i,j=divmod(k-M,4)
            if i==127 or (negative_only and r[i,2]>.1):continue
            add(2*N,-.5);add(2*i+j//2,1 if j%2==0 else -1)
            add(2*N+1+i,d(r[i,2]))
            rhs.append(-H0(r[i,2])+.354*vary[i]**2)
            order.append((k,br));continue
        row=k
        i,j=F[row]
        if i==127 or j==127 or G[row].max()>.4:continue
        if no_ties and r[i,2]==r[j,2]==0 and min(abs(r[i,:2]-r[j,:2]))>.7:continue
        if negative_only and (r[i,2]>.1 or r[j,2]>.1 or (i,j)in {(237,272),(207,230),(136,164)}):continue
        sign=1
        f=ix[row]
        t=i if f<2 else j
        n=U[row,f]
        dn=np.array([-n[1],n[0]])
        D=r[j,:2]-r[i,:2]
        for a in range(2):
            add(2*i+a,sign*n[a]);add(2*j+a,-sign*n[a])
            add(product_tag(t,i,a),sign*dn[a]);add(product_tag(t,j,a),-sign*dn[a])
        add(2*N+1+t,-sign*(dn@D))
        dz=d(r[i,2]-r[j,2])
        add(2*N+1+i,sign*dz);add(2*N+1+j,-sign*dz)
        err=.354*(vary[i]+vary[j])**2+.5*(abs(D).sum()+2.829*R)*vary[t]**2
        rhs.append(-sign*(.5+H0(r[i,2]-r[j,2]))+err)
        order.append((k,br))
    if cov:
        for (t,j,a),k in tags.items():
            for e in (-1,1):
                for f in (-1,1):
                    add(k,-e*f);add(2*N+1+t,-e*R);add(2*j+a,-f*vary[t])
                    rhs.append(vary[t]*(R-f*r[j,a]))
                    order.append((t,j,a,e,f))
    X=coo_matrix((vv,(rr,cc)),shape=(len(rhs),len(bounds))).tocsr()
    obj=np.zeros(len(bounds));obj[2*N]=1
    o=linprog(obj,X,rhs,bounds=bounds,method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-9})
    assert o.success
    return o.fun,price(zip(order,-o.ineqlin.marginals))
def audit(out,X,W,C):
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

import sys,warnings
from scipy.optimize import OptimizeWarning
warnings.filterwarnings('ignore',message='Unrecognized options detected.*',category=OptimizeWarning)
def physical(name,cut=False):
    if name in ('base299','remove127'):
        P=r.copy()
        width=L
        ac=[];eq=[]
    else:
        ac=arms[:6]if cut else arms
        eq=cut_edges if cut else E
        o,_,_,_=equations(active=ac,eq=eq,cut=cut)
        assert o.success
        P=np.c_[o.x[:-1].reshape(-1,2),r[:,2]]
        width=o.fun
    d=P-r
    kept=np.arange(N)if name=='base299'else np.delete(np.arange(N),127)
    g=matrix(P,F)[-1]
    pressure=[]
    for i,j,z in ac:
        k=index(i,j);u=int(G[k].argmax())
        assert g[k,u]<=-.002+1e-8 and abs(g[k,z])<1e-8
        pressure.append([i,j,u,z,-float(G[k,z]),-float(g[k,u])])
    if cut:assert min(g[index(126,165)].max(),g[index(136,164)].max())>=.002-1e-8
    for k in eq:assert abs(g[k].max())<1.e-8
    moved=np.max(abs(d[kept,:2]),1)
    assert moved.max()<.120000001
    Z=P[kept]+[width/2,width/2,0]
    stats=audit(root/name,Z,width+.00001,width)
    return dict(n=len(kept),nominal=width,excess=width-W,displacement=moved.max(),
                shifted=int((moved>1e-4).sum()),pressure=pressure,
                active=len(eq),worst_contact=max([float(abs(g[k].max()))for k in eq]+[0.]),
                direct_seam=[float(g[index(136,164)].max()),float(g[index(126,165)].max())],
                audit=stats)
def run():
    assert __debug__ and len(E)==34 and len(np.unique(F[E]))==35
    file=root/'receipt.json'
    if '--verify' in sys.argv:
        body=json.loads(file.read_bytes() if file.exists() else lzma.decompress(file.with_suffix(".json.xz").read_bytes()))
        for key,data in body['prices'].items():
            out=verify(data['tape'])
            assert out==data['bound']
            if key.startswith('free'):
                assert verify(data['tape'],axial='.0003',no_bank_face=True)==data['no_bank_face']
                assert data['no_bank_face']['floor_nano']>=17778174594
            print(key,out['floor_nano'])
        assert min(body['prices'][k]['bound']['floor_nano']for k in ('lift','second'))>=17780000000
        return
    bodies={}
    for name in ['base299','remove127','split','coupled']:
        z=bodies[name]=physical(name,cut=name=='split')
        print(name,z['nominal'],z['audit']['v20']['side'])
    guards={}
    for key in ['loose','lift','second','freeA','freeB']:
        approx,tape=robust_price(cov=(key!='loose'),negative_only=(key in ('second','freeB')),no_ties=key.startswith('free'))
        bound=verify(tape)
        if key!='loose':assert bound['floor_nano']>=17780000000
        guard=guards[key]=dict(raw_lp_diagnostic=approx,tape=tape,bound=bound)
        if key.startswith('free'):
            plain=guard['no_bank_face']=verify(tape,axial='.0003',no_bank_face=True)
            assert plain['floor_nano']>=17778174594
            print(key,'agnostic-bank',plain['floor_nano'])
        print(key,approx,bound['roles'],bound['floor_nano'])
    freeA,freeB=[guards[k]for k in ('freeA','freeB')]
    pairs=lambda t:{tuple(u[:2]) for u in t['tape']if len(u)==6}
    sw={(i,j)for i,j,f in arms}
    assert pairs(freeA)&sw=={(14,35)} and pairs(freeB)&sw=={(262,280)}
    overlap=set(freeA['bound']['selected'])&set(freeB['bound']['selected'])
    assert all(r[i,2]==0 for i in overlap)
    print('shared upright labels only',sorted(overlap))
    body=dict(pins=pins,reference=L,target=W,deletion=127,chain=chain,
              switches=arms,contacts=F[E].tolist(),physical=bodies,prices=guards)
    file.write_text(json.dumps(body,sort_keys=True,allow_nan=False,indent=2)+'\n')
    print(sha(file),'CPU_s',process_time()-tick,'peak_RSS_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':run()

