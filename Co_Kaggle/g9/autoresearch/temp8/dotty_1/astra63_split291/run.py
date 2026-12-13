"""Single 291 split-panel joint lane. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=17.53053390593282
L=17.53553390593282
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
source_csv=next(p for p in (Path('submission_13.csv'),Path('submissions/submission_13.csv')) if p.is_file())
assert all(sha(source_csv if k=='submission_13.csv' else k)==v for k,v in pins.items())
def donor(n):
    assert n in (291,)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(source_csv.open()) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(291)
D=2**-.5
R=D*np.array([[1.,-1.],[1.,1.]])
C=17.530527
g=C-17
def allowed(X,Y):
 i,j=np.where(np.sum((Y[:,None,:2]-X[None,:,:2])**2,axis=2)<2.00001)
 ok=np.ones(len(Y),bool)
 ok[i[sat_pairs(Y,X,i,j)<-1e-10]]=False
 return ok
def center(t,v):
 return np.array([t-v,t+v])/2
def sheet(t,v,h):
 coords=np.array([(u,v)for u in np.arange(h)-.5*(h-1) for v in range(-2,3)])
 return np.c_[center(t,v)+coords@R.T,np.full(len(coords),np.pi/4)]
a=(8.55,.25);b=(17.01,2.25)
A=sheet(*a,5);B=sheet(*b,4)
P=np.r_[A,B]
mid=np.array([D*(a[0]+b[0])/2+.25,D*(a[1]+b[1])/2])
def bank(t,v):
 i,j=np.mgrid[:17,:17]
 x=i+.5+g*np.where(j<t,i>=4,i>=7)
 y=j+.5+g*np.where(i<v,j>=4,j>=9)
 return np.c_[x.ravel(),y.ravel(),np.zeros(289)]
# Arm-invariant exterior and aperture
U0=bank(7,6)
i,j=np.mgrid[:17,:17].reshape(2,-1)
rails=((i+j>=10)&(i+j<=14))
outer=U0[allowed(P,U0)&~rails]
host=np.r_[P,outer]
def cases(seats,caller):
    ok=allowed(caller,seats)
    V=verts(seats)
    ok&=np.minimum(V,C-V).min((1,2))>-1e-10
    return seats[ok]
ang=np.arctan(.75)
slopes=[0.,ang,-ang,np.pi/4]
def receivers():
    # interleaved integer ranks on both wall and shared-lane phases
    Uall=[]
    for dx in (0.,.065,g):
        for dy in (0.,.065,g):
            for r in slopes:
                Uall.append(np.c_[i[rails]+.5+dx,j[rails]+.5+dy,np.full(rails.sum(),r)])
    Uall=np.r_[tuple(Uall)]
    return cases(Uall,host)
def growth(t,delta,x):
    # x is world bearing. delta∈[-1,1] chooses opposing support side.
    z=.5*(abs(np.cos(x-np.pi/4))+abs(np.sin(x-np.pi/4)))
    shift=.5*((b[0]-a[0])*D-4.5)-z
    uv=mid+np.array([delta*shift,t])
    return np.r_[uv@R.T,x]
def tooth(j):
    return cases(np.array([growth(j+k,sign,x)for sign in(-1,0,1)
                for k in (-.125,0.,.125) for x in slopes]),host)
def orbit():
    teeth=[tooth(k)for k in range(-2,3)]
    post=np.vstack([receivers(),*[tooth(k) for k in range(-10,11)if abs(k)>2]])
    post=post[np.sort(np.unique(np.round(post,9),axis=0,return_index=True)[1])]
    sizes=list(map(len,teeth))
    roles=np.repeat(np.arange(6),[*sizes,len(post)])
    return np.vstack(teeth+[post]),roles
def graph(V,roles):
    Z=np.zeros((len(V),len(V)),bool)
    u,v=cKDTree(V[:,:2]).query_pairs(1.415,output_type='ndarray').T
    m=sat_pairs(V,V,u,v)<-1e-6
    Z[u[m],v[m]]=True
    Z|=Z.T
    Z|=(roles[:,None]==roles[None,:])&(roles[None,:]<5)
    np.fill_diagonal(Z,False)
    return Z
def cover(Z,order):
    group=[];cert=np.zeros(len(Z),int)
    for i in order:
        for j,g in enumerate(group):
            if all(Z[i,k]for k in g):
                g.append(i);cert[i]=j;break
        else:
            cert[i]=len(group);group.append([i])
    return cert,group
def covers(V,Z):
    M=Z.sum(1)
    return min((cover(Z,np.argsort(w,kind='stable'))for w in
        [M,-M,*[V[:,:2]@np.array([np.cos(t),np.sin(t)])for t in np.arange(0.,2*np.pi,np.pi/16)]]),key=lambda p:len(p[1]))
def deduce(Z,H,clamp=()):
    Y=[np.asarray(b) for b in H]
    if clamp:
        for i in clamp:
            for j,g in enumerate(Y):
                if i in g:Y[j]=np.array([i])
                else:Y[j]=g[~Z[i,g]]
                if not len(Y[j]):return None
    changed=True
    while changed:
        changed=False
        for i,g in enumerate(Y):
            banned=Z[g].all(0)
            for j,v in enumerate(Y):
                if i==j:continue
                if banned[v].any():
                    Y[j]=v[~banned[v]]
                    if not len(Y[j]):return None
                    changed=True
    return Y

V,roles=orbit()
Z=graph(V,roles);c,h=covers(V,Z)
def solve(V,roles,Z,h,sub=None,cut=512):
    n=len(Z)
    def bits(v):
        while v:
            x=v&-v
            yield x.bit_length()-1
            v-=x
    def BV(row):return int.from_bytes(np.packbits(row,bitorder='little'),'little')
    G=[BV(z)for z in ~Z]
    F=[sum(1<<int(i)for i in g)for g in h]
    F+=[BV(roles==j) for j in range(5)]
    # Additional one-per-role masks force the alternating face choices.
    if sub:
        F.extend(BV(q0)for q0 in sub)
    def rec(candidates,depth):
        nonlocal nodes
        nodes+=1
        if nodes>cut:raise ValueError("cap")
        while True:
            L=[a&candidates for a in F]
            if not all(L):return None
            union=0;single=0
            for v in L:
                union|=v
                if v&(v-1)==0:single|=v
            nc=union
            for i in bits(single):nc&=G[i]
            if nc!=candidates:
                candidates=nc;continue
            if all(single&w for w in L):return list(bits(single))
            for i in bits(union&~single):
                if not all(v&G[i]for v in L):nc^=1<<i
            if nc==candidates:break
            candidates=nc
        w=min((x for x in L if not (x&single)),key=int.bit_count)
        for i in bits(w):
            z=rec((candidates&~w|(1<<i))&G[i],depth+1)
            if z is not None:return z
        return None
    nodes=0
    z=rec((1<<n)-1,0)
    return z,nodes
xy=V[:,:2]@R-mid
ret,n=solve(V,roles,Z,h,[(roles==j)&(xy[:,0]*(-1)**j>.1) for j in range(5)])
postids=[i for i in ret if roles[i]==5]
edgeIDs={k:[i+36*j for j in range(5)] for k,i in [('center',19),('slide',15),('low',3),('high_center',31),('high_slide',27)]}
edgeIDs.update(stagger=[i for i in ret if roles[i]<5])
def audit(out,X,W=W):
    # Positive margins while preserving side-one squares.
    Z=np.c_[X[:,:2]*(1+2.e-7)+1.e-6,X[:,2]]
    i,j=np.triu_indices(len(Z),1)
    raw=sat_pairs(X,X,i,j)
    p=sat_pairs(Z,Z,i,j);V=verts(Z);wall=np.minimum(V,W-V).min()
    assert raw.min()>-1e-10 and p.min()>1.9e-7 and wall>2.e-7
    rec=audit_control(out,Z,W)
    assert rec['n']==len(Z) and len(rec['routes'])==4 and rec['side']<W
    return dict(n=len(Z),upright=int((abs(Z[:,2])<1e-8).sum()),pairs=len(i),
        nominal_min=raw.min(),min_sat=p.min(),min_wall=wall,
        v20=rec,sha256=sha(out/rec['file']))

root=Path(__file__).resolve().parent
assert len(q)==291 and abs(verts(q).max()-L)<1e-10
for src,dst in ((q[40:65],A),(q[110:130],B)):
    assert np.max(abs(src[:,:2]-src[:,:2].mean(0)-dst[:,:2]+dst[:,:2].mean(0)))<1e-10
    assert np.max(abs(abs(src[:,2])-np.pi/4))<1e-10
assert len(host)==229 and len(outer)==184 and len(h)==50
assert sorted(k for group in h for k in group)==list(range(len(V)))
# Every bin is a clique even if the solver's branching/heuristic changes.
for group in h:
    assert Z[np.ix_(group,group)].sum()==len(group)*(len(group)-1)
assert len(ret)==50 and not Z[np.ix_(ret,ret)].any()
assert len(postids)==45 and np.all(V[postids,2]==0)
assert np.allclose(V[192],[3.5,8.5,0.]) and 192 in postids
(root/'classes.txt').write_text(''.join(' '.join(map(str,group))+'\n'for group in h))
# Same feasible receivers except when a clashing endpoint demands a removal.
r=dict(pins=pins,source_W=L,source_measured=verts(q).max(),C=C,gate=W,
    source_padded=audit(root/'calibration',q,L+1e-5),fixed_45=len(P),fixed_axial=len(outer),
    registrations=[a,b],active_ranks=[10,11,12,13,14],requested_receivers=57,
    actual_lane_candidates=len(V),options_per_role=np.bincount(roles).tolist(),
    bad_pairs=int(Z.sum())//2,classes=len(h),finite_menu_cap=len(host)+len(h),
    classes_sha256=sha(root/'classes.txt'),alternating_nodes=n,
    witnesses={})
for key,ids in edgeIDs.items():
    conflicts=[(i,j,float(sat_pairs(V,V,np.array([i]),np.array([j]))[0]))
            for i in ids for j in postids if Z[i,j]]
    posts=[j for j in postids if not Z[ids,j].any()]
    assert not conflicts or len(conflicts)==1 and conflicts[0][1]==192
    arc_closure=deduce(Z,h,ids) is None
    assert arc_closure==(len(posts)==44)
    Q=np.r_[host,V[ids],V[posts]]
    r['witnesses'][key]=dict(edge=ids,receivers=posts,conflicts=conflicts,
       all_50_ruled_out_by_clamped_bins=arc_closure,**audit(root/key,Q))
    print(key,len(Q),'n, receivers',len(posts))
# Is a stand-alone endpoint transfer possible at fixed bearing?
F=(b[0]-a[0])*D-4.5
bound=(4+D-V[175,0])/D
corner=np.array([growth(2+dt,side,np.pi/4)[:2]for dt in(-.125,.125)
                 for side in (-1,1)])-V[192,:2]
max_other=np.max(np.abs(np.c_[corner[:,1],corner@R]),0)
assert corner[:,0].min()>0 and max_other.max()<.5+D and F-1<1
assert bound>0
single=sat_pairs(V,V,np.array([127]),np.array([171]))[0]
assert abs(single+.125)<1.e-10
r.update(normal_lane_width=F,relative_normal_freedom=F-1,other_projection_max=max_other.tolist(),
    forbidden_if_projected_below=.5+D,required_negative_slide=bound,
    terminal_only_pair=[127,171],terminal_only_gap=single)
f=root/'receipt.json'
f.write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n')
print(sha(f),'CPU',process_time()-tick)

