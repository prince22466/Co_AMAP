"""294 to 295: paired off-register preflight. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
W=17.693042929357346
L=17.656854249492397
def sha(path):return hashlib.sha256((Path("submissions")/path if path=="submission_13.csv" else Path(path)).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
def donor(n):
    assert n in (294,)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(open('submissions/submission_13.csv')) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(294)
C=17.693036
def sat(H,P):
    i,j=np.indices((len(H),len(P)))
    return sat_pairs(H,P,i.ravel(),j.ravel()).reshape(len(H),len(P))
r=q-[L/2,L/2,0]
ii=np.arange(len(q))
T=ii[np.abs(q[:,2])>.01]
A=ii[np.abs(q[:,2])<.01]
R=np.array([[1,1],[1,-1]])*np.sqrt(.5)
UV=r[T,:2]@R
B=C/2
def corners():
 P=[];ids=[]
 for kx,ky,e in [(1,-1,12),(-1,1,12),(1,1,7),(-1,-1,7)]:
    for s in range(e+1):
       for i in range(s+1):
         P.append([(B-.5-i)*kx,(B-.5-s+i)*ky,0]);ids.append([kx,ky,s,i])
 return np.array(P),np.array(ids)

# normalized host
P,ids=corners()
tilts=np.c_[UV.round(9)@R,np.full(120,np.pi/4)]
H=np.vstack([P,tilts])
# Integer host proof. Distances use micro-units.
from math import isqrt
from collections import Counter
K=10**6
def nominal():
    # Up to sqrt(2)/K center error by signed floor in rotated coordinates.
    B=8_846_518
    a=np.array([[(B-K//2-i*K)*sx,(B-K//2-(s-i)*K)*sy]for sx,sy,s,i in ids],dtype=np.int64)
    def mul(z):
        return (1 if z>=0 else -1)*(isqrt(2*(int(z)*K)**2)//4)
    t=np.rint(2*UV).astype(int)
    assert np.abs(2*UV-t).max()<1.e-10
    assert set(map(tuple,t))==set((u,v)for u in range(-14,15,2)for v in range(-7,8,2))
    b=np.array([[mul(u+v),mul(u-v)]for u,v in t],dtype=np.int64)
    out=np.vstack([a,b])
    assert abs(out/K-H[:,:2]).max()<1.001e-6
    return out
M=nominal()
def guard(M,bound=100_000):
    dx,dy=abs(M[:,None,:]-M[None,:,:]).transpose(2,0,1)
    ob=np.arange(len(M))>=254
    mix=ob[:,None]!=ob[None,:]
    radius=np.where(mix,1_207_106,1_000_000)
    xok=(np.maximum(dx,dy)+bound<radius)|(ob[:,None]&ob[None,:])
    vok=((dx+dy)*707107<(radius-bound)*K)|(~ob[:,None]&~ob[None,:])
    g=xok&vok
    np.fill_diagonal(g,False)
    return g
conf=guard(M)
cover= [[45, 210], [54, 253], [55, 203], [65, 245], [66, 197], [67, 360], [68, 361], [69, 362], [70, 364], [71, 365], [72, 367], [73, 368], [74, 369], [75, 371], [76, 372], [77, 238], [78, 192], [80, 346], [81, 347], [82, 348], [83, 349], [84, 351], [85, 352], [86, 354], [87, 355], [88, 356], [90, 232], [136, 246], [145, 217], [146, 239], [156, 209], [157, 233], [159, 266], [160, 264], [161, 263], [162, 262], [163, 260], [164, 259], [165, 257], [166, 256], [167, 255], [168, 202], [169, 228], [170, 283], [171, 281], [172, 280], [173, 279], [174, 277], [175, 276], [176, 274], [177, 273], [178, 272], [179, 271], [181, 196], [205, 329], [206, 299], [207, 284], [211, 344], [212, 330], [213, 315], [214, 300], [215, 285], [216, 269], [240, 268], [241, 298], [242, 313], [243, 343], [244, 358], [248, 297], [249, 312], [250, 327], [251, 342], [79, 204, 359], [89, 252, 373], [158, 247, 267], [180, 208, 254]]
cover.extend([i]for i in sorted(set(range(len(H)))-set(sum(cover,[]))))
assert len(cover)==294 and sorted(sum(cover,[]))==list(range(len(H)))
assert all(conf[i,j]for l in cover for i in l for j in l if i!=j)
def get_N(cover):
    S=[sum(1<<int(i)for i in l)for l in cover]
    T=[sum(1<<int(i)for i in np.flatnonzero(row))for row in conf]
    def search(sets,chosen=0):
        while sets:
            m=min(sets,key=int.bit_count)
            if not m:return
            if m.bit_count()==1:
                chosen|=m
                ban=T[m.bit_length()-1]|m
                sets=[s&~ban for s in sets if s!=m]
            else:break
        else:yield chosen;return
        while m:
            pick=m&-m;m-=pick
            yield from search([s&~T[pick.bit_length()-1]for s in sets if not s&pick],chosen|pick)
    fixed=sum(s for s in S if s.bit_count()==1 and not T[s.bit_length()-1])
    groups=[s for s in S if not s&fixed]
    base=list(search(groups,fixed))
    return base,[p for k in range(len(groups))for p in search(groups[:k]+groups[k+1:],fixed)]
base,sub=get_N(cover)
assert len(base)==1 and len(sub)==302


iso=list(map(int,np.flatnonzero(~conf.any(1))))
host=sub+[base[0]^(1<<i)for i in iso]
assert len(host)==len(set(host)) and all(h.bit_count()==293 for h in host)
assert len(host)==504
def indices(n):
    while n:
        k=n&-n;yield k.bit_length()-1;n-=k
Hsel=np.array([list(indices(h))for h in host])
assert not conf[Hsel[:,:,None],Hsel[:,None,:]].any()
full=list(indices(base[0]))
assert ((base[0]>>254).bit_count(),len(full))==(120,294)
def outside(host,step=25_000,threshold=450_000):
    edge=8_350_000
    assert 2*edge%step==0 and step%2==0
    N=2*edge//step
    r=step//2
    pts=np.arange(-edge+r,edge,step,dtype=np.int64)
    assert len(pts)==N
    un=(1<<len(host))-1
    free=[sum(1<<j for j,h in enumerate(host)if not h>>i&1)for i in range(len(M))]
    alive=[un]*(N*N)
    for i,(x,y)in enumerate(M):
        a=np.flatnonzero(abs(pts-x)<1_300_000)
        b=np.flatnonzero(abs(pts-y)<1_300_000)
        dx=pts[a,None]-x
        dy=pts[b][None,:]-y
        if i<254:u,v=abs(dx)+r,abs(dy)+r
        else:
            u=((abs(dx+dy)+step)*707107+K-1)//K
            v=((abs(dx-dy)+step)*707107+K-1)//K
        hit=np.maximum(0,u-500_000)**2+np.maximum(0,v-500_000)**2<threshold**2
        g=free[i]
        j,k=np.where(hit)
        for t in (a[j]*N+b[k]):alive[t]&=g
    seen=[[]for h in host]
    for z,bits in enumerate(alive):
        for j in indices(bits):seen[j].append(divmod(z,N))
    d2=[]
    for cells in seen:
        if not cells:d2.append(0);continue
        side=(np.ptp(cells,axis=0)+1)*step
        d2.append(int(side@side))
    assert max(d2)<K*K
    return d2,seen
def rays(D,offset=0):
    # upper bound on upright occupancy using 17 probes
    lo=[];hi=[]
    for axis in (0,1):
        normals=np.stack([np.c_[np.cos(D[:,2]),np.sin(D[:,2])],np.c_[-np.sin(D[:,2]),np.cos(D[:,2])]],axis=1)
        slope=normals[:,:,axis];trans=normals[:,:,1-axis];assert np.abs(trans).min()>1e-4
        profile=[]
        for t in range(-8,9):
            b=slope*(D[:,axis,None]-t-offset)
            lower=D[:,1-axis]+(b/trans-.5/abs(trans)).max(1)
            upper=D[:,1-axis]+(b/trans+.5/abs(trans)).min(1)
            valid=upper-lower>1e-8
            order=np.argsort(lower[valid])
            gaps=np.r_[lower[valid][order],B]-np.r_[-B,upper[valid][order]]
            assert min(gaps)>-1e-8
            profile.append(int(np.floor(gaps+1e-8).sum()))
        lo.append(profile);hi.append(sum(profile))
    return dict(profile=lo,capacity=hi)
def Minkowski(q,bearing):
    # signed boundary normals of exact square-square Minkowski obstacle
    n=np.array([q[2],q[2]+np.pi/2,bearing,bearing+np.pi/2])
    n=np.c_[np.cos(n),np.sin(n)]
    n=np.concatenate([n,-n])
    ext=.5*sum((abs(n@np.array([np.cos(v),np.sin(v)]))+abs(n@np.array([-np.sin(v),np.cos(v)]))for v in [q[2],bearing]))
    return np.c_[n,ext+n@q[:2]]
def choose(O,i,deg):
    # finite true contact-menu vertices: intersections within .6 from nominal receiver
    S=H[i,:2]
    near=[j for j in O if j!=i and np.linalg.norm(H[j,:2]-S)<2.4]
    b=np.deg2rad(deg)
    N=np.vstack([Minkowski(H[j],b)for j in near])
    u,v=np.triu_indices(len(N),1)
    a,c,y=N[u].T;d,e,z=N[v].T
    det=a*e-c*d
    hit=abs(det)>1.e-7
    pts=np.c_[(y*e-z*c)[hit]/det[hit],(a*z-y*d)[hit]/det[hit]]
    pts=np.unique(pts[(abs(pts-S)<.6).all(1)].round(11),axis=0)
    Y=np.c_[pts,np.full(len(pts),b)]
    Y=Y[sat(Y,H[near]).min(1)>-2.e-10]
    Y=Y[(abs(sat(Y,H[near]))<1e-9).sum(1)>=2]
    paid=sat(Y,H[O])<-2.e-10
    assert (paid.sum(1)==1).all() and paid[:,O.index(i)].all()
    return Y
menu=[2,4,6.5,12,24,38]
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
def cert():
    nominal=guard(M,6)
    assert (nominal|conf==nominal).all()
    fixed=(sat(H,H)<-1e-8)
    np.fill_diagonal(fixed,False)
    assert np.array_equal(nominal,fixed)
    good=~nominal[Hsel[:,:,None],Hsel[:,None,:]].any((1,2))
    hostdiff=np.array([(z&~base[0]).bit_count()for z in host],int)
    assert good.sum()==432
    d2,seen=outside(host)
    d2nom,_=outside(host,threshold=499_997)
    assert all(not d2nom[i]for i in np.flatnonzero(good&(hostdiff>0)))
    assert max(d2)==661250000000 and len(base)==1 and len(host)==504
    hints={k:d2[host.index(base[0]^(1<<(k+80)))]for k in (230,245,222,237)}
    extremals=[list(indices(z^base[0]))for z,d in zip(host,d2)if d==max(d2)]
    assert [199] in extremals and [200] in extremals
    j=max(np.flatnonzero(good),key=lambda j:(hostdiff[j],j))
    lost=list(indices(base[0]&~host[j]));new=list(indices(host[j]&~base[0]))
    assert len(lost)==5 and len(new)==4 and not d2nom[j]
    return dict(graph_edges=int(conf.sum()//2),nominal_edges=int(nominal.sum()//2),
                cliques=len(cover),one_missing=len(host),nominal_survivors=int(good.sum()),
                guard_by_diamonds=dict(Counter((z>>254).bit_count()for z in host)),
                nominal_rewired=int((good&(hostdiff>0)).sum()),
                guarded_with_possible_disk=sum(d>0 for d in d2),
                guarded_cells=sum(map(len,seen)),guarded_max_diameter_squared_micro=max(d2),
                nominal_max_diameter_squared_micro=max(d for ok,d in zip(good,d2nom)if ok),
                extremals=extremals,donor_hints_squared_micro=hints,
                rewired=dict(lost=lost,added=new,possible_guard_diameter_sq=d2[j]),
                host_digest=hashlib.sha256(json.dumps(sorted(zip(host,d2,d2nom))).encode()).hexdigest()),H[Hsel[j]]
def sample():
    offsets=(-.145,0.,.145)
    def pay(Z):
        d=len(Z)-len(tilts)
        for t in offsets:
            assert rays(Z,t)['capacity']==[174-d,174-d]
    pay(tilts)
    arms={};poses={};samples={}
    A={i:{d:choose(full,i,d)for d in menu+[-d for d in menu]}for i in [199,200]}
    for i,items in A.items():
        samples[i]={str(d):len(v)for d,v in items.items()}
        for slots in items.values():
            for z in slots:pay(np.vstack([tilts,z]))
    for i in [199,200]:
        for sign in (-1,1):
            X=np.concatenate([A[199][d]for d in menu])
            Y=np.concatenate([A[i][sign*d]for d in menu])
            scores=sat(X,Y)
            k,l=np.unravel_index(scores.argmax(),scores.shape)
            ok=np.argwhere(scores>=-2e-10)
            assert scores.shape==(8,8)
            assert len(ok)==(0 if i==199 else 52 if sign<0 else 61)
            for m,n in ok:pay(np.vstack([tilts,X[m],Y[n]]))
            name=('shared'if i==199 else'independent')+('_opposite'if sign<0 else'_same')
            left=X[k];right=Y[l]
            block=sorted({199,i})
            arms[name]=dict(attempted=int(scores.size),compatible=len(ok),left=left.tolist(),right=right.tolist(),
                        max_pair_SAT=float(scores.max()),removed=block,
                        left_chords=rays(np.vstack([tilts,left])),right_chords=rays(np.vstack([tilts,right])),
                        pair_chords=rays(np.vstack([tilts,left,right]))if len(ok)else None)
            remaining=H[[v for v in full if v not in block]]
            if len(ok):poses[name]=np.vstack([remaining,left,right])
            elif sign<0:
                poses['single_positive']=np.vstack([remaining,left])
                poses['single_negative']=np.vstack([remaining,right])
    return dict(angles=menu,site_counts=samples,phases_checked=offsets,arms=arms),poses
def run():
    assert np.array_equal(T,np.arange(174,294))and len(A)==174
    assert np.max(abs(abs(q[T,2])-np.pi/4))<1e-10
    proof,sw=cert()
    ledger,poses=sample()
    print('proof',proof)
    print('menu',[(k,v['compatible'],v['max_pair_SAT'])for k,v in ledger['arms'].items()])
    out=dict(pins=pins,proof=proof,physical=ledger,audits={})
    for key,Z in dict(intact=H[full],rewired=sw,**poses).items():
        res=audit(root/key,Z+[B,B,0])
        out['audits'][key]=res
        print(key,res['n'],res['upright'],res['v20']['side'])
    f=root/'receipt.json'
    f.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(sha(f),'cpu',process_time()-tick)
if __name__=='__main__':run()

