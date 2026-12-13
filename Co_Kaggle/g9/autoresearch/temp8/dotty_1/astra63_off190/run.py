"""190: off-angle mandatory receiver ownership. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
import math
def locate(p):return Path(__file__).resolve().parent.parent/str(p).removeprefix("dotty_1/") if str(p).startswith("dotty_1/") else Path(p)
def sha(p):return hashlib.sha256(locate(p).read_bytes()).hexdigest()
pins={'dotty_1/astra63_skeleton190/weights.json':'500074d075ac6a70edf1e3832bab5857281336dc0b3719fc86fd19e5f7072ba2',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
def sat(H,P):
    i,j=np.indices((len(H),len(P)))
    return sat_pairs(H,P,i.ravel(),j.ravel()).reshape(len(H),len(P))

markers=np.array([(i,j)for i in range(-68,69,2)for j in range(-68,69,2)]+[(i,j)for i in range(-69,70,2)for j in range(-69,70,2)],dtype=np.int64)
w=np.array(json.loads(locate('dotty_1/astra63_skeleton190/weights.json').read_text()))
end=np.cumsum(w[630:][::-1])[::-1]
A,B=np.sort(abs(markers),axis=1).T
W0=np.where(B%2,end[B//2],w[(B//2)*(B//2+1)//2+A//2])
assert W0.sum()==1898044843
CEN=np.array([46,46])
H=markers-CEN
Z=H@np.array([[3,-1],[1,3]])
inside=abs(Z).max(1)**2<250
cost=int(W0[inside].sum())
price=10_000_003
budget=int(W0.sum())-189*price-cost
assert cost==7547272 and budget==497004
rare=(W0>budget)&~inside
OFF=math.atan(1/3)
menu=np.array([0,math.atan(.75),-math.atan(.75),math.pi/4])
R=np.array([[0,-1],[1,0]])
dirs=np.array([[3,1],[1,-3],[-1,3],[-3,-1]])
def mk(d,pts,ang):
    T=np.array([[math.cos(ang),-math.sin(ang)],[math.sin(ang),math.cos(ang)]])
    axes=T*np.sign(d@T)
    return np.r_[pts+axes@np.array([.4975,.4995]),ang]
def weights(Z):
    out=[]
    for x,y,ang in Z:
        T=np.array([[math.cos(ang),-math.sin(ang)],[math.sin(ang),math.cos(ang)]])
        dist=abs((markers/10-[x,y])@T).max(1)
        out.append((int(W0[dist<.5-1e-8].sum()),np.min(abs(dist-.5))))
    return out
def pat():
    tmp=[]
    for i in range(4):
        U=np.linalg.matrix_power(R,i)
        A=np.array([mk([3,1],(CEN+np.array([4,4]))/10,g)for g in menu])
        B=np.array([mk([3,1],(CEN+np.array([6,-2]))/10,g)for g in menu])
        for Y in [A,B]:Y[:,:2]=(Y[:,:2]-CEN/10)@U.T+CEN/10
        tmp.extend([A,B])
    return np.array(tmp)
from ..astra63_skeleton190.cover import check as verify_cover
from itertools import product,combinations
def incidence(nominal=False):
    # Nominal inward bases, scaled by sqrt(d2). h is the under-rounded
    # coefficient of the two axes in the ideal center, micro-units.
    K=1_000_000
    axes=[(1,0),(4,3),(4,-3),(1,1)]
    C=[];M=[];E2=[];lower=[]
    for i,point in enumerate(MATS):
        normal=np.linalg.matrix_power(R,i//2)@[3,1]
        assert (point-CEN)@normal==16
        for c,d in axes:
            V=np.array([[c,d],[-d,c]],dtype=np.int64)
            V*=np.sign(V@normal)[:,None]
            l2=c*c+d*d
            # For every signed axis, min normal projection >= 1/sqrt(10).
            assert (V@normal>0).all() and ((V@normal)**2>=l2).all()
            # Hit the closed [0,.96]^2 rectangle in local coordinates.
            T=(markers-point)@V.T
            clear=25*T**2<=2304*l2
            if nominal and l2==2:
                clear |= (T==14)&((V@normal)[None,:]>=4)
            own=(T.min(1)>=0)&clear.all(1)
            lower.append(max(0,int(W0[own].sum())-price))
            h=math.isqrt(K*K//(4*l2))
            C.append(point*(K//10)+h*V.sum(0));M.append(V);E2.append(h)
    C=np.array(C);M=np.array(M);E2=np.array(E2)
    fail=np.zeros((32,32),bool)
    for i,j in combinations(range(32),2):
        N=np.vstack([M[i],M[j]])
        l2=(N**2).sum(1)
        support=abs(N@M[i].T).sum(1)*E2[i]+abs(N@M[j].T).sum(1)*E2[j]
        margin=np.array([math.isqrt(112000**2*int(v))+1 for v in l2])
        bad=(abs(N@(C[i]-C[j]))+margin<support).all()
        fail[i,j]=fail[j,i]=bad
    return np.array(lower).reshape(8,4),fail.reshape(8,4,8,4)
def exact_slides(tax):
    # Units of 1/(10 sqrt(10)): endpoint t = a+b sqrt(10).
    def key(ab):
        a,b=ab
        return int(a)*10**6+(1 if b>=0 else -1)*math.isqrt(10*int(b)**2*10**12)
    out=[]
    for i in range(4):
        n=np.linalg.matrix_power(R,i)@[3,1]
        m=R@n
        d=H@n;t=H@m
        elig=(d>=16)&(d<=47)
        events={(0,-10),(0,10)}|{(int(s),k)for s in t[elig]for k in (-5,5)}
        events=sorted(events,key=key)
        ks=np.array([key(e)for e in events])
        assert np.diff(ks).min()>100_000  # error of ordering key <1
        L=events.index((0,-10));U=events.index((0,10))
        beginning=t*10**6+key((0,-5));end=t*10**6+key((0,5))
        stats=[]
        for j in range(L,U):
            mask=elig&(beginning<=ks[j])&(ks[j+1]<=end)
            cost2=int(W0[mask].sum())
            debit=int(tax[~mask[positions]].sum())
            stats.append((cost2+debit,cost2,debit,j))
        best,raw,levy,j=min(stats)
        assert best>budget+price
        out.append(dict(face=i,cells=U-L,raw_min=min(s[1] for s in stats),
                charged_min=best,raw=raw,tax=levy,excess=best-budget-price,
                event_bounds=events[j:j+2]))
    return out
P=pat()
MATS=np.array([(np.linalg.matrix_power(R,i)@np.array(k)+CEN)for i in range(4)for k in [(4,4),(6,-2)]])
positions=np.array([np.flatnonzero((markers==k).all(1))[0]for k in MATS])
E=W0[positions]
load=np.array([weights(Y)for Y in P])[:,:,0].astype(int)
def ranking(costs,F):
  D=np.indices((5,)*8,dtype=np.int8).reshape(8,-1)
  valid=np.ones(D.shape[1],bool)
  for i,j in combinations(range(8),2):
    lookup=np.zeros((5,5),bool)
    lookup[:4,:4]=F[i,:,j,:]
    valid&=~lookup[D[i],D[j]]
  D=D[:,valid]
  total=np.r_[costs.T,E[None,:]][D,np.arange(8)[:,None]].sum(0)
  counts=(D<4).sum(0)
  mandatory=((D<4)&(E[:,None]>budget)).sum(0)
  return total,D
P0=P.reshape(-1,3)
g=sat(P0,P0).reshape(8,4,8,4)
def plant(C):
    a=(C-1)/2
    P=[[(i+j)*math.sqrt(.5),(i-j)*math.sqrt(.5),np.pi/4]for i in range(-3,4)for j in range(-3,4)]
    P+=[[(a-i)*hx,(a-j)*hy,0] for hx in [-1,1]for hy in [-1,1]
            for i in range(7-(hx==1))for j in range(7-(hy==1))if i+j<=7]
    P=np.asarray(P)
    assert len(P)==177
    return P
def occupy(P,points):
    x=points[:,None,:]/10-P[None,:,:2]
    c=np.cos(P[:,2]);s=np.sin(P[:,2])
    return np.maximum(abs(x[:,:,0]*c+x[:,:,1]*s),abs(x[:,:,0]*s-x[:,:,1]*c))<.5-1e-8
C=13.991994
W=13.992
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
def supporting():
    prior=verify_cover(w)
    assert prior['total']==int(W0.sum()) and prior['minimum']==price
    assert (inside.sum(),(W0>budget).sum(),rare.sum())==(45,1264,1256)
    shell,F=incidence()
    raw,_=incidence(True)
    assert (raw>=shell).all()
    bounded=np.minimum(shell.min(1),E)
    exact=np.minimum(raw.min(1),E)
    assert bounded.sum()==2437135 and exact.sum()==2662537
    req=(E>budget)
    tax,D=ranking(shell,F)
    assert len(tax)==8927
    assert int(((D<4)&req[:,None]).sum(0).max())==4
    # Propagate mandatory two-sided pivots without using neighbor costs.
    for i in [0,6]:
        assert set(zip(*np.where(~F[i,:,i+1,:])))=={(0,1),(0,3)}
    assert F[1,1,6,0] and F[1,3,6,0]
    extra=[int((190-k)*price+k*(cost+bounded.sum())-W0.sum())for k in range(1,5)]
    assert min(extra)>0
    return dict(marker_floor=price,total=prior['total'],anchor_cost=cost,allowed=budget,
                mandatory=1264,mandatory_unowned=1256,targets=MATS.tolist(),weights=E.tolist(),
                guarded_tax=shell.tolist(),nominal_tax=raw.tolist(),per_marker_guarded=bounded.tolist(),
                per_marker_nominal=exact.tolist(),guarded_cost=int(bounded.sum()),
                nominal_cost=int(exact.sum()),necessary_owner_patterns=len(tax),
                pattern_counts=np.bincount((D<4).sum(0)).tolist(),max_mandatory_hits=4,
                excess_for_1_to_4_separate_corners=extra,
                slide_budget=price+budget,slides=exact_slides(exact))
def receipt(path,Y,bank):
    clash=(sat(Y,bank)<-1.e-9).any(0)
    X=np.vstack([Y,bank[~clash]])
    claimed=occupy(X,MATS)
    assert claimed.sum(1).max()<=1
    i,j=np.triu_indices(len(Y),1)
    return dict(lost=np.flatnonzero(clash).tolist(),incoming=Y.tolist(),
                local_min_sat=float(sat_pairs(Y,Y,i,j).min()) if len(i)else None,
                local_costs=[a for a,b in weights(Y)],mand=int((claimed.any(1)&(E>budget)).sum()),
                ownership=claimed.any(1).astype(int).tolist(),n=len(X),
                audit=audit(path,X+[C/2,C/2,0]))
def lift(ang,O):
    # Seek the lightest same-bearing off-class tile in full contact
    # with the fourth face while taking both markers on that face.
    n=np.array([math.cos(ang+3*math.pi/2),math.sin(ang+3*math.pi/2)])
    m=R@n
    radial=H@n/10;t=H@m/10
    ok=(radial>.5)&(radial<1.5)
    cuts=np.unique(np.r_[-1,1,t[ok]+.5,t[ok]-.5]);cuts=cuts[(cuts>=-1)&(cuts<=1)]
    found=[]
    for l,r in zip(cuts,cuts[1:]):
        if r-l<1e-8:continue
        s=(l+r)/2
        hit=ok&(abs(t-s)<.5)
        debit=int(W0[hit].sum())
        if hit[positions[6:]].all() and debit<=budget+price:
            found.append((debit,s,l,r))
    debit,s,l,r=min(found)
    assert debit==10218298
    B=np.r_[CEN/10+n+s*m,ang]
    Y=np.vstack([O,B,P[0,0],P[1,1],P[2,0]])
    assert (occupy(Y,MATS).any(1)==(E>budget)).all()
    observed=weights(Y)
    assert min(b for a,b in observed)>.00049
    excess=sum(a for a,b in observed)+(190-len(Y))*price-int(W0.sum())
    assert excess==2567057
    return Y,dict(face=3,event=[l,r],t=s,second_cost=debit,remaining=budget+price-debit,excess=excess)
def try_arm(ang,name,bank):
    O=np.array([[4.6,4.6,ang]])
    Y=np.vstack([O,P0])
    assert np.min(sat(O,P0))>0.
    assert np.array_equal(occupy(P0,MATS),np.repeat(np.eye(8,dtype=bool),4,axis=1))
    assert np.array_equal(occupy(O,markers)[:,0],inside)
    clash=(sat(Y,bank)<-1e-8)
    hit=occupy(bank,MATS)
    total,D=ranking(load-price,g<-1e-8)
    assert len(total)==6029 and total.min()==2662537
    words=[]
    for i,d in enumerate(D.T):
        active=np.r_[0,np.flatnonzero(d<4)*4+1+d[d<4]]
        removed=clash[active].any(0)
        markers_hit=(d<4)|hit[:,~removed].any(1)
        n=len(bank)-int(removed.sum())+len(active)
        k=int((markers_hit&(E>budget)).sum())
        words.append((k,int(markers_hit.sum()),n,-int(total[i]),i))
    cases={}
    for label,key in [('coverage',lambda z:z),('count',lambda z:(z[2],z[0],z[1],z[3]))]:
        k,h,n,tax,i=max(words,key=key)
        d=D[:,i]
        active=np.r_[0,np.flatnonzero(d<4)*4+1+d[d<4]]
        row=receipt(root/name/label,Y[active],bank)
        assert k==row['mand'] and h==sum(row['ownership']) and n==row['n']
        cases[label]=dict(**row,choices=d.tolist())
    assert cases['coverage']['mand']==4 and cases['coverage']['n']==167
    pair,stats=lift(ang,O)
    rec=receipt(root/name/'paired',pair,bank)
    assert rec['mand']==5 and rec['n']==166
    print(name,'coverage/count/paired',cases['coverage']['n'],cases['count']['n'],rec['n'],stats)
    return dict(patterns=len(total),min_tax=int(total.min()),**cases,paired=dict(**stats,**rec))
def run():
    bank=plant(C)
    report=dict(pins=pins,proof=supporting(),planted=audit(root/'planted',bank+[C/2,C/2,0]))
    assert np.array_equal(np.sign(E-budget),[1,1,1,-1,-1,-1,1,1])
    assert load.min()>=price
    report['pivot']=try_arm(OFF,'pivot',bank)
    report['decoy']=try_arm(math.pi/10,'decoy',bank)
    f=root/'receipt.json'
    f.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(sha(f),'cpu',process_time()-tick)
if __name__=='__main__':run()

