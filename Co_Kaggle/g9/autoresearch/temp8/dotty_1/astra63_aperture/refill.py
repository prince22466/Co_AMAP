"""Grow a mixed-angle refill only in the aperture left by 42 physical upright seats."""
import sys,json,hashlib,itertools
from pathlib import Path
import numpy as np
from .scan import bounds
from ..ultra_318.strike import verts,intra,joins,V20
from ..ultra_58_phasehub.core import audit_control
from .certificate import check

# All profiles retain 21+21 uprights. Only the first has an analytic upper.
def profiles():
    for q in itertools.combinations_with_replacement(range(8),7):
        p=q[::-1]
        if sum(p)!=21 or max(a+b for a,b in zip(p,q))>7:continue
        if p>=tuple(sum(x>j for x in p) for j in range(7)):
            yield tuple(x for x in p if x)
BASE=(6,5,4,3,2,1)
STEPS=(BASE,)+tuple(x for x in profiles() if x!=BASE)
assert len(STEPS)==50
ANGLES=((28,34,40,44),(4,9,13,18,23,29,34,39,43))
def axis(profile,W):
    assert sum(profile)==21
    A=np.array([(i+.5,j+.5,0.) for i,h in enumerate(profile) for j in range(h)])
    A[:,:2]+=1.e-6+A[:,:2]*1.e-7
    B=A.copy();B[:,:2]=W-B[:,:2]
    Q=np.r_[A,B]
    assert intra(Q)>2e-8
    return Q

def pool(profile,A,W,angles):
    # Finite construction only, drawing the two exposed support endpoints at each d.
    D=np.arange(-1399,1400)*.005
    T=np.deg2rad([t*sgn for t in angles for sgn in (-1,1)])
    D,T=np.meshgrid(D,T,indexing='ij')
    lo=bounds(D,T,W,profile)+5.e-6
    hi=2*W-bounds(-D,T,W,profile)-5.e-6
    Q=[]
    for S in (lo,hi):
        ok=lo<=hi
        Q.append(np.stack(((S+D)*.5,(S-D)*.5,T),axis=2)[ok])
    Q=joins(A,np.concatenate(Q))
    Q=Q[np.argsort(Q[:,0]-Q[:,1],kind='stable')]
    return Q

def fill(Q,limit=24):
    D=Q[:,0]-Q[:,1]
    c=np.cos(Q[:,2]);s=np.sin(Q[:,2]);u,v=Q[:,:2].T
    # Keep one representative for each new endpoint, then earliest and bearing alternatives.
    paths=[()];levels=[]
    for depth in range(20):
        pairs={}
        for p in paths:
            start=p[-1]+1 if p else 0
            end=min(len(D),np.searchsorted(D,(D[start-1] if p else -7)+2.01)+60)
            J=np.arange(start,end)
            for x in reversed(p):
                if not J.size or D[J[0]]-D[x]>2.0:break
                dx=u[J]-u[x];dy=v[J]-v[x];a,b=c[x],s[x]
                m=.5000002+.5*(abs(a*c[J]+b*s[J])+abs(a*s[J]-b*c[J]))
                ok=np.maximum.reduce([abs(dx*a+dy*b),abs(dx*b-dy*a),
                                      abs(dx*c[J]+dy*s[J]),abs(dx*s[J]-dy*c[J])])>m
                J=J[ok]
            if J.size:
                # Take immediate options, plus earliest eligible for each angle.
                for j in np.r_[J[:8],J[np.unique(Q[J,2],return_index=True)[1]]]:
                    pairs.setdefault(int(j),p+(int(j),))
        if not pairs:break
        order=sorted(pairs)
        leaders={}
        for j in order:
            leaders.setdefault(Q[j,2],j)
        queue=list(dict.fromkeys(order[:limit//2]+list(leaders.values())+order))
        paths=[pairs[j] for j in queue[:limit]]
        paths.sort(key=lambda p:D[p[-1]])
        levels.append([depth+1,len(pairs),float(D[paths[0][-1]])])
    best=max(paths,key=lambda p:len(set(Q[list(p),2])))
    return Q[list(best)],levels

def material(T,W):
    # Necessary optimistic one-direction credit at pitch .999997; same for y.
    a=abs(np.deg2rad(T));c=np.cos(a);s=np.sin(a);q=c+s
    return 1-(q-.999997)/(c*s)

def check_pose(P,W):
    U=verts(P);g=intra(P)
    assert U.min()>0 and U.max()<W and g>2e-8
    # Actual chords of the non-axis pieces; also compute occupancy of all 42 seats.
    h=.999997; probes=(W-6*h)/2+h*np.arange(7)
    out=[]
    for k in (0,1):
        a=abs(P[42:,2]);c=np.cos(a);s=np.sin(a);q=c+s
        chord=np.minimum(1/c,np.maximum(0,(q/2-abs(probes[:,None]-P[42:,k]))/(c*s)))
        axes=(abs(probes[:,None]-P[:42,k])<.5).sum(axis=1)
        total=axes+chord.sum(axis=1)
        assert np.all(total<W)
        out.append(dict(upright=axes.tolist(),total=total.tolist(),charged=float(chord.sum())))
    return dict(n=len(P),sat=g,axes=out,bearings=np.rad2deg(P[42:,2]).round(6).tolist())

def disk_bound(path,W):
    # Every square contains a disk of radius 1/2, in every bearing.
    # KD tree suggests a witness, never establishes an upper by itself.
    from scipy.spatial import cKDTree
    from decimal import Decimal
    from autoresearch.common.geometry import groups
    from math import isqrt
    [(n,d)]=list(groups(path)); scale=10**8
    Z=np.array([[int(Decimal(z)*scale) for z in row[:2]] for row in d],dtype=np.int64)
    assert np.min(Z)>0 and np.max(Z)<8*scale
    # Cover the candidate center square by exact integer subrectangles.
    w=int(Decimal(str(W))*scale)
    edges=(scale//2)+np.arange(513,dtype=np.int64)*(w-scale)//512
    c=(edges[1:]+edges[:-1])//2
    P=np.stack(np.meshgrid(c,c),axis=2).reshape(-1,2)
    K=cKDTree(Z).query(P,workers=1)[1]
    E=np.maximum(np.abs(P-Z[K])+((w-scale+1023)//1024+1)+1,0)
    # Includes half-bin rounding and the <1 unit truncation of each saved coordinate.
    D=int((E[:,0]**2+E[:,1]**2).max())
    r=isqrt(D)+1
    assert D<r*r and r<scale
    return dict(subrectangles=len(P),scale=scale,max_squared_distance_upper=D,
                all_rotations_euclidean_radius=(scale-r)/scale)

def run(out):
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    results=[]
    for W in (7.99995,7.980):
        for angles in ANGLES:
            best=(-1,None)
            rows=[]
            for profile in STEPS:
                A=axis(profile,W)
                Q=pool(profile,A,W,angles)
                X,levels=fill(Q)
                P=np.r_[A,X];data=check_pose(P,W)
                row=dict(profile=profile,offers=len(Q),levels=levels,**data)
                rows.append(row)
                if len(P)>=53: print(W,angles[0],profile,len(P),len(Q),flush=True)
                if len(P)>best[0]: best=(len(P),P)
                if profile==STEPS[0]:base=P
                if out is not None and len(P)>=54:
                    folder=out/f'{W:.5f}_{angles[0]}'/('seats_' + ''.join(map(str,profile)))
                    record=audit_control(folder,P,W)
                    row['receipt']=record
                    if len(P)==54:row['disk_guard']=disk_bound(folder/record['file'],W)
            R={'W':W,'best_count':best[0],'positive_degrees':angles,'rows':rows,
               'optimistic_credit_min_per_tilt':float(min(material(np.array(angles),W)))}
            if out is not None:
                for k,v in [('stairs',base),('best',best[1])]:
                    if k=='best' and (best[0]>=54 or np.array_equal(v,base)):continue
                    R[k]=audit_control(out/f'{W:.5f}_{angles[0]}'/k,v,W)
            results.append(R)
    report=dict(v20=V20,proof=check(),physical=results)
    if out is not None:(out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
if __name__=='__main__':run(Path(sys.argv[1]) if len(sys.argv)>1 else None)
