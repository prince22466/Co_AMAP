"""A short internal phase-cancelled grain pair: exact obstruction and controls."""
from fractions import Fraction as F
from collections import Counter
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from ..ultra_coincidence.seam import hull
from ..ultra_318.strike import verts,intra,validate,V20
from ..ultra_58_crossweave.receipt import audit
from ..ultra_58_crop.crop import BASE

A=F(4,5),F(3,5);B=F(21,29),F(20,29)
Q=(A,B)
H=4
lo=F(21,20);hi=F(29,20);dlo=F(37,25);dhi=F(38,25)
ty=F(1,25);tau=F(1,50)
DIGIT=F(1,2)

def proj(c,s,a,b):return abs(c)*a+abs(s)*b
def peak(c,s,vertex):
    a,b=((1-s)/2,(1-c)/2) if vertex else ((1-c)/2,(1-s)/2)
    return proj(c,s,a,b),proj(s,c,a,b)
def cover(c,s,t):
    # A horizontal strip of sections of common halfwidth r passes
    # every unit square point with |y-center_y|<=t inside both rotated
    # normal-pair halfspaces, independently of true off-center drift.
    return min((DIGIT-s*t)/c,(DIGIT-c*t)/s)
def inside(q,p,C,strict):
    c,s=q;x,y=(u-v for u,v in zip(p,C))
    z=max(abs(c*x+s*y),abs(-s*x+c*y))
    return z<DIGIT if strict else z<=DIGIT

def ownphase(P,q,s):
    return sum(inside(q,(s[0]+x,s[1]+y),P,True)
               for x,y in itertools.product(range(-3,6),repeat=2))
def analytic():
    # Peak-two domains centered at phase center+(1/2,0) or (0,1/2).
    # Rectangle half-supports vary by pair type and orientation, but
    # one separating coordinate ≥ .46 throughout the offset box.
    peak_half=max(q for x in Q for j in (0,1) for q in peak(*x,j))
    phase_gap=min(DIGIT-(dhi-F(3,2)),DIGIT-ty)
    assert 2*peak_half<phase_gap
    centerA=(F(0),F(0));test=(DIGIT,F(0))
    central=tuple(ownphase(P,q,test) for P,q in zip((centerA,(F(3,2),F(0))),Q))
    aligned=tuple(ownphase(P,q,test) for P,q in zip((centerA,(F(2),F(0))),Q))
    assert central==(2,1) and aligned==(2,2)
    # This same chosen phase works throughout the stated perturbation:
    # B's nearest marker is inside B by the inscribed 1/2 disk.
    assert (dhi-F(3,2))**2+ty**2<DIGIT**2
    rA=cover(*A,tau);rB=cover(*B,tau+ty)
    gaps=(hi-rA,dhi-rA-rB,F(4)-lo-dlo-rB)
    assert max(gaps)<1
    # The two grains stay strictly nonoverlapping for all poses in the
    # slab since the fixed world x support separation is positive.
    separate=dlo-(sum(A)+sum(B))/2
    assert separate>0
    large=F(21,50)
    rA2=cover(*A,large/2+tau);rB2=cover(*B,large/2+tau)
    gaps2=(hi-rA2,dhi-rA2-rB2,F(4)-lo-dlo-rB2)
    assert max(gaps2)<1
    # In the cross-type peak pair at a half-x displacement, centers
    # coincide horizontally mod 1 (up to ±.02), and vertically they
    # differ by .5−abs(dy). The two peak rectangles have inscribed
    # radii 1/10 and 4/29. Their disks overlap for |dy|=.30..=.50.
    peak_r=F(1,10)+F(4,29)
    assert (dhi-F(3,2))**2+F(1,5)**2<peak_r**2
    return dict(marker=dict(support_bound_exact=str(peak_half),separating_phase_exact=str(phase_gap),
        central_counts=central,aligned_counts=aligned,independent_deficit=2,nominal_joint_deficit=1),
        stripe=dict(radii=list(map(str,(rA,rB))),free_segment_upper=list(map(str,gaps)),
                    finite_square_gap=str(separate),width=4,height=H,cap_upright=4*(H-1),
                    cap_total=4*H-2,repeatable_debit_per_pair=2),
                stagger=dict(common_strike_max_dy=str(large),
                    midpoint_half_radii=list(map(str,(rA2,rB2))),
                    midpoint_gaps=list(map(str,gaps2)),
                    simultaneous_peak_abs_dy=['3/10','1/2'],
                    peak_inscribed_radii_sum=str(peak_r),all_staggers_up_to_half_closed=True))

def poly(q,P):
    c,s=q;x,y=P
    z=[(x+(i*c-j*s)/2,y+(i*s+j*c)/2) for i,j in itertools.product((-1,1),repeat=2)]
    return hull((u+F(a,2),v+F(b,2)) for (u,v),(a,b) in itertools.product(z,itertools.product((-1,1),repeat=2)))
def cut(p,Z):
    x,y=p
    return all((d[0]-c[0])*(y-c[1])-(d[1]-c[1])*(x-c[0])>0 for c,d in zip(Z,Z[1:]+Z[:1]))
def split_optimum(G):
    # In exact width 2 every interior-x upright is exclusive along
    # its y interval, since it is less than unit distance from either
    # x endpoint. If both endpoints collide with the single convex
    # Minkowski obstacle at the same center y, all interior x do too.
    # Otherwise slide horizontally to a free endpoint without
    # introducing any overlap with other uprights. Thus two endpoint
    # columns give an exact all-placement upper and matching witness.
    result=[]
    for q,P,offset in zip(Q,G,(0,2)):
        hx=sum(q)/2
        assert offset<=P[0]-hx and P[0]+hx<=offset+2
        C=poly(q,P)
        for x in (offset+F(1,2),offset+F(3,2)):
            Z=[]
            if min(a for a,b in C)<x<max(a for a,b in C):
                for (a,y),(b,z) in zip(C,C[1:]+C[:1]):
                    if a!=b and min(a,b)<=x<=max(a,b):
                        Z.append(y+(x-a)*(z-y)/(b-a))
            y=F(1,2)
            while y<=H-F(1,2):
                if Z and min(Z)<y<max(Z):y=max(Z)
                if y<=H-F(1,2):
                    result.append((x,y));y+=1
    return result

def axis_poses(G,key):
    bound=F(7,2)
    P=[poly(q,c) for q,c in zip(Q,G)]
    anchors=[]
    for j in (0,1):
        a={F(1,2),bound}
        for z in P:
            for v in z:
                a.update(v[j]+k for k in range(-4,5))
        a.update(F(1,2)+F(i,8) for i in range(25))
        a=(v for v in a if F(1,2)<=v<=bound)
        anchors.append(sorted(set(a)))
    Z=[(x,y) for x,y in itertools.product(*anchors)
       if (key=='joined' or x<=F(3,2) or x>=F(5,2)) and not any(cut((x,y),z) for z in P)]
    U=np.array(Z,float)
    m=len(U)
    E=cKDTree(U).query_pairs(1.0, p=np.inf, output_type='ndarray')
    E=E[np.all(abs(U[E[:,0]]-U[E[:,1]])<1-1.e-10,axis=1)]
    adj=[[] for i in range(m)]
    for i,j in E:adj[i].append(int(j));adj[j].append(int(i))
    D=np.array(list(map(len,adj)));best=[]
    r=np.random.default_rng(62529)
    for k in range(192):
        live=np.ones(m,dtype=bool);take=[]
        order=np.argsort(D+r.normal(0.,max(2.,float(np.mean(D))*(k%6+1)*.18),m))
        for i in order:
            if live[i]:
                take.append(int(i));live[i]=False;live[adj[i]]=False
        if len(take)>len(best):best=take
    found=[Z[i] for i in best]
    assert all(not any(cut(p,z) for z in P) for p in found)
    assert all(max(abs(u-x),abs(v-y))>=1 for (u,v),(x,y) in itertools.combinations(found,2))
    return found,m
def as_points(G,S):
    out=[(float(x)+1,float(y)+1,math.atan2(float(q[1]),float(q[0]))) for (x,y),q in zip(G,Q)]
    out.extend((float(x)+1,float(y)+1,0.) for x,y in S)
    out.extend((i+.5,j+.5,0.) for i,j in itertools.product(range(6),repeat=2) if i in (0,5) or j in (0,5))
    P=np.array(out,float);P[:,:2]=(P[:,:2]-3.)*(1+3.e-7)+3.000002
    return P
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('d',type=Path);args=p.parse_args();d=args.d
    def sha(v):return hashlib.sha256(Path(v).read_bytes()).hexdigest()
    assert sha('submission_13.csv')==BASE and sha('autoresearch/common/official_v20.ipynb')==V20
    C=analytic();R=[]
    Z=[
       (F(5,4),F(3,4),F(3,2),F(0)),
       (F(5,4),F(3,2),F(3,2),F(0)),
       (F(5,4),F(2),F(3,2),F(0)),
       (F(32,25),F(11,10),F(3,2),F(1,50)),
       (F(31,25),F(67,25),F(149,100),F(-1,50))]
    for b,(x,y,dx,dy) in enumerate(Z):
        G=((x,y),(x+dx,y+dy));P={}
        for key in ('split','joined'):
            if key=='split':S=split_optimum(G);m=None
            else:
                S,m=axis_poses(G,key);S=max((S,split_optimum(G)),key=len)
            n=len(S)+2;p=as_points(G,S);assert intra(p)>2.e-8 and n<=C['stripe']['cap_total']
            P[key]=dict(inner_count=n,atlas_size=m,split_crossings=sum(F(3,2)<x<F(5,2) for x,y in S),
                        axis=[list(map(str,z)) for z in S],centers=[list(map(str,u)) for u in G])
        R.append(P)
        print(b,{k:(a['inner_count'],a['split_crossings']) for k,a in P.items()},flush=True)
    from copy import deepcopy
    i=max(range(len(R)),key=lambda i:(R[i]['joined']['inner_count']-R[i]['split']['inner_count'],R[i]['joined']['inner_count'],R[i]['joined']['split_crossings']))
    W={}
    for k in ('split','joined','intact'):
        dd=d/'controls'/k;dd.mkdir(exist_ok=True,parents=True)
        a=R[i].get(k)
        G=[tuple(map(F,g)) for g in a['centers']] if a else []
        S=[tuple(map(F,g)) for g in a['axis']] if a else list(itertools.product([F(j)+F(1,2) for j in range(4)],repeat=2))
        u=as_points(G,S);t=validate(dd,u,len(u),6.000004)
        W[k]=dict(file=t['file'],**audit(dd/t['file'],6.000004))
    C.update(cases=R,one_matched_index=i,controls=W,baseline=BASE,notebook=V20)
    (d/'receipt.json').write_text(json.dumps(C,indent=2)+'\n')
    print(C['marker'],C['stripe'],{k:z['n'] for k,z in W.items()},flush=True)

if __name__=='__main__':main()
