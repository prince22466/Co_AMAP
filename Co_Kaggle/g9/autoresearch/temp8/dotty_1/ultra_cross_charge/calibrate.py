"""Cross-strip transplant: exact phase-count controls and physical bridge witnesses."""
import argparse,bisect,itertools,json,math,hashlib
from pathlib import Path
import numpy as np
from ..ultra_318.strike import validate,V20
from ..ultra_58_crossweave.receipt import audit as v20_audit

def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def phases(m):
    # Unit side = 4 in this integer certificate; m is allowed to scale.
    return (tuple(4*i for i in list(range(m))+list(range(m+2,2*m+2))),
            (4*m,4*(m+1)),
            tuple(4*i+2 for i in list(range(m-1))+list(range(m+2,2*m+1))))

def kept1(G,q,K,crop=False):
    if crop:return bisect.bisect_right(G,q+4*K-4)-bisect.bisect_left(G,q)
    return bisect.bisect_right(G,q-4)+len(G)-bisect.bisect_left(G,q+4)

def score(x,y):
    a,b,c=x;A,B,C=y
    return a*A+b*B+b*C+c*B

def pareto(S):
    return sorted(x for x in S if not any(x!=y and all(a<=b for a,b in zip(x,y)) for y in S))

def count_rules(m):
    P=phases(m);K=2*m+1;k=2*m
    S={tuple(kept1(g,q,K) for g in P) for q in range(4*K+1)}
    C={tuple(kept1(g,q,K,True) for g in P) for q in range(5)}
    SF=pareto(S);CF=pareto(C)
    assert SF==[(k-1,2,k-3),(k,1,k-2)]
    assert CF==[(k-2,2,k-2),(k-1,2,k-3)]
    p=max(score(x,y) for x,y in itertools.product(SF,repeat=2))
    q=max(score(x,y) for x,y in itertools.product(CF,repeat=2))
    assert p==K*K-4 and q==K*K-8
    return dict(m=m,straight_front=SF,crop_front=CF,straight_count=p,crop_count=q,joined=K*K)

def combine(x,y):
    return {(a,b) for a,b in itertools.product(x,y)}

def donor(m):
    A,B,C=phases(m)
    return combine(A,A)|combine(B,B)|combine(B,C)|combine(C,B)

def strip(P,a,b):
    # Discard every square with positive interior intersection with either band.
    out={(x-4*(x>=a+4),y-4*(y>=b+4)) for x,y in P
         if (x+4<=a or x>=a+4) and (y+4<=b or y>=b+4)}
    return out

def exact_axis(P,L):
    assert all(0<=x<=L-4 and 0<=y<=L-4 for x,y in P)
    sr=sorted(P)
    for i,(x,y) in enumerate(sr):
        for u,v in sr[i+1:]:
            if u>=x+4:break
            assert abs(v-y)>=4
    return np.array([[(x+2)/4,(y+2)/4,0.] for x,y in sr])

def tile_sources(m):
    K=2*m+1;D=donor(m)
    assert len(D)==(K+1)**2-8
    cut=strip(D,4*m+2,4*m+2);assert len(cut)==4*m*m
    A={(4*m,4*j) for j in range(K)}
    B={(4*j,4*m) for j in range(K)}
    J=A&B
    assert len(J)==1 and not (cut & (A|B))
    W=cut|A|B;assert len(W)==K*K
    direct=strip(D,4*m,4*m)
    crop={(a,b) for a,b in D if a<=4*K-4 and b<=4*K-4}
    p=count_rules(m);assert len(direct)==p['straight_count'] and len(crop)==p['crop_count']
    data={'donor':(D,K+1),'frozen_cross':(cut,K),'best_straight':(direct,K),'best_crop':(crop,K),'joint_retile':(W,K)}
    info=dict(**p,donor_count=len(D),frozen_cross=len(cut),removed_union=len(D)-len(cut),
              stand_alone_bridges=[len(A),len(B)],shared_junction=len(J),joint_bridges=len(A|B))
    return data,info

def control(P,width,out):
    out.mkdir(exist_ok=True,parents=True)
    Q=P.copy();Q[:,:2]=Q[:,:2]*(1+2.5e-7)+2.e-6
    L=float(width*(1+2.5e-7)+4.e-6)
    d=validate(out,Q,len(Q),L)
    P0=out/d['file'];return dict(file=d['file'],bound=L,sha=sha(P0),**v20_audit(P0,L))

def narrow(m,w):
    a=[i+.5 for i in range(m)]+[i+m+w+.5 for i in range(m)]
    L=2*m+w
    P=[(x,y,0.) for x,y in itertools.product(a,repeat=2)]
    if w>=1/math.sqrt(2):P.append((L/2,L/2,math.pi/4))
    return np.array(P),L

def needed_releases(protected,baseline_disk_capacity,goal):
    return max(0,(goal-protected-baseline_disk_capacity+7)//8)

def main():
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('folder',type=Path);d=arg.parse_args().folder
    assert sha('autoresearch/common/official_v20.ipynb')==V20
    scale=[count_rules(m) for m in range(2,257)]
    q=dict(v20=V20,scale=scale,cases={},narrow={})
    for m in (2,6,9):
        S,info=tile_sources(m)
        R={}
        for name,(P,L) in S.items():
            w=control(exact_axis(P,4*L),L,d/'physical'/str(m)/name)
            R[name]=w
        q['cases'][m]=dict(**info,physical=R)
        print(m,{x:y['n'] for x,y in R.items()},'side matched:',R['joint_retile']['side'],flush=True)
    for w in (.7,.9):
        P,L=narrow(3,w)
        info=control(P,L,d/'narrow'/str(w))
        q['narrow'][w]=dict(m=3,width=w,cross_cells=len(P)-36,**info)
        print('narrow',w,len(P),info['side'],flush=True)
    P,L=narrow(3,.9);q['distinct_joint_claims']={}
    for name,dx,dy,a in [('vertical',.025,0.,math.atan2(3,4)),('horizontal',0.,.025,math.pi/4)]:
        T=P.copy();T[-1]=(L/2+dx,L/2+dy,a)
        q['distinct_joint_claims'][name]=control(T,L,d/'distinct_joint_claims'/name)
    q['distinct_joint_claims']['raw_center_distance_squared_rational']='1/800'
    (d/'calibration.json').write_text(json.dumps(q,indent=2)+'\n')

if __name__=='__main__':main()
