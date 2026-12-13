"""Exact all-angles matched control and guarded caller-supplied correspondence."""
from fractions import Fraction as F
from collections import Counter
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from .exchange import S,BASE,V20
from .transfer import stencil,correspondence
from ..ultra_318.strike import verts,intra,validate
from ..ultra_58_crossweave.receipt import audit as v20_audit
from autoresearch.common.geometry import groups
HALF=F(1,2)
Y=[HALF+i for i in range(4)]
def hit(A,B):return abs(A[0]-B[0])<1 and abs(A[1]-B[1])<1
def disjoint(A,B):return not any(hit(a,b) for a,b in itertools.product(A,B))
def exact_poses(s,posts,alpha):
    X=sorted({x+b for x in Y for b in (0,alpha) if HALF<=x+b<=F(7,2)})
    return [(P,tuple((x+u,y+v) for u,v in P)) for P in S[s] for x,y in itertools.product(X,Y)
            if all(x+u<=F(7,2) and y+v<=F(7,2) for u,v in P)
            and disjoint([(x+u,y+v) for u,v in P],posts)]
def gaps(Z):
    out=[]
    for y in Y:
        prev=F(0);C=[]
        for x in sorted(x for x,v in Z if v==y)+[F(9,2)]:
            if x-HALF>prev:C.append(x-HALF-prev)
            prev=x+HALF
        out.append(C)
    return out
def canon(P):
    x=min(x for x,y in P);y=min(y for x,y in P);return tuple(sorted((a-x,b-y) for a,b in P))
def connected(Z):
    left=set(Z);active=[left.pop()]
    while active:
        a,b=active.pop()
        for u,v in [(a+1,b),(a-1,b),(a,b+1),(a,b-1)]:
            if (u,v) in left:left.remove((u,v));active.append((u,v))
    return not left

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('d',type=Path);o=p.parse_args();d=o.d
    def sha(v):return hashlib.sha256(Path(v).read_bytes()).hexdigest()
    assert sha('submission_13.csv')==BASE and sha('autoresearch/common/official_v20.ipynb')==V20
    S0=json.loads((d/'screen.json').read_text())
    assert S0['counts']==dict(footprints=4147,old_pose_pair_feasible=9835,old_can_add_an_upright=9759,
      old_plus_one_upright_closed=76,both_recut_gain=30)
    R=[]
    for alpha in (F(1,100),F(1,6),F(1,2),F(5,6),F(99,100)):
        h,a,b,p,q,e=stencil(alpha)
        C=[(x,y) for A,x in exact_poses('L4',h,alpha) for B,y in exact_poses('U5',h,alpha) if disjoint(x,y)]
        assert len(C)==1 and set(C[0][0])==set(a) and set(C[0][1])==set(b)
        for Q,n in ((h+a+b,14),(h+p+q,15)):
            assert len(Q)==n and all(HALF<=v<=F(7,2) for w in Q for v in w)
            assert all(not hit(x,y) for x,y in itertools.combinations(Q,2))
        L=gaps(h+a+b);N=gaps(h+p+q)
        assert sorted(sum(L,[]))==sorted([alpha,1-alpha]*2)
        assert sorted(sum(N,[]))==sorted([alpha,1-alpha])
        assert all(connected(x) for x in (a,b,p,q)) and canon(p) in S['L5'] and canon(q) in S['V5']
        R.append(dict(alpha=str(alpha),old_registrations=len(C),
          old_row_voids=[[str(x) for x in z] for z in L],new_row_voids=[[str(x) for x in z] for z in N]))
    h,a,b,p,q,e=stencil(HALF)
    fix=h+e;z=1+3.e-7;eps=4.e-6;L=6+2*eps
    origin=(3-2*z+eps,)*2
    def rows(Z):
        return np.array([(float(x)*z+origin[0],float(y)*z+origin[1],0.) for x,y in Z])
    receipts={};paths={}
    for key,Z in (('unchanged',fix+a+b),('recut',fix+p+q)):
        U=rows(Z);assert intra(U)>2.e-8
        dd=d/'controls'/key;dd.mkdir(exist_ok=True,parents=True)
        M=validate(dd,U,len(U),L)
        f=dd/M['file'];paths[key]=f
        receipts[key]=dict(file=str(f.relative_to(d)),**v20_audit(f,L))
    old=list(groups(paths['unchanged']))[0][1]
    recut=list(groups(paths['recut']))[0][1]
    moved=correspondence(old,origin=origin,alpha=HALF,spacing=z,clearance=1.e-8)
    assert moved and len(moved['removal_ids'])==9 and len(moved['protected_ids'])==25 and moved['prospective_count']==35
    assert list(old)[:25]==list(recut)[:25] # exact same posts+collar coordinates and bearings
    expected=[old[j] for j in range(len(old)) if j not in moved['removal_ids']]
    expected.extend(tuple(repr(float(t)) for t in s) for s in moved['added'])
    assert sorted(tuple(r) for r in expected)==sorted(tuple(r) for r in recut)
    assert correspondence(old,origin=(origin[0]+.001,origin[1]),alpha=HALF,spacing=z) is None
    D=dict(screen_sha=sha(d/'screen.json'),post_and_collar_preserved=25,checks=R,physical=receipts,
           correspondence=moved)
    (d/'audit.json').write_text(json.dumps(D,indent=2)+'\n')
    print('one unique old pose each alpha',len(R),'physical',
        [(k,x['n'],x['side']) for k,x in receipts.items()],
        'same protected rows',25,'new guarded margin',moved['sat_gap'],flush=True)
if __name__=='__main__':main()
