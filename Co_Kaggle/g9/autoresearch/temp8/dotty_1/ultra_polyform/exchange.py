"""Finite exact continuous-translation polyform exchange in a protected pocket."""
from collections import defaultdict, Counter
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from ..ultra_318.strike import verts,intra,validate,V20
from ..ultra_58_crossweave.receipt import audit as v20_audit
from ..ultra_58_crop.crop import BASE

K=4
AREA=16
NEW_TARGET=15 # including the identical five protected posts
POSTS=(((2,3),),((4,3),),((4,1),),((2,3),(4,3)),((2,3),(6,3)),((2,1),(4,1)),((2,1),(6,1)),((2,3),(4,3),(6,3)),((2,1),(4,1),(6,1))) # doubled center coordinates of representative half-step anchors
C=tuple(itertools.product(range(1,8),(1,3,5,7)))
idx={p:i for i,p in enumerate(C)};F=(1<<len(C))-1
def mask(Q):return sum(1<<idx[p] for p in Q)
def neigh(p,q):return abs(p[0]-q[0])<2 and abs(p[1]-q[1])<2
halo={p:mask(q for q in C if neigh(p,q)) for p in C}
def bad(Q):
    n=0
    for p in Q:n|=halo[p]
    return n

TETS={
  'L4':((0,0),(0,1),(0,2),(1,0)),
  'T4':((0,0),(1,0),(2,0),(1,1)),
  'S4':((0,0),(1,0),(1,1),(2,1))}
PENTS={
  'L5':((0,0),(0,1),(0,2),(0,3),(1,0)),
  'T5':((0,0),(1,0),(2,0),(1,1),(1,2)),
  'U5':((0,0),(1,0),(2,0),(0,1),(2,1)),
  'V5':((0,0),(0,1),(0,2),(1,0),(2,0)),
  'W5':((0,0),(1,0),(1,1),(2,1),(2,2)),
  'Z5':((0,0),(1,0),(1,1),(1,2),(2,2)),
  'N5':((0,0),(0,1),(0,2),(1,2),(1,3)),
  'F5':((1,0),(2,0),(0,1),(1,1),(1,2)),
  'P5':((0,0),(0,1),(0,2),(1,0),(1,1)),
  'X5':((1,0),(0,1),(1,1),(2,1),(1,2)),
  'Y5':((0,0),(0,1),(0,2),(0,3),(1,1))}
def shape(Z):
    sx=min(x for x,y in Z);sy=min(y for x,y in Z)
    return tuple(sorted((x-sx,y-sy) for x,y in Z))
def rots(P):
    S=set()
    for b in (-1,1):
        for j in range(4):
            Z=[(x,b*y) for x,y in P]
            for i in range(j):Z=[(-y,x) for x,y in Z]
            S.add(shape(Z))
    return sorted(S)
S={n:rots(Q) for D in (TETS,PENTS) for n,Q in D.items()}
def poses(P):
    R=[]
    for orient in P:
        x=max(i for i,j in orient);y=max(j for i,j in orient)
        for a,b in itertools.product(range(1,8-2*x),range(1,8-2*y,2)):
            Z=tuple((a+2*i,b+2*j) for i,j in orient)
            R.append((mask(Z),bad(Z),Z,orient))
    return R
POSE={n:poses(Q) for n,Q in S.items()}
EMBED={(a,b):any(shape(Z) in S[a] for Z in itertools.combinations(PENTS[b],4)) for a in TETS for b in PENTS}

def canon(z):return min(rots(z))
def generic(n):
    z={((0,0),)}
    for k in range(1,n):
        z={canon(set(P)|{(x+u,y+v)}) for P in z for x,y in P
           for u,v in ((1,0),(-1,0),(0,1),(0,-1)) if (x+u,y+v) not in P}
    return sorted(z)
def convex_grid(P):
    return len(P)==(1+max(x for x,y in P))*(1+max(y for x,y in P))
assert len(generic(4))==5 and len(generic(5))==12 and len(generic(6))==35
# Complete upper palette for a nonconvex pentomino in this dock.
assert {canon(Q) for Q in PENTS.values()}=={Q for Q in generic(5) if not convex_grid(Q)}
FAM={n:[(f'{n}.{i}',P,poses(rots(P))) for i,P in enumerate(generic(n)) if not convex_grid(P)]
     for n in (4,5,6)}


def pairs(A,B,avail):
    for p in A:
        for q in B:
            if not (p[0] & q[1]):
                yield p,q,(avail & ~(p[1]|q[1]))

def serial(P):
    return {'centers2':P[2],'quarterturn_form':P[3]}
def candidate(B,note,counters):
    h=bad(B);available=F&~h
    AT={u:[p for p in Q if (p[0]&h)==0] for u,Q in POSE.items()}
    active=[u for u in PENTS if AT[u]]
    if not active:return []
    joint=None;results=[]
    def joint_recut():
        for g,k in ((5,5),(6,4)):
            LL=[(a,p,z) for a,p,U in FAM[g] for z in U if not z[0]&h]
            RR=[(a,p,z) for a,p,U in FAM[k] for z in U if not z[0]&h]
            for a,p,z in LL:
                for b,q,w in RR:
                    if not z[0]&w[1]:return a,b,z,w
        return None
    for a in TETS:
        AA=AT[a]
        if not AA:continue
        for b in active:
            C=list(pairs(AA,AT[b],available))
            if not C:continue
            counters['old_pose_pair_feasible']+=1
            if any(r for p,q,r in C):
                counters['old_can_add_an_upright']+=1;continue
            counters['old_plus_one_upright_closed']+=1
            forms=Counter((p[3],q[3]) for p,q,r in C)
            if max(forms.values())>1:
                counters['old_all_angle_not_certified_compact']+=1;continue
            # One integral vertex per orientation tuple proves each
            # nonempty branch polytope is a point, i.e. every old pose
            # is this finite list even before an entrant is considered.
            keys={q[0] for p,q,_ in C}
            BS=[q for q in AT[b] if q[0] in keys]
            one=False
            for c in active:
                if EMBED[a,c]:continue
                if any(True for _ in pairs(AT[c],AT[b],available)):
                    counters['recut_if_B_moves']+=1
                for P,Q,_ in pairs(AT[c],BS,available):
                    # B remains physically registered at the same old pose.
                    x,y=next((x,y) for x,y,r in C if y[0]==Q[0])
                    counters['topology_recut_gain']+=1
                    results.append(dict(posts2=B,matched_a=a,right_b=b,replacement_a=c,
                                old_pairs=[(serial(p),serial(q)) for p,q,r in C],
                                old_matched=(serial(x),serial(y)),
                                replacement_b=b,new_pair=(serial(P),serial(Q)),template=note,
                                mechanism='one_recut_B_same_pose'))
                    one=True;break
                if one:break
            if one:continue
            if joint is None:joint=joint_recut() or ()
            if joint:
                aa,bb,P,Q=joint
                counters['both_recut_gain']+=1
                x,y,_=C[0]
                results.append(dict(posts2=B,matched_a=a,right_b=b,replacement_a=aa,replacement_b=bb,
                  mechanism='both_recut',old_pairs=[(serial(p),serial(q)) for p,q,r in C],
                  old_matched=(serial(x),serial(y)),new_pair=(serial(P),serial(Q)),template=note))
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('d',type=Path);o=p.parse_args();d=o.d
    def sha(v):return hashlib.sha256(Path(v).read_bytes()).hexdigest()
    assert sha('submission_13.csv')==BASE and sha('autoresearch/common/official_v20.ipynb')==V20
    counts=Counter();hits=[]
    # One half-step post and four other posts on ordinary cells.
    # This leaves exact area 11 for the two replacement modules; the
    # positive gate demands 10 true units, no more than one wasted area.
    for cell in POSTS:
        G=[p for p in C if p[0]%2 and not any(neigh(p,g) for g in cell)]
        for O in itertools.combinations(G,5-len(cell)):
            counts['footprints']+=1
            for result in candidate(cell+O,cell,counts):
                hits.append(result)
                if len(hits)<=8:
                    print('gain',result['matched_a'],result['right_b'],result['replacement_a'],
                      result['replacement_b'],'posts',result['posts2'],'old forms',len(result['old_pairs']),flush=True)
    s=dict(counts=dict(counts),planned_headroom=AREA-5,
           threshold=NEW_TARGET,passing_controls=hits,baseline=BASE,notebook=V20)
    (d/'screen.json').write_text(json.dumps(s,indent=2)+'\n')
    print(dict(counts),flush=True)

if __name__=='__main__':main()
