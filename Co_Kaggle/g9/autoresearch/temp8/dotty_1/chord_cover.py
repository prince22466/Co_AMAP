"""Find how many near-frozen tiles must move to clear overloaded axis cuts.

For each cut, sum the lengths of its intersections with all retained
tile interiors. A square box of side L has at most L on any such cut.
When centers may move by epsilon in Euclidean norm and folded bearing
by epsilon radians, an old-centered, old-bearing square of side
(1 - 2*epsilon)/(cos(epsilon)+sin(epsilon)) remains inside the tile.
Use these insets for a movement-tolerant necessary test. A guarded
numerical cut cover is not a packing or a sufficient condition.

From g9: python -m autoresearch.temp8.dotty_1.chord_cover submissions/submission_13.csv chord_cover.json
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from autoresearch.common.geometry import groups,bounds,side

GUARD=2e-7
FILES={
 "Astra_30":("ultra_transfer/n30_growth/n30.json",5.995),
 "Astra_56":("ultra_56/carry/best56_critical.csv",7.99975),
 "Astra_72":("ultra_exchange/junction/best.csv",8.99975),
 "Astra_138":("ultra_benchmark/benchmark_witness.csv",11.99)
}
DIR=Path(__file__).parent

def probe(p,L,eps=0.):
    n=len(p)
    scale=(1-2*eps)/(math.cos(eps)+math.sin(eps))
    t=abs((p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)
    c,s=np.cos(t),np.sin(t)
    h=(c+s)*scale/2
    m=(c-s)*scale/2
    matrix=[];positions=[]
    for ax in (0,1):
        a=p[:,ax]
        e=(a+np.array([-h,-m,m,h])).ravel()
        # A non-axis profile is continuous at each event. For axis squares,
        # evaluate the two one-sided limits numerically, not the shared edge.
        e=np.unique(np.r_[e-1e-10,e+1e-10])
        d=abs(e[:,None]-a)
        chord=np.where(s<1e-13,(d<h)*scale,
                       np.clip((h-d)/np.maximum(c*s,1e-30),0.,scale/c))
        chord=np.maximum(0.,chord-1e-10)
        keep=chord.sum(axis=1)-L>GUARD
        matrix.append(chord[keep])
        positions.extend((ax,float(v)) for v in e[keep])
    H=np.concatenate(matrix)
    if not len(H):return dict(cuts=0,greedy_disjoint_lower=0,minimum_movable=0)
    rhs=H.sum(axis=1)-L-GUARD
    result=milp(np.ones(n),integrality=np.ones(n),bounds=Bounds(0,1),
                constraints=LinearConstraint(H,rhs,np.inf),options=dict(time_limit=3.))
    M=(H>0)
    indices=np.argsort(M.sum(axis=1),kind="stable")
    used=np.zeros(n,bool);disjoint=[]
    for i in indices:
        if np.any(used&M[i]):continue
        used|=M[i];disjoint.append(int(i))
    rem=np.flatnonzero(result.x>.5) if result.x is not None else []
    if len(rem):
        assert np.all(H[:,rem].sum(axis=1)>=rhs-2e-6)
    return dict(cuts=len(H),greedy_disjoint_lower=len(disjoint),
                disjoint_cut_tiles=[np.flatnonzero(M[i]).tolist() for i in disjoint],
                peak_overload=float(rhs.max()+GUARD),
                minimum_movable=len(rem) if result.success else None,
                example_movable_tiles=np.asarray(rem).tolist(),solver_status=result.status,
                max_cut=dict(axis=positions[rhs.argmax()][0],position=positions[rhs.argmax()][1],
                             tiles=np.flatnonzero(M[rhs.argmax()]).tolist()))

def load(p):
    if p.suffix==".json":
        v=json.loads(p.read_bytes())
        return np.asarray(min((r for r in v["records"] if r["side"] is not None),
                              key=lambda r:r["side"])["rows"],float)
    return np.asarray(next(groups(p))[1],float)

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("baseline",type=Path);arg.add_argument("out",type=Path)
    a=arg.parse_args()
    base=dict(groups(a.baseline))
    grid=np.array([(i+.5,j+.5,0.) for i in range(8) for j in range(8)])
    control=probe(grid,7.99)
    assert control["minimum_movable"]==control["greedy_disjoint_lower"]==8
    for n in (28,29,55,132):
        p=np.asarray(base[n],float)
        assert not probe(p,side(bounds(p))+GUARD)["cuts"],n
    data={}
    for name,(file,L) in FILES.items():
        p=load(DIR/file)
        data[name]={"n":len(p),"target":L,"witness_side":side(bounds(p)),
                    "checks":{str(e):probe(p,L,e) for e in (0.,.00005,.0002,.001)},
                    "witness_sha256":hashlib.sha256(p.astype("<f8").tobytes()).hexdigest()}
    d=dict(baseline_sha256=hashlib.sha256(a.baseline.read_bytes()).hexdigest(),guard=GUARD,
           positive_control_8x8_grid=control,archive_positive_count=4,
           result="necessary only; no repack attempted",checks=data)
    a.out.write_text(json.dumps(d,indent=2)+"\n")
    for k,v in data.items():print(k,[(e,d['cuts'],d['greedy_disjoint_lower'],d['minimum_movable']) for e,d in v['checks'].items()])
if __name__=="__main__":
    main()
