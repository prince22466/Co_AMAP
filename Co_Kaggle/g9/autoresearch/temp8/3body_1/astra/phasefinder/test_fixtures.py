"""Retired physical controls only, no target layouts or search."""
import csv,hashlib,json,math,sys
from pathlib import Path
from phasefinder import phase_intervals,summarize,unit_square
def load(path,digest,n,side):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    with open(path) as f:
        rows=[r for r in csv.DictReader(f) if int(r["n"])==n]
    arr={int(r["square_id"]):(float(r["x"]),float(r["y"]),float(r["angle"])) for r in rows}
    assert sorted(arr)==list(range(n))
    polys={i:unit_square(x,y,math.cos(a),math.sin(a)) for i,(x,y,a) in arr.items()}
    offsets=[(side-min(p[k] for q in polys.values() for p in q)-max(p[k] for q in polys.values() for p in q))/2 for k in (0,1)]
    return {i:[(x+offsets[0],y+offsets[1]) for x,y in q] for i,q in polys.items()},[i for i,(_,_,a) in arr.items() if abs(a)>1e-6]

def both(base,side,lines,expect):
    p=[summarize(phase_intervals(base,side,flip),lines) for flip in (False,True)]
    assert [q["minimum"] for q in p]==[expect,expect],p
    return dict(zip(["horizontal","vertical"],p))

a,grain=load(sys.argv[1],"ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616",291,17.585)
g=[a[i] for i in grain];assert len(g)==50
q=math.sqrt(.5);mid=17.585/2
two=[unit_square(mid+r,mid+r,q,q) for r in [-.36,.36]]
hosts=[a[i] for i in a if i not in grain and i not in {30,65,137,138,147,282,290}];assert len(hosts)==234
b,grain=load(sys.argv[2],"8363c907025b3871f43af2b1226952de93c3c2a35b28a91f702edba7ee7c45e4",273,16.98)
r=[b[i] for i in grain]; assert len(r)==121
nine=[unit_square(i+.49,j+.49,math.cos(-.3),math.sin(-.3)) for i,j in [(2,6),(3,5),(4,4),(4,12),(6,14),(10,2),(12,4),(12,12),(14,10)]]
receipt={"n292_panels":both(g,17.585,17,241),"n292_pair":both(g+two,17.585,17,238),
         "n292_pair_plus_upright_hosts":both(g+two+hosts,17.585,17,2),
         "n282_grain":both(r,16.98,16,152),"n282_grain_plus_nine":both(r+nine,16.98,16,134)}
print(json.dumps(receipt,sort_keys=True,indent=2))
