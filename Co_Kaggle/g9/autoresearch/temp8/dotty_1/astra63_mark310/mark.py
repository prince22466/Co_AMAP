"""Directed-interval marker pressure for arbitrary subsets of the S13 n308 tilt register."""
import csv, hashlib, json
from pathlib import Path
from itertools import product
from ..astra63_recoverbound298.verifier import I, K, cs, pt, rat, H

SRC=next(p for p in (Path("submissions/submission_13.csv"),Path("submission_13.csv")) if p.exists())
PIN="ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616"
assert hashlib.sha256(SRC.read_bytes()).hexdigest()==PIN
with SRC.open() as f:
    rows=[tuple(rat(r[k]) for k in ("x","y","angle")) for r in csv.DictReader(f) if r["n"]=="308"]
assert len(rows)==308
def center(k):
    lo=[q[k]-H(q[2]) for q in rows];hi=[q[k]+H(q[2]) for q in rows]
    return (I(min(t.l for t in lo),min(t.h for t in lo))+
            I(max(t.l for t in hi),max(t.h for t in hi)))/2
cx,cy=center(0),center(1)
guard=pt(".0013")
spin=pt(".00025")
U=[]; A=[]
for i,(x,y,a) in enumerate(rows):
    if abs(a).h<pt(".000001").l:
        A.append(i)
        continue
    assert abs(a).l>pt(".001").h
    X=x-cx+9+I(-guard.h,guard.h)
    Y=y-cy+9+I(-guard.h,guard.h)
    c,s=cs(a+I(-spin.h,spin.h))
    U.append((i,X,Y,c,s))
assert len(U)==112 and len(A)==196

def debit(W,pitch,margin,sx,sy):
    w,p,e,fx,fy=map(pt,(W,pitch,margin,sx,sy))
    assert (p*(1+e)).h<K
    assert (w/2-8*p+max((abs(fx),abs(fy)),key=lambda t:t.h)).h<p.l
    assert (8*p+max((abs(fx),abs(fy)),key=lambda t:t.h)).h<(w/2).l
    by={};M={}
    for i,X,Y,c,s in U:
        coords=[]
        for a,b in product(range(-8,9),repeat=2):
            x=9+fx+p*a;y=9+fy+p*b
            dx=x-X;dy=y-Y
            # This fast rejection can only remove an uncertified candidate.
            if max(abs(dx).l,abs(dy).l)>pt(".72").h:continue
            u,v=abs(dx*c+dy*s),abs(-dx*s+dy*c)
            g=K//2-max(u.h,v.h)
            if g<=0:continue
            assert (a,b) not in M
            M[a,b]=i
            coords.append([a,b,g])
        by[i]=coords
    return dict(width=W,pitch=pitch,outside_axis_bearing=margin,phase=[sx,sy],
                markers=len(M),slots={i:v for i,v in by.items() if v},
                all_held_plus_near_axes_cap=112+289-len(M),
                upper_after_deleting_any_subset_and_only_adding_near_axes=112+289-len(M)+sum(max(0,len(v)-1)for v in by.values()),
                multiply_charged=[i for i,v in by.items()if len(v)>1])

def main():
    report=[]
    for args in [("17.9999",".999998",".000001","0","0"),
         ("17.9844",".9998",".00015","-.0055","-.004"),
         ("17.965",".9995",".0004","-.012","-.012"),
         ("17.925",".999",".0008","-.027","-.027")]:
        report.append(debit(*args))
    assert report[0]["markers"]==92
    assert report[0]["upper_after_deleting_any_subset_and_only_adding_near_axes"]==309
    print(json.dumps(dict(source=308,S13=PIN,mark_grid=[17,17],held_xy=".0013",held_radians=".00025",charts=report),indent=2))
if __name__=="__main__":main()
