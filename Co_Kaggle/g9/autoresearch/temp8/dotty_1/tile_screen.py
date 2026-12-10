"""Screen integer-scaled copies of seed packings, subdividing into unit squares."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from autoresearch.common.geometry import bounds, grid_side, groups, save_candidates

PAD = 2e-8
PITCH = 1.0 + 1e-10

def screen(layouts):
    sides = {}
    boxes = {}
    for n, rows in layouts.items():
        l,b,r,t = bounds([tuple(map(float, z)) for z in rows])
        boxes[n] = r-l,t-b
        sides[n] = max(r-l,t-b)
    best = {}
    for seed, (w,h) in boxes.items():
        for k in range(2, 1 + math.isqrt(1000 // seed)):
            capacity=k*k*seed
            if max(w,h)*k >= 32:
                continue
            # Core plus right and upper grid strips, without overlapping the strips.
            wk,hk = w*k + PAD,h*k + PAD
            minimum=max(wk,hk)
            limits={float(i) for i in range(math.ceil(minimum),33)}
            limits|={v+i for v in (wk,hk) for i in range(33) if minimum<=v+i<=32}
            covered=0
            for L in sorted(limits):
                u=math.floor(L+1e-12)
                rx=max(0,math.floor(L-wk+1e-12))
                ty=max(0,math.floor(L-hk+1e-12))
                M=min(1000,capacity+u*(rx+ty)-rx*ty)
                effective=L*PITCH
                for n in range(max(1,covered+1),M+1):
                    prev=min(sides.get(n,grid_side(n)),grid_side(n))
                    if effective < prev-1e-7 and (n not in best or effective<best[n]["bound"]):
                        best[n]=dict(n=n,seed=seed,k=k,raw=L,bound=effective,
                                     estimated_gain=(prev-effective)/math.sqrt(n),rx=rx,ty=ty,u=u)
                covered=max(covered,M)
    return best

def build(o, layout):
    n,k,L,rx,ty,u=(o[t] for t in ("n","k","raw","rx","ty","u"))
    pts=[tuple(map(float,r)) for r in layout]
    left,bottom,_,_=bounds(pts)
    out=[]
    for x,y,a in pts:
        c,s=math.cos(a),math.sin(a)
        for i in range(k):
            for j in range(k):
                dx,dy=i-(k-1)/2,j-(k-1)/2
                out.append((k*(x-left)+c*dx-s*dy+PAD/4,
                            k*(y-bottom)+s*dx+c*dy+PAD/4,a))
    out.extend((L-rx+i+0.5,j+0.5,0.) for i in range(rx) for j in range(u))
    out.extend((i+0.5,L-ty+j+0.5,0.) for i in range(u-rx) for j in range(ty))
    return [(repr(x*PITCH),repr(y*PITCH),repr(a)) for x,y,a in out[:n]]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("baseline",type=Path)
    p.add_argument("--out",type=Path,required=True)
    arg=p.parse_args()
    ls=dict(groups(arg.baseline))
    best=screen(ls)
    arg.out.mkdir(parents=True,exist_ok=True)
    offers=sorted(best.values(),key=lambda o:-o["estimated_gain"])
    (arg.out/"tile_screen.json").write_text(json.dumps({"screen_only":True,"offers":offers,
        "estimated_gain_sum":math.fsum(o["estimated_gain"] for o in offers)},indent=2)+"\n")
    save_candidates(arg.out/"tile_offers.csv",{o["n"]:build(o,ls[o["seed"]]) for o in offers})
    print(len(offers),math.fsum(o["estimated_gain"] for o in offers))
    for o in offers[:15]:print(o)
if __name__=="__main__":
    main()
