"""Screen pairs of baseline packings as side-by-side cores with grid infill."""
import argparse
import json
import math
from pathlib import Path
from autoresearch.common.geometry import bounds, grid_side, groups, save_candidates

PAD = 1e-8
PITCH = 1 + 1e-10

def moved(rows, rotate=False):
    points = [tuple(map(float, r)) for r in rows]
    if rotate:
        points = [(-y, x, a + math.pi / 2) for x,y,a in points]
    l,b,_,_ = bounds(points)
    return [(x-l, y-b, a) for x,y,a in points]

def screen(common):
    dims = {}
    seeds = []
    for n, rows in common.items():
        l,b,r,t = bounds([tuple(map(float, z)) for z in rows])
        w,h = r-l,t-b
        dims[n] = max(w,h)
        # A core taller than 32 cannot improve any grid fallback.
        if min(w,h) < 31 and max(w,h) < 32:
            seeds.append((w+PAD,h+PAD,n,False))
            if abs(w-h)>1e-10:
                seeds.append((h+PAD,w+PAD,n,True))
    seeds.sort()
    scores = [0]+[min(grid_side(n),dims.get(n,math.inf)) for n in range(1,1001)]
    best = {}
    for i, (wa,ha,na,ra) in enumerate(seeds):
        for j in range(i,len(seeds)):
            wb,hb,nb,rb = seeds[j]
            width = wa+wb
            if width >= 32:
                break
            if na+nb >= 1000:
                continue
            high,low = max(ha,hb),min(ha,hb)
            first = max(width,high)
            limits = {float(k) for k in range(math.ceil(first),33)}
            for v in (width,high,low):
                for k in range(max(0,math.ceil(first-v)),math.floor(32-v)+1):
                    limits.add(v+k)
            covered = na+nb-1
            for L in sorted(limits):
                right = max(0,math.floor(L-width+1e-12))
                top = max(0,math.floor(L-high+1e-12))
                mid = max(0,math.floor(L-top-low+1e-12))
                mid_width = math.floor(wa if ha <= hb else L-right-wa)
                nx = math.floor(L)
                capacity = min(1000,na+nb+right*nx+top*(nx-right)+mid*mid_width)
                for n in range(covered+1,capacity+1):
                    if L < scores[n]-1e-7 and (n not in best or L < best[n]["bound"]):
                        best[n] = dict(n=n, a=na,b=nb,ra=ra,rb=rb,bound=L,right=right,
                            top=top,mid=mid,mid_width=mid_width,nx=nx,wa=wa,ha=ha,hb=hb,
                            estimated_gain=(scores[n]-L)/math.sqrt(n))
                covered = max(capacity,covered)
                if covered == 1000:
                    break
    return best

def build(o, ls):
    n,a,b,L,wa,ha,hb,right,top,mid,mid_width,nx = (o[k] for k in
        ('n','a','b','bound','wa','ha','hb','right','top','mid','mid_width','nx'))
    first = moved(ls[a],o["ra"])
    second = [(x+wa,y,ang) for x,y,ang in moved(ls[b],o["rb"])]
    rows = first+second
    for i in range(right):
        rows.extend((L-right+i+0.5,j+0.5,0.) for j in range(nx))
    for i in range(nx-right):
        rows.extend((i+0.5,L-top+j+0.5,0.) for j in range(top))
    left = 0 if ha <= hb else wa
    for i in range(mid_width):
        rows.extend((left+i+0.5,L-top-mid+j+0.5,0.) for j in range(mid))
    if len(rows) < n:
        raise ValueError(f'not enough squares for {n}')
    return [(repr(x*PITCH),repr(y*PITCH),repr(ang)) for x,y,ang in rows[:n]]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    ls = dict(groups(args.baseline))
    offers = sorted(screen(ls).values(),key=lambda o:-o["estimated_gain"])
    (args.out/"pair_screen.json").write_text(json.dumps({"screen_only":True,"offers":offers,
        "estimated_gain_sum":math.fsum(o["estimated_gain"] for o in offers)},indent=2)+"\n")
    save_candidates(args.out/"pair_offers.csv",{o["n"]:build(o,ls) for o in offers})
    print(len(offers), math.fsum(o["estimated_gain"] for o in offers))
    for o in offers[:15]:print(o)
if __name__ == '__main__':
    main()
