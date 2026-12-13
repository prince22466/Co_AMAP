"""Screen one baseline core plus axis-aligned unit-square strips."""
import argparse
import json
import math
from decimal import Decimal
from pathlib import Path
from autoresearch.common.geometry import SIZES, bounds, grid_side, groups, save_candidates

# Keep precision losses much smaller than the clearance introduced during placement.
PAD = 1e-8
PITCH = Decimal("1.0000000001")

def screen(layouts):
    measured = {n: bounds([tuple(map(float, r)) for r in rows]) for n, rows in layouts.items()}
    sides = {n: max(b[2] - b[0], b[3] - b[1]) for n, b in measured.items()}
    best = {}
    for core, (x0, y0, x1, y1) in measured.items():
        w, h = x1 - x0 + 2 * PAD, y1 - y0 + 2 * PAD
        minimum = max(w, h)
        if minimum > 32:
            continue
        limits = {float(i) for i in range(math.ceil(minimum), 33)}
        limits |= {w + i for i in range(33) if minimum <= w + i <= 32}
        limits |= {h + i for i in range(33) if minimum <= h + i <= 32}
        covered = core
        for L in sorted(limits):
            u = math.floor(L + 1e-12)
            rx = max(0, math.floor(L - w + 1e-12))
            ty = max(0, math.floor(L - h + 1e-12))
            capacity = min(1000, core + u * (rx + ty) - rx * ty)
            # Later L for this core cannot improve a size already covered.
            for n in range(covered + 1, capacity + 1):
                prev = min(sides.get(n, grid_side(n)), grid_side(n))
                if L < prev - 1e-7 and (n not in best or L < best[n]["bound"]):
                    best[n] = dict(n=n, core=core, bound=L, estimated_gain=(prev - L) / math.sqrt(n),
                                   w=w, h=h, rx=rx, ty=ty, u=u)
            covered = max(covered, capacity)
    return best

def build(o, layout):
    # Shift the core into the lower-left and expand center differences by a tiny
    # scale factor to preserve near-touching edges after numeric conversion.
    points = [tuple(map(float, x)) for x in layout]
    cx = sum(x for x,_,_ in points) / len(points)
    cy = sum(y for _,y,_ in points) / len(points)
    points = [(x + (x-cx)*1e-11, y + (y-cy)*1e-11, a) for x,y,a in points]
    l,b,_,_ = bounds(points)
    rows = [(repr(x-l+PAD/4), repr(y-b+PAD/4), repr(a)) for x,y,a in points]
    n, w,h,rx,ty,u = (o[k] for k in ("n","w","h","rx","ty","u"))
    L = Decimal(repr(o["bound"]))
    half = Decimal("0.5")
    rows.extend((str(L-rx+i+half),str(j+half),"0") for i in range(rx) for j in range(u))
    rows.extend((str(i+half),str(L-ty+j+half),"0") for i in range(u-rx) for j in range(ty))
    # Top rows end before the right strip begins, or at its left boundary.
    return [(str(Decimal(x)*PITCH),str(Decimal(y)*PITCH),a) for x,y,a in rows[:n]]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("--out",type=Path,required=True)
    arg = p.parse_args()
    ls = dict(groups(arg.baseline))
    best = screen(ls)
    arg.out.mkdir(parents=True,exist_ok=True)
    offers = sorted(best.values(), key=lambda o: -o["estimated_gain"])
    (arg.out/"screen.json").write_text(json.dumps({"screen_only":True,"offers":offers,
        "estimated_gain_sum":math.fsum(o["estimated_gain"] for o in offers)},indent=2)+"\n")
    save_candidates(arg.out/"offers.csv",{o["n"]:build(o,ls[o["core"]]) for o in offers})
    print(len(offers), math.fsum(o["estimated_gain"] for o in offers))
    for o in offers[:15]: print(o)
if __name__ == "__main__":
    main()
