"""Interval certificate for the framed S6/S13 n273 grain at the n282 thresholds."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import mpmath as mp
from autoresearch.common.metric_v20 import evaluate_single_puzzle

iv = mp.iv
iv.dps = 60
q = iv.mpf
half = q(".5")

def interval_min(values):
    return q([min(z.a for z in values), min(z.b for z in values)])

def interval_max(values):
    return q([max(z.a for z in values), max(z.b for z in values)])

def significant(rows, L, px, py, trial):
    c = [(q(row["x"]),q(row["y"]),q(row["angle"]),int(row["square_id"])) for row in rows]
    g = [(x,y,iv.cos(a),iv.sin(a),ident,abs(iv.sin(2*a)) > q(".01")) for x,y,a,ident in c]
    axes = [(x,y,(abs(c)+abs(s))*half) for x,y,c,s,_,_ in g]
    offsets = [(q(L)-interval_min([p[i]-p[2] for p in axes])
                    -interval_max([p[i]+p[2] for p in axes]))*half for i in [0,1]]
    assert q(L)-16 < q(px) < 1 and q(L)-16 < q(py) < 1
    assert sum(bool(t[-1]) for t in g) == 121
    pins = {}
    homeowners = set()
    for x, y, c, s, ident, tilted in g:
        if not tilted:
            continue
        x += offsets[0]
        y += offsets[1]
        for i in range(16):
            dx = q(px)+i-x
            if abs(dx).a > q(".8"):
                continue
            for j in range(16):
                dy = q(py)+j-y
                if abs(dy).a > q(".8"):
                    continue
                depths = (half-abs(dx*c+dy*s), half-abs(-dx*s+dy*c))
                depth = min(z.a for z in depths)
                if depth > q(".03"):
                    assert (i,j) not in pins and ident not in homeowners
                    pins[i,j] = (ident, float(depth))
                    homeowners.add(ident)
    assert len(pins) == 104
    return {"side":L,"phase":[px,py],"n_trial":trial,"grain":121,
            "guarded_distinct_pins":len(pins),"minimum_depth_floor":int(min(d for _,d in pins.values())*10**10)/10**10,
            "only_upright_refill_cap":256-len(pins),
            "min_pin_releases_plus_nonaxis_exterior":trial-(121+256-len(pins)),
            "owners":[[i,j,ident] for (i,j),(ident,_) in sorted(pins.items())]}

out = []
sets = [
    (sys.argv[1],"8363c907025b3871f43af2b1226952de93c3c2a35b28a91f702edba7ee7c45e4",
     [("16.980","0.98515625","0.98890625",282),("16.990","0.9940625","0.9960416666666667",274)]),
    (sys.argv[2],"ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616",
     [("16.980","0.98421875","0.98703125",282)]),
]
for source,digest,scenarios in sets:
    assert hashlib.sha256(Path(source).read_bytes()).hexdigest() == digest
    with open(source) as infile:
        rows = [r for r in csv.DictReader(infile) if r["n"] == "273"]
    _,_,side,accepted = evaluate_single_puzzle(273, rows)
    assert accepted == "ok" and q(side) < q("16.980")
    out.append({"source_sha256":digest,"pinned_n273_side":side,
                "exactly_zero_bearings_in_archived_n273":sum(q(r["angle"]) == 0 for r in rows),
                "certificates":[significant(rows,*scenario) for scenario in scenarios]})
print(json.dumps(out,indent=2))
