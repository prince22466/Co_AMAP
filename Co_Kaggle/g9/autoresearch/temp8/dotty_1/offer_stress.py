"""Sensitivity of hypothetical integer-frame gains to lost offers."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from autoresearch.common.geometry import bounds, grid_side, groups, side
from .frontier_budget import lift

PIN = "ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616"
LOCAL = 22.077132078057012
GOAL = 22.04

def project(base,seeds):
    per_seed=[lift(base,n,L) for n,L in seeds]
    per_target={n:max(g.get(n,0.) for g in per_seed)
                for n in set().union(*per_seed)}
    score=LOCAL-math.fsum(per_target.values())
    worst=max(per_target,key=per_target.get,default=None)
    loss=per_target.get(worst,0.)
    return dict(projected_score=score,improved_targets=len(per_target),
        largest_lost_target=worst,largest_loss=loss,after_worst_target_loss=score+loss,
        after_seed_target_loss={n:score+per_target.get(n,0.) for n,_ in seeds},
        after_seed_family_loss={n:LOCAL-math.fsum(
            max((g.get(k,0.) for j,g in enumerate(per_seed) if j!=i),default=0.)
            for k in per_target) for i,(n,_) in enumerate(seeds)})

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    p=parser.parse_args().baseline
    sha=hashlib.sha256(p.read_bytes()).hexdigest()
    if sha!=PIN:
        raise ValueError("expected exact S13 bytes")
    baseline={n:grid_side(n) for n in range(1,1001)}
    for n,r in groups(p):
        baseline[n]=min(baseline[n],side(bounds([tuple(map(float,x)) for x in r])))
    scenarios=[[(318,17.9847)],[(75,8.9620)],[(58,7.98),(75,8.98),(94,9.98)]]
    print(json.dumps({"input_sha256":sha,"hypothetical_only":True,
        "scenarios":[{"seeds":s,**project(baseline,s)} for s in scenarios],
        "example_solo_routes_with_one_target_slack": [
        {"seed":[n,L],**project(baseline,[(n,L)])}
        for n,L in ((318,17.9844),(75,8.9573))]},indent=2))

if __name__=="__main__":
    main()
