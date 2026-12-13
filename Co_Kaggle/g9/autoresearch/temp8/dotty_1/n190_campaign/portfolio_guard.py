"""Deduplicated hypothetical backup outcomes and n190 inventory checks."""
from argparse import ArgumentParser
import json, math
from pathlib import Path
from autoresearch.common.score_official import load_sides,file_hash
from ..n318_campaign.projection import SIDES
from ..n318_campaign.shortlist import combine, offers
from ..n318_campaign.donor_bearing_screen import credit

def main():
    a=ArgumentParser(description=__doc__);a.add_argument("sides",type=Path);z=a.parse_args()
    assert file_hash(z.sides)==SIDES
    base=load_sides(z.sides)
    seed={190:13.992,115:10.992,58:7.980,92:9.980}
    d={n:offers(base,n,L) for n,L in seed.items()}
    leave1={n:combine(base,[v for j,v in d.items() if n!=j]) for n in d}
    sensitivity={}
    for drop in (115,58,92):
        fixed=[v for j,v in d.items() if j not in (190,drop)]
        def score(L):return combine(base,[*fixed,offers(base,190,L)])['after_worst_grid']
        lo=13.962837446159188;hi=seed[190]
        at_lo=score(lo)
        if at_lo<22.04:
            for _ in range(42):
                m=(lo+hi)/2
                if score(m)<22.04:lo=m
                else:hi=m
            threshold=lo
        else:threshold=None
        sensitivity[drop]=dict(optimistic_reference_floor_score=at_lo,max_n190_width_below_goal_after_single_grid=threshold)
    inv=[]
    for L in (13.99995,13.992):
        h=L/14;need=190-13*L;ideal=credit(math.pi/4,h);upright=credit(0,h)
        for T in (47,48,50,60,70):
            cash=(190-T)*upright;limit=T*ideal+cash
            def k(a):
                low=credit(math.radians(a),h)
                return min(T+1,max(0,math.ceil((need-T*low-cash)/(ideal-low))))
            inv.append(dict(L=L,tilted=T,possible_by_angle_alone=limit>=need,all45_margin=limit-need,
                            at_least_above_30=k(30),at_least_above_35=k(35)))
    print(json.dumps(dict(scope="Projection only. No offered packing/descendants have been verified.",
                     baseline_side_receipt_sha256=SIDES,active_campaign_seeds=seed,
                     all_four=combine(base,list(d.values())),leave_one_family_out=leave1,
                     shared_n90={n:o[90] for n,o in d.items() if 90 in o},
                     stronger_n190_sensitivity=sensitivity,angle_inventory=inv),indent=2))
if __name__=="__main__":main()
