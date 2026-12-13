"""Reproduce the exact S13 n55 control, n58 bearing screen, and conditional goal margin."""
from argparse import ArgumentParser
import math,json
from pathlib import Path
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import load_sides,file_hash
from ..n318_campaign.projection import PIN,SIDES
from ..n318_campaign.shortlist import combine, offers
from ..n318_campaign.donor_bearing_screen import credit
from ..target318.seam_growth import four_paths
def main():
    a=ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("sides",type=Path);z=a.parse_args()
    assert file_hash(z.baseline)==PIN and file_hash(z.sides)==SIDES
    base=load_sides(z.sides)
    donor=next(r for n,r in groups(z.baseline) if n==55)
    check=four_paths(donor);assert all(r["side"] is not None for r in check.values())
    inv=[]
    for L in (7.99995,7.98):
        h=L/8;needed=58-7*L;ideal=credit(math.pi/4,h);upright=credit(0,h)
        c=math.fsum(credit(float(t),h) for x,y,t in donor)
        inv.append(dict(L=L,required=needed,ideal_credit=ideal,minimum_non_axis=math.ceil((needed-58*upright)/(ideal-upright)),frozen_n55_credit=c,
                        remaining_all_axis_margin=c+3*upright-needed,remaining_all_45_margin=c+3*ideal-needed))
    paths=[]
    lo92=9.873258
    for A in (7.98,7.97,7.96,7.951759):
        q=offers(base,58,A)
        def model(L):return combine(base,[q,offers(base,92,L)])
        low,high=lo92,9.98
        atlo=model(low)['after_worst_grid']
        if atlo<22.04:
            for _ in range(40):
                mid=(low+high)*.5
                if model(mid)['after_worst_grid']<22.04:low=mid
                else:high=mid
            goal92=low
        else:goal92=None
        paths.append(dict(n58_side=A,only_n58=combine(base,[q]),plus_n92_at_9_98=model(9.98),
                          max_n92_side_for_goal_with_worst_grid_in_search_interval=goal92))
    print(json.dumps(dict(baseline_sha256=PIN,baseline_side_receipt_sha256=SIDES,
                          four_route_n55=check,angle_inventory=inv,
                          conditional_frame_sensitivity=paths),indent=2))
if __name__=="__main__":main()
