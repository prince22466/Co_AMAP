"""Conservative necessary angle inventory for n115 candidate generation."""
import argparse,json,math
from pathlib import Path
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import file_hash
from ..n318_campaign.projection import PIN
from ..n318_campaign.donor_bearing_screen import credit
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);z=a.parse_args()
    assert file_hash(z.baseline)==PIN
    result=[]
    ds={n:p for n,p in groups(z.baseline) if 104<=n<=110}
    for L in (10.99995,10.992):
        h=L/11;need=115-10*L;ideal=credit(math.pi/4,h);upright=credit(0,h)
        checks=[]
        for T in (29,30,31,32,34,40,45,50):
            U=115-T;avail=T*ideal+U*upright
            def k(a):
                lo=credit(math.radians(a),h)
                return min(T+1,max(0,math.ceil((need-T*lo-U*upright)/(ideal-lo))))
            checks.append(dict(non_axis=T,credit_if_all_45=avail,over_required=avail-need,
               min_count_above_30=k(30),min_count_above_35=k(35),remaining_axis_double_strike_budget=max(0,math.floor(avail-need))))
        donors=[]
        for n,p in ds.items():
            total=math.fsum(credit(float(t),h) for x,y,t in p)
            donors.append(dict(donor=n,existing_credit=total,remaining_tiles=115-n,if_remaining_upright=total+(115-n)*upright-need,if_remaining_at_45=total+(115-n)*ideal-need))
        result.append(dict(width=L,needed=need,min_tilted=math.ceil((need-115*upright)/(ideal-upright)),tests=checks,donors=donors))
    print(json.dumps(dict(baseline_sha256=PIN,scope="Necessary candidate-favorable angle credits; no geometric feasibility.",result=result),indent=2))
if __name__=="__main__":main()
