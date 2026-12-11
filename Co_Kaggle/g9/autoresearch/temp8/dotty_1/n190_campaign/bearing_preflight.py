"""Candidate-favorable necessary angle-only credits for the n190 checkpoint."""
from argparse import ArgumentParser
import math,json
from pathlib import Path
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import file_hash
from ..n318_campaign.projection import PIN
from ..n318_campaign.donor_bearing_screen import credit

def main():
    a=ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);z=a.parse_args()
    assert file_hash(z.baseline)==PIN
    n=190
    out=[]
    for m,p in groups(z.baseline):
        if m>183:break
        if m<174:continue
        for L in (13.99995,13.992):
            h=L/14
            required=n-13*L
            existing=math.fsum(credit(float(t),h) for x,y,t in p)
            typical=credit(0.,h);ideal=credit(math.pi/4,h)
            out.append(dict(n=m,L=L,required=required,existing_upper=existing,
                            margin_all_upright=existing+(n-m)*typical-required,
                            margin_all_ideal=existing+(n-m)*ideal-required))
    print(json.dumps(dict(baseline_sha256=PIN,scope="Conservative necessary bound for fixed bearings with arbitrary centers. Positive margin is not feasibility.",results=out),indent=2))
if __name__=='__main__':main()
