"""Refine the n74 minimum-high-tilt cut theorem for a shallow bridge.

Let exactly 13 high-angle tiles and 61 shallow ones in side 8.98, where
shallow means w=cos(t)+sin(t) <= 1+sqrt(2(1-h)). Every shallow tile
contributes at least one unit of chord. The total slack S bounds the sum
of all shallow chord excesses above one. The earlier theorem requires
|F|>S across every disconnected high-angle component. If *every* shallow
straddler across that cut has a plateau section, its major section is
1/cos(t) >= 1, so its secondary section is at most its own excess.
The absolute net flow would then be <=S, contradiction. Thus at least
one shallow tile straddling the cut cuts BOTH tails. Its total chord is
2(w-h)/(w*w-1), so must be <=1+S. This enforces a positive lower bound
on w, not just any nonzero shallow angle. Necessary, not sufficient.
"""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import numpy as np
from .audit import theorem
from ...bearing_budget import CORNERS,polygon_length

def angle(w):
    return math.degrees(math.pi/4-math.acos(w/math.sqrt(2.)))

def calculate():
    known=theorem()
    L=Fraction(449,50);h=L/9+Fraction(1,1_000_000)
    k=8
    scale=10**30
    rt2_floor=Fraction(math.isqrt(2*scale*scale),scale)
    S=8*L-61-26*(rt2_floor-h)
    # theorem() proves the exact flow floor exceeds 17/1000.
    assert Fraction(17,1000)>S
    tf=known["shallow_threshold_deg"]
    upper=1+math.sqrt(2*(1-float(h)))
    z=1+float(S)
    w=(1+math.sqrt(1-z*(2*float(h)-z)))/z
    # Guard the printed lower endpoint by exact rational arithmetic.
    conservative=Fraction(math.floor(w*10**10),10**10)
    assert (1+S)*(conservative**2-1)<2*(conservative-h)
    assert h>Fraction(99,100) and conservative>1
    # Independent polygon cross-sections on two-tail witnesses below and
    # at the neutral threshold. The midpoint always hits both tails here.
    er=0.
    for a in np.deg2rad(np.linspace(.2,tf,300)):
        c,s=np.cos(a),np.sin(a)
        P=CORNERS@np.array([[c,s],[-s,c]])
        actual=polygon_length(P,float(h)/2)+polygon_length(P,-float(h)/2)
        analytic=2*(c+s-float(h))/((c+s)**2-1)
        er=max(er,abs(actual-analytic))
    assert er<1e-10
    return dict(n=74,L=float(L),h=float(h),scope="exactly 13 high tiles, disconnected high component, generic phase",
                conservative_total_slack_upper=float(S),min_net_shallow_cut_flow=known["shallow_cut_minimum_secondary_flow"][0],
                at_least_one_crossing_shallow_tile_must_cut_both_tails=True,
                conservative_lower_w=str(conservative),upper_w=upper,
                conservative_lower_folded_deg=angle(float(conservative)),upper_folded_deg=tf,
                width_deg=tf-angle(float(conservative)),independent_midpoint_polygon_max_difference=er)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("out",type=Path);p=a.parse_args()
    d=calculate()
    p.out.write_text(json.dumps(d,indent=2)+"\n")
    print(json.dumps(d,indent=2))
if __name__=="__main__":main()
