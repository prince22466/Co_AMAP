"""Verify the frozen-cut positive control with the pinned v20 metric."""
import json
from math import pi
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import numpy as np
from ..contact_branches.branches import serialization
from .cut_oracle import optimize, check

def main():
    pin=((.5,.5,0),(.5,2.25,0),(2.25,.5,0),(2.25,2.25,0),
         (1.375,1.375,pi/4))
    rng=Random(1813)
    widths=[]
    with TemporaryDirectory() as d:
        for i in range(32):
            ox=rng.random()*2.8
            oy=rng.random()*2.8
            poses=[((x+ox)%2.8,(y+oy)%2.8,a) for x,y,a in pin]
            r=optimize(poses,2.8,2.8)
            check(poses,2.8,2.8,r)
            assert not r["pierced"],r
            x,y=r["origin"]
            folded=np.array([[(u-x)%2.8,(v-y)%2.8,a] for u,v,a in poses])
            scores=serialization(Path(d)/f"{i}.csv",folded)
            assert len(scores)==4 and all(scores.values())
            widths.append(max(map(float,scores.values())))
    print(json.dumps({"exact_routes_per_layout":4,"accepted_layouts":len(widths),
                      "max_side":max(widths)},sort_keys=True))
if __name__=="__main__":
    main()
