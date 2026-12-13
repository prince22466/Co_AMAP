"""Reproduce the classical n=28 control and evaluate historical gate strength."""
import argparse
from itertools import product
import json
import math
from pathlib import Path
import numpy as np
from refit import checks

def gobel():
    s=3.+2.*math.sqrt(2.)
    r=math.sqrt(.5)
    v=(-1.5,-.5,.5,1.5)
    p=[((x-y)*r,(x+y)*r,math.pi/4) for x,y in product(v,v)]
    for x,y in ((.5,.5),(1.5,.5),(.5,1.5)):
        x-=s/2;y-=s/2
        for _ in range(4):
            p.append((x,y,0.))
            x,y=-y,x
    q=np.array(p)
    q[:,:2]*=1+1e-10
    return q

def gates(summary):
    older={r["n"]:r for r in summary["calibration_final_s3"]["cases"]}
    newer={r["n"]:r for r in summary["calibration_final_s5"]["cases"]}
    out=[]
    for n in (11,28,106):
        s3,s5,s13=older[n]["old"],newer[n]["old"],newer[n]["held_out"]
        out.append(dict(n=n,s3=s3,s5=s5,s13=s13,s3_gate=s13+.1*(s3-s13),
                        s5_gate=s13+.1*(s5-s13),known_s5_recovery=(s3-s5)/(s3-s13)))
    return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary",type=Path)
    parser.add_argument("report",type=Path)
    args=parser.parse_args()
    rechecked=gates(json.loads(args.summary.read_text()))
    m=gobel()
    v=checks(m)
    assert len(m)==28 and all(c["reason"]=="ok" for c in v.values())
    side=max(float(c["side"]) for c in v.values())
    g=next(r for r in rechecked if r["n"]==28)
    report=dict(gates=rechecked,control_v20=v,control_old_gate=side<=g["s3_gate"],
                control_new_gate=side<=g["s5_gate"],beats_s13=side<g["s13"])
    args.report.write_text(json.dumps(report,indent=2)+"\n")
    print(report)

if __name__=="__main__":
    main()
