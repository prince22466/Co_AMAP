"""Necessary aggregate tilt from unit-spaced cross-sections of a square."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import bounds,groups,side

TARGETS=((58,7.98),(75,8.9573),(115,10.992),(138,11.99),(190,13.992),
         (219,14.99),(250,15.9827),(283,16.9838),(318,17.9844))
CORNERS=np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]])
MAX_DEFICIT=3-2*math.sqrt(2.)

def folded(a):
    return abs((a+np.pi/4)%(np.pi/2)-np.pi/4)

def credit(a):
    h=np.cos(a)+np.sin(a)
    return (h-1)/(h+1)

def required(n,L):
    k=math.floor(L+1e-10)
    r=max(0., n-k*L)
    d=r/n
    if d>MAX_DEFICIT:
        return r,math.inf,math.inf
    w=(1+d)/(1-d)
    angle=max(0.,math.pi/4-math.acos(min(1.,w/math.sqrt(2.))))
    return r,math.ceil(r/MAX_DEFICIT-1e-10),angle

def polygon_length(square,x):
    heights=[]
    for p,q in zip(square,np.roll(square,-1,axis=0)):
        if p[0]==q[0]:
            continue
        t=(x-p[0])/(q[0]-p[0])
        if -1e-12<=t<=1+1e-12:
            heights.append(p[1]+t*(q[1]-p[1]))
    return max(heights)-min(heights) if heights else 0.

def cross_section_check():
    errors=[]
    for t in np.linspace(.001,np.pi/4,120):
        c,s=np.cos(t),np.sin(t)
        p=CORNERS@np.array([[c,s],[-s,c]])
        phases=p[:,0]%1
        exact_at_events=min(sum(polygon_length(p,f+k) for k in (-1,0,1))
                            for f in phases)
        errors.append(abs(exact_at_events-(1-credit(t))))
    assert max(errors)<2e-10
    return max(errors)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("out",type=Path)
    p=parser.parse_args()
    evidence={"baseline_sha256":hashlib.sha256(p.baseline.read_bytes()).hexdigest(),
              "polygon_cross_section_max_error":cross_section_check(),"sizes":[]}
    rooms=[]
    for n,r in groups(p.baseline):
        data=np.asarray(r,float)
        a=folded(data[:,2])
        L=side(bounds(data))
        required_credit,tilts,amin=required(n,L)
        credit_sum=float(credit(a).sum())
        rooms.append(credit_sum-required_credit)
        assert credit_sum>=required_credit-1e-7,(n,L,credit_sum,required_credit)
        assert a.mean()>=amin-1e-8,(n,L,a.mean(),amin)
    for n,L in TARGETS:
        req,k,a=required(n,L)
        evidence["sizes"].append(dict(n=n,L=L,required_credit=req,tilts_at_least=k,mean_deg=math.degrees(a),
                                      mean_rad=a,common_angle_all_tiles_deg=math.degrees(a)))
    evidence.update(archive_sizes=len(rooms),min_slack=min(rooms),rule="necessary only")
    p.out.write_text(json.dumps(evidence,indent=2)+"\n")
    print(json.dumps(evidence,indent=2))

if __name__=="__main__":
    main()
