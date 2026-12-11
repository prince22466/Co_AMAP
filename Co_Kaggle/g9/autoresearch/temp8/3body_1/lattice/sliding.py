"""Count-maximal independent phases on rows of a rotated strip lattice."""
import argparse
from itertools import product
import json
import math
from pathlib import Path
import numpy as np
from counter import lattice
from pilot import half,valid_box
from refit import checks

PITCH=1.+1e-8

def sliding_lattice(side,angle,py,edge=0.5):
    """For each transverse position, intersect the exact two wall slabs."""
    c,s=np.cos(angle),np.sin(angle)
    h=float(half(angle))
    cap=side/2-h-3e-8
    lim=math.ceil(side/math.sqrt(2))+2
    tiles=[]
    for j in range(-lim,lim+1):
        v=(j+py)*PITCH
        lo,hi=-np.inf,np.inf
        for coef,const in [(c,-v*s),(s,v*c)]:
            if abs(coef)<1e-14:
                if abs(const)>cap:
                    hi,lo=-np.inf,np.inf
            else:
                a,b=sorted(((-cap-const)/coef,(cap-const)/coef))
                lo,hi=max(lo,a),min(hi,b)
        if lo<=hi:
            reserve=hi-lo
            k=1+int(np.floor(reserve/PITCH))
            u=lo+edge*(reserve-(k-1)*PITCH)+PITCH*np.arange(k)
            tiles.extend(zip(u*c-v*s,u*s+v*c,np.full(k,angle)))
    result=np.array(tiles).reshape(-1,3)
    result[:,:2]+=side/2
    assert valid_box(result,side,0).all()
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    angles=np.linspace(0,np.pi/4,481)
    phases=np.linspace(0,1,16,endpoint=False)
    results=[]
    for side in (15.9997,17.9847):
        a,b=(0,None),(0,None)
        for t,phase in product(angles,phases):
            us=sliding_lattice(side,t,phase)
            if len(us)>a[0]:
                a=len(us),(float(t),float(phase))
            for px in (0.,.25,.5,.75):
                count=len(lattice(side,t,px,phase))
                if count>b[0]:
                    b=count,(float(t),px,float(phase))
        p=sliding_lattice(side,*a[1])
        row=dict(side=side,angles=len(angles),row_phases=len(phases),sliding=a,rigid=b,
                 count_check=checks(p))
        results.append(row)
    args.out.write_text(json.dumps(results,indent=2)+"\n")

if __name__=="__main__":
    main()
