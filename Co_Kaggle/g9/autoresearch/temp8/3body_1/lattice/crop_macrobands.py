"""Test whether large constructive band donors have useful local windows."""
import argparse
from itertools import product
import json
from pathlib import Path
import numpy as np
from closure import load,side
from refit import checks
from screen import rotate,window
from two_strips import construct,proof

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('scanner',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True)
    p=load(args.baseline)
    targets=[(190,13.992),(219,14.990),(318,17.9844)]
    targets.extend((n,side(p[n])-2e-7) for n in (696,738,794,801))
    K=[36,40,44,48,50,56]
    donors=[(49.9752,(16,float(2*np.arctan(3/41)),8,float(2*np.arctan(7/51))))]
    for k,j in product(K,(0,1,2)):
        a,b=((.19,.25),(.12,.29),(.25,.16))[j]
        donors.append((k-.02,(max(3,round(k*b)),a,max(3,round(k*a)),b)))
    X,W=donors[0]
    control=proof(X,W,2458)
    peaks={}
    receipts=[]
    tests=0
    for i,(D,d) in enumerate(donors):
        q=construct(D,d)
        receipts.append(dict(box=D,params=d,count=len(q)))
        for theta in (0.,-.10,-.04,.04,.10,np.pi/8):
            x=rotate(q,theta);x[:,:2]*=1+1e-10
            a,boxes=window(args.scanner,x,targets)
            for (n,L),(m,count,left,bottom) in zip(targets,a,strict=True):
                tests+=1
                assert m==n
                if n not in peaks or count>peaks[n]['count']:
                    take=((boxes[:,0]>=left-1e-10)&(boxes[:,1]<=left+L+1e-10)&
                          (boxes[:,2]>=bottom-1e-10)&(boxes[:,3]<=bottom+L+1e-10))
                    assert int(take.sum())>=count
                    peaks[n]=dict(count=count,box=L,donor=i,theta=float(theta),poses=x[take][:count])
    for n,r in peaks.items():
        r['v20']=v=checks(r.pop('poses'))
        assert all(w['side'] and float(w['side'])<=r['box']+2e-9 for w in v.values())
    (args.out/'receipt.json').write_text(json.dumps(dict(donors=receipts,control=control,
                                                       tests=tests,best=peaks),indent=2)+'\n')

if __name__=='__main__':
    main()
