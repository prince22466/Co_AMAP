"""Symmetry-aligned, permutation-invariant interpolation of full donors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from closure import load,side
from pilot import center
from refit import checks,refit
from relax import relax

def shortest(a):
    return (a+np.pi/4)%(np.pi/2)-np.pi/4

def match(a,b,weight):
    x=center(a,0.)
    best=(np.inf,None,None)
    for k,mirror in product(range(4),(0,1)):
        y=center(b,0.)
        if mirror:
            y[:,0]*=-1
            y[:,2]*=-1
        for _ in range(k):
            y=np.c_[-y[:,1],y[:,0],y[:,2]+np.pi/2]
        delta=y[None,:,:]-x[:,None,:]
        delta[:,:,2]=shortest(delta[:,:,2])
        cost=(delta[:,:,:2]**2).sum(axis=2)+weight*delta[:,:,2]**2
        i,j=linear_sum_assignment(cost)
        val=float(cost[i,j].mean())
        if val<best[0]:
            best=(val,delta[i,j],(k,mirror))
    return x,best

def fit(job):
    n,tag,weight,ratio,x,delta,target,cap,out,held=job
    q=x + ratio*delta
    q,o,w=relax(center(q,target),target,950,.4,.32)
    result=refit(center(q,cap),cap,.16)
    record=dict(n=n,donors=tag,weight=weight,fraction=ratio,residual=max(o,w))
    if result is None:
        return record
    v=checks(result[1])
    if not all(t['side'] is not None for t in v.values()):
        return record
    record['cert_side']=L=max(float(t['side']) for t in v.values())
    if L<held-1e-8:
        fname=f"offer_{n}_{tag}_{ratio}_{weight}.csv"
        with (out/fname).open('w',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(('id','n','square_id','x','y','angle'))
            for i,p in enumerate(result[1]):
                writer.writerow([n*(n-1)//2+i,n,i,*[format(u,'.16g') for u in p]])
        record['offer']=fname
    return record

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('gates',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True)
    gates={r['n']:r for r in json.loads(args.gates.read_text())['gates']}
    ds={i:load(args.inputs/f's{i}.csv') for i in (1,3,5,6,13)}
    p=np.array([[.5,.5,0.],[1.6,.6,.03],[.6,1.8,.14]])
    q=p[::-1].copy()
    q=np.c_[-q[:,1]+8.,q[:,0]+3.,q[:,2]+np.pi/2]
    aligned,control=match(p,q,.5)
    assert control[0]<1e-24
    control_v20=checks(aligned+.5*control[1])
    assert all(t['reason']=='ok' for t in control_v20.values())
    jobs=[]
    align=[]
    for n in (11,28,106,155,241):
        if n in gates:
            g=gates[n]
            pairs=[(1,5),(3,5)]
            target,cap,held=g['s5_gate'],g['s5']+1e-6,g['s13']
        else:
            pairs=[(1,13),(6,13)]
            held=side(ds[13][n])
            target,cap=held-.001,held+1e-6
        for a,b in pairs:
            tag=f"{a}-{b}"
            for weight in (0.,.75):
                x,(cost,delta,sym)=match(ds[a][n],ds[b][n],weight)
                align.append(dict(n=n,pair=tag,weight=weight,
                                  rms_xy=float(np.sqrt((delta[:,:2]**2).sum(axis=1).mean())),sym=sym))
                for ratio in (0.,.25,.5,.75,1.):
                    if not weight and ratio in (0.,1.):
                        # Endpoints are the same physical packings at either weight.
                        continue
                    jobs.append((n,tag,weight,ratio,x,delta,target,cap,args.out,held))
    with ProcessPoolExecutor(5) as pool:
        rows=list(pool.map(fit,jobs))
    (args.out/'receipt.json').write_text(json.dumps(dict(control=control[0],control_v20=control_v20,matches=align,cases=rows),indent=2)+'\n')

if __name__=='__main__':
    main()
