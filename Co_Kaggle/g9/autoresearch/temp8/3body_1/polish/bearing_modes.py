"""Profile packed side while varying coordinated angle modes on large S13 donors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from closure import load,side
from pilot import center
from refit import checks,refit

PAD=6e-8

def angle_modes(p,kind):
    a=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    pos=a>.04; neg=a<-.04
    if kind=='common':
        return np.c_[pos,neg].astype(float)
    if kind=='magnitude':
        return np.c_[pos,neg,abs(a)>.28, np.where(abs(a)>.04,a,0.)]
    if kind=='spatial':
        p=p.copy()
        p[:,:2]-=p[:,:2].mean(axis=0)
        x,y=p[:,0]/np.ptp(p[:,0]),p[:,1]/np.ptp(p[:,1])
        return np.c_[pos,neg,np.where(pos|neg,x,0.),np.where(pos|neg,y,0.)]
    raise ValueError(kind)

def search(q,n,kind,out):
    reference=side(q)
    q=center(q,reference+.14)
    B=angle_modes(q,kind)
    last={}
    h=2e-6
    def cost(x):
        x=np.round(np.asarray(x),10)
        key=tuple(x)
        if key in last:
            return last[key][0]
        p=q.copy();p[:,2]+=B@x
        r=refit(p,reference+.45,.20,clearance=PAD)
        val=(r[0] if r else reference+.5)
        last[key]=(val,None if r is None else r[1])
        return val
    z=np.zeros(B.shape[1])
    baseline=cost(z)
    starts=[z, np.full(len(z),.001),np.full(len(z),-.001)]
    for start in starts:
        minimize(cost,start,method='Powell',bounds=[(-.008,.008)]*len(z),
                 options={'xtol':h,'ftol':1e-10,'maxfev':100})
    params,(L,poses)=min(last.items(),key=lambda x:x[1][0])
    result=dict(n=n,kind=kind,reference=reference,lp_control=baseline,lp_best=L,
                params=params,calls=len(last))
    if poses is not None:
        v=checks(poses)
        result['v20']=v
        if all(r['side'] is not None for r in v.values()):
            verified=max(float(r['side']) for r in v.values())
            result['verified_side']=verified
            if verified<reference-1e-8:
                import csv
                fname=f'offer_{n}_{kind}.csv'
                with (out/fname).open('w',newline='') as stream:
                    writer=csv.writer(stream)
                    writer.writerow(('id','n','square_id','x','y','angle'))
                    for i,p in enumerate(poses):
                        writer.writerow([n*(n-1)//2+i,n,i,*[format(u,'.16g') for u in p]])
                result['offer']=fname
    return result

def work(job):
    return search(*job)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True)
    p=load(args.baseline)
    jobs=[(p[n],n,k,args.out) for n,k in product((696,801),('common','magnitude','spatial'))]
    with ProcessPoolExecutor(5) as pool:
        out=list(pool.map(work,jobs))
    (args.out/'receipt.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    main()
