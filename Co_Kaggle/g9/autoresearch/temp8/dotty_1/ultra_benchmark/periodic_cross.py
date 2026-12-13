"""Secondary crossed controls, replaying sealed pre-collapse geometry unchanged."""
import argparse, csv, hashlib, json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from autoresearch.temp8.dotty_1.ultra_benchmark.periodic_open import (DLL,BEFORE,AFTER,PRE_CAP,POST_CAP,CUTS,GOAL,N,stage,basis,cuts,world)
from autoresearch.temp8.dotty_1.ultra_benchmark.polygon_flux import seed
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import exact,save_rows
def trial(xx):
    rec,so=xx
    t,arm=rec['t'],rec['arm'];d=DLL(so);rr,ss=rec['source_shape']
    q=seed(N,t+1000);q[:,:2]/=3.920
    for i,(b,B,r) in enumerate(zip(BEFORE,PRE_CAP,(1.,.78),strict=True)):
        q,out=stage(d,q,basis(b,rr*r,ss*r),b,1. if arm=='periodic'else 0.,B)
        assert abs(out['value']-rec['pre'][i]['value'])<1e-12
    choices=[]
    best=(99.,None)
    for _,cut,p,raw,wall in cuts(d,q,basis(AFTER[0],rr*.60,ss*.60),AFTER[0],CUTS):
        st=[]
        for box,cap,r in zip(AFTER,POST_CAP,(.60,.31,0.),strict=True):
            p,out=stage(d,p,basis(box,rr*r,ss*r),box,0.,cap)
            st.append(out)
        L,V,s=exact(world(p,np.eye(2)*GOAL,GOAL))
        choices.append(dict(cut=cut,first_area=raw,wall_proxy=wall,traces=st,cert=L,v20=V))
        if L is not None and L<best[0]:best=(L,s.copy())
    return dict(t=t,prefit=arm,choices=choices,best=best[0]),best
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('primary',type=Path);a.add_argument('out',type=Path);z=a.parse_args()
    o=z.out.resolve();o.mkdir(parents=True,exist_ok=True)
    b=(z.primary/'receipt.json').read_bytes();r=json.loads(b);assert len(r['runs'])==64
    so=(z.primary/'periodic_open.so').resolve()
    U=dict(primary_receipt_sha256=hashlib.sha256(b).hexdigest(),
           method='secondary prefit comparison: both get two ranked cyclic cuts and no late wrapping; replay original shared seed/prephase',
           isolated_from_preregistered_primary=True,runs=[],best={})
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for record,cand in pool.map(trial,[(k,so)for k in r['runs']]):
            U['runs'].append(record);k=record['prefit'];L,p=cand
            if L<U['best'].get(k,99.):
                U['best'][k]=L
                save_rows(o/f'{k}_prefit_best.csv',p)
    (o/'receipt.json').write_text(json.dumps(U,indent=2)+'\n')
if __name__=='__main__':main()
