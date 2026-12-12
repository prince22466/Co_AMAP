"""Refine only surviving coarse center boxes, retaining complete continuum coverage."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from autoresearch.temp8.dotty_1.n58_chord_disjunction.cuts import SEEDS,inp
from autoresearch.temp8.dotty_1.n58_vacancy.vacancy import host,W
from autoresearch.temp8.dotty_1.n58_vacancy.outer import bound
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('seed_root',type=Path);a.add_argument('archive',type=Path);a.add_argument('out',type=Path);z=a.parse_args();D=z.out
 D.mkdir(parents=True,exist_ok=True)
 P=z.archive/'outer_run'/'receipt.json';B=json.loads(P.read_text())
 dest=[]
 for t in B['records']:
    k=t['removed'];i=t['seed']
    if k>5:continue
    A=json.loads((z.archive/'minimal_release'/'receipt.json').read_text())
    r=next(r for r in A['runs']if r['seed']==i and r['removed_count']==k)
    a=next(x for x in r['arms']if x['arm']=='double_chord_cut')
    _,p,_=inp(z.seed_root/SEEDS[i])
    Q,_=host(p[np.setdiff1d(np.arange(len(p)),a['removed'])])
    assert hashlib.sha256(np.asarray(Q,dtype='<f8').tobytes()).hexdigest()==t['fixed_host_sha256']
    trace=[]
    for angles in (72,144,288):
        C=np.asarray(t['cover'],float).reshape((-1,3))[:,:2]
        s=t['centre_half_extent']*.5
        offs=np.array([[-s,-s],[-s,s],[s,-s],[s,s]])
        E=(C[:,None,:]+offs[None,:,:]).reshape((-1,2))
        t=bound(Q,E,s,angles);t['angles']=angles;trace.append(t)
        if t['physical_count_upper']<56:break
    print(i,k,[(r['surviving_center_cells'],r['physical_count_upper'])for r in trace],flush=True)
    dest.append(dict(seed=i,removed=k,refinement=trace))
 (D/'receipt.json').write_text(json.dumps(dict(width=W,archived_coarse_sha256=hashlib.sha256(P.read_bytes()).hexdigest(),
   model='only surviving midpoint-cover cells subdivided; all center/angle coverage is maintained',
   records=dest),indent=2)+'\n')
if __name__=='__main__':main()
