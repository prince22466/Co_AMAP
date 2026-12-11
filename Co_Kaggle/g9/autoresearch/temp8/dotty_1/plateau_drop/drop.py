"""One-square deletion followed by wall-constrained structural relaxation at n147."""
import argparse,hashlib,math,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups,bounds,side
from autoresearch.common.score_official import verify
from ..vacancy_relax import repair_fixed_axis,repair_uniform,optimize
from ..contact_slope import normalize,solve
from ..contact_branches.branches import serialization
from ..ultra_benchmark.ribbon_growth import center

PIN='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
def lp(pair):
    p,n=pair
    q=np.delete(p,n,axis=0)
    q,W=normalize(q)
    r,L=repair_fixed_axis(q)
    return n,L,W,r
def test(q):
    r,L=repair_fixed_axis(q)
    z,W=repair_uniform(q)
    if L is None or W is not None and W<L:r=z
    return r
def zoom(job):
    ix,p,target,amplitudes=job
    q,W=center(p)
    S=target+.024
    q[:,:2]+=S/2
    P=[('direct',p)]
    # Matched fit moves all remaining squares, not the removed one.
    q,_,_=optimize(q,S,amplitudes[0])
    q[:,:2]-=.012
    q,_,_=optimize(q,target,amplitudes[1])
    q0=test(q)
    P.append(('two_stage',q0))
    p2,W=normalize(q0)
    u,V,r=solve(p2,W,True,12)
    P.append(('free_slp',u))
    return ix,[(v,side(bounds(z.tolist())),z)for v,z in P],r
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);a.add_argument('out',type=Path);a.add_argument('--workers',type=int,default=3);z=a.parse_args()
    o=z.out;o.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256(z.baseline.read_bytes()).hexdigest()==PIN
    g={n:r for n,r in groups(z.baseline) if n in [147,148]}
    reference=float(verify((147,g[147]))[2])
    mother=np.array(g[148],float)
    W=2+math.sqrt(.5)+2e-6
    pin=np.array([[.5,.5,0],[.5,W-.5,0],[W-.5,.5,0],[W-.5,W-.5,0],[W/2,W/2,np.pi/4]])
    ctrl=lp((pin,4))[-1]
    for _ in range(5):ctrl=repair_fixed_axis(ctrl)[0]
    t=serialization(o/'control.csv',ctrl)
    assert mx(t)<2.00001
    with ProcessPoolExecutor(z.workers) as pool:
        a=list(pool.map(lp,[(mother,k) for k in range(len(mother))],chunksize=2))
    clean=[r for r in a if r[1] is not None]
    ranking=sorted(clean,key=lambda r:(round(r[1],8),r[2],r[0]))
    top=ranking[:16]
    rng=np.random.default_rng(42)
    shuffled=[clean[j]for j in rng.choice(len(clean),16,replace=False)]
    tags=[(lab,x) for lab,arr in [('ranked',top),('blind',shuffled)] for x in arr]
    best={};receipts=[]
    with ProcessPoolExecutor(z.workers) as pool:
        rows=pool.map(zoom,[(ix,q,reference-.000001,(450,700))for _,(ix,L,W,q)in tags])
        for (lab,_),(ix,choices,diag) in zip(tags,rows):
            arm={}
            for name,L,p in choices:
                x=serialization(o/'temporary.csv',p)
                arm[name]=x
                if all(x.values())and mx(x)<best.get(lab,100.):
                    best[lab]=mx(x); (o/f'{lab}_best.csv').write_bytes((o/'temporary.csv').read_bytes())
            receipts.append(dict(arm=lab,removed=ix,verified=arm,diagnostics=diag))
            print(lab,ix,min(mx(c)for c in arm.values() if all(c.values())),flush=True)
    rr=dict(control=t,donor_size=148,donor_side=float(verify((148,g[148]))[2]),target_size=147,S13=reference,
            one_drop=[dict(removed=i,solved_side=L,cropped_initial=W)for i,L,W,_ in a],results=receipts,best=best,
            material_gain={k:v<reference-1e-7 for k,v in best.items()})
    (o/'receipt.json').write_text(json.dumps(rr,indent=2)+'\n')
def mx(r):return max(map(float,r.values()))
if __name__=='__main__':main()
