"""Connected patch destruction with batched allocation and simultaneous relax.

From g9: python -m autoresearch.temp8.dotty_1.ultra_benchmark.connected
  submissions/submission_13.csv out_connected
(passing the paths on the same command line).
"""
import argparse
from .disjunctive import multiroute
from autoresearch.temp8.dotty_1.eject_reseat import pair_gaps, pressures
from autoresearch.temp8.dotty_1.chevron_seed import start as chevron
from autoresearch.temp8.dotty_1.vacancy_relax import residual, optimize, repair_fixed_axis, repair_uniform, start as grid
from autoresearch.common.geometry import groups,save_candidates
from scipy.optimize import minimize,linear_sum_assignment
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import json
import hashlib
import time,os
HERE=Path(__file__).parent
T=11.990
def positive_start():
    # 5-tile pocket behind a legal 5-tile top/right frame. Planted meta-data:
    # five tiles are known to fit a 1+1/sqrt(2)+1 square; no witness pose is passed.
    L=3.713
    C=L-1.
    xy=[(.50,.50),(.51,1.56),(1.54,.50),(1.50,1.50),(1.55,2.18)]
    xy.extend([(L-.5,t) for t in (.5,1.5000001,2.5000002)])
    xy.extend([(t,L-.5) for t in (.5,1.5000001)])
    return np.c_[xy,np.zeros(10)],L,np.arange(5)
def contacts(p):
    g=pair_gaps(p[:,:2],p[:,2],p[:,:2],p[:,2])
    return {(int(i),int(j)) for i,j in zip(*np.where(np.triu(g<.045,k=1)))}
def change(p,q):
    r,c=linear_sum_assignment(np.sum((p[:,None,:2]-q[None,:,:2])**2,axis=-1))
    moved=np.linalg.norm(p[:,:2]-q[c,:2],axis=1)
    A,B=contacts(p),contacts(q[c])
    return dict(changed_edges=len(A^B),gained_edges=len(B-A),lost_edges=len(A-B),
                relabeled_movements_over_0_23=int((moved>.23).sum()),initial_edges=len(A),final_edges=len(B))
def patch(p,L,k,seed,anchor=-1,mode='round'):
    rng=np.random.default_rng(seed)
    pressure=pressures(p,L)
    ordered=np.argsort(pressure)
    focus=int(ordered[-(1+seed%max(1,len(p)//7))]) if anchor<0 else anchor
    adj=cKDTree(p[:,:2]).query(p[:,:2],k=7)[1]
    result={focus}
    wh=np.array([1.,1.]) if mode=='round' else np.array([.50,1.]) if mode=='horizontal' else np.array([1.,.50])
    cost=np.linalg.norm((p[:,:2]-p[focus,:2])*wh,axis=1)+rng.uniform(0,.35,len(p))
    while len(result)<k:
        border={j for i in result for j in adj[i]}-result
        result.add(min(border,key=lambda j:cost[j]))
    return np.array(sorted(result))
def proposal_bank(p,L,ids,rng,limit=1150):
    # All centers are sampled afresh in connected local cells plus walls.
    s=p[ids,:2]
    base=np.repeat(s,85,axis=0)+rng.uniform(-.75,.75,(85*len(ids),2))
    wlo=np.maximum(np.min(s,axis=0)-.66,.47)
    whi=np.minimum(np.max(s,axis=0)+.66,L-.47)
    z=np.r_[base,wlo+(whi-wlo)*rng.random((limit,2))]
    a=rng.uniform(-np.pi/4,np.pi/4,len(z))
    # Sample both zero and nonzero bearings, without tracing an angle path.
    a[::4]=0
    h=(abs(np.cos(a))+abs(np.sin(a)))*.5
    z=np.clip(z,h[:,None]+2e-8,L-h[:,None]-2e-8)
    d,idx=cKDTree(s).query(z)
    use=d<.92
    return np.c_[z[use],a[use]],idx[use]
def reconstruct(p,L,ids,rng,mode):
    anchors=np.delete(p,ids,axis=0)
    z,region=proposal_bank(p,L,ids,rng)
    g=pair_gaps(z[:,:2],z[:,2],anchors[:,:2],anchors[:,2]);s=np.square(np.minimum(g,0)).sum(axis=1)
    loc=p[ids,:2]
    # Stronger spatial coverage in early placements broadens graph choices
    # without imposing an angle or adding any penalty to the final fit.
    s+=rng.uniform(0,.00035,len(z))
    chosen=np.zeros(len(z),bool);selected=[]
    for j in range(len(ids)):
        if j==0:
            cutoff=rng.uniform(.003,.060);good=np.flatnonzero(s<np.min(s)+cutoff)
            i=int(rng.choice(good))
        else:
            score=s.copy()
            if mode=='battle':
                # Favor low-conflict but "touching" placements over isolated cells;
                # ties randomized without assigning positions to tile identities.
                contact=(np.abs(fg)<.15).sum(axis=1)
                score-=.007*contact
            score[chosen]=np.inf
            good=np.argpartition(score,min(11,len(score)-1))[:min(11,len(score))]
            i=int(rng.choice(good))
        w=z[i]
        h=pair_gaps(z[:,:2],z[:,2],w[None,:2],w[None,2])
        fg=h if j==0 else np.c_[fg,h]
        s+=np.square(np.minimum(h[:,0],0.))
        # Never populate nearly identical centers.
        chosen|=np.linalg.norm(z[:,:2]-w[:2],axis=1)<.27
        selected.append(w)
    q=p.copy()
    # Canonical labeling minimizes sum center displacement for edge auditing.
    a,b=linear_sum_assignment(np.sum((loc[:,None,:]-np.asarray(selected)[None,:,:2])**2,axis=-1))
    q[ids]=np.asarray(selected)[b]
    return q
def partial(p,L,ids,steps):
    p=p.copy()
    def f(x):
        p[ids]=x.reshape(-1,3)
        E,g,_=residual(p.ravel(),L)
        return E,g.reshape(-1,3)[ids].ravel()
    q=minimize(f,p[ids].ravel(),method='L-BFGS-B',jac=True,
            options=dict(maxiter=steps,ftol=1e-18,gtol=1e-10,maxls=40))
    p[ids]=q.x.reshape(-1,3)
    return p
def certify(q):
    rr,L=repair_fixed_axis(q)
    r2,L2=repair_uniform(q)
    if L is None or (L2 is not None and L2<L):rr,L=r2,L2
    checks=multiroute(rr) if L is not None else {}
    sides=[float(v['side']) for v in checks.values() if v['side'] is not None]
    return L,max(sides) if len(sides)==3 else None,checks,rr
def ctrl(job):
    t,arm=job
    p,L,ids=positive_start()
    if arm=='patch': draft=reconstruct(p,L,ids,np.random.default_rng(43315+t),'battle')
    else:draft=p.copy()
    q=partial(draft,L,ids,350)
    # Measure after anchored polishing: the exterior pose is fixed here, but the final certification LP may move it.
    loss,_,peak=residual(q.ravel(),L)
    side,exact,checks,r=certify(q)
    return dict(seed=t,arm=arm,residual=loss,peak=peak,certificate=exact,v20=checks,**change(p,q)),r
def n138(job):
    fam,k,r,arm,p=job
    rng=np.random.default_rng(539064+130*fam+k+r)
    if arm=='patch':
        ids=patch(p,T,k,r,mode=('round','horizontal','vertical')[r%3])
        draft=reconstruct(p,T+.013,ids,rng,'battle' if r%2==0 else 'pure')
        # Anchor most tiles until the inserted patch can move together.
        draft=partial(draft,T+.013,ids,230)
    else:draft=p.copy()
    start_change=change(p,draft)
    q,step,cost=optimize(draft,T+.013,300)
    q[:,:2]-=.0065
    q,step2,(cost2,peak)=optimize(q,T,530)
    side,exact,checks,z=certify(q)
    return dict(family=fam,neighborhood=k,trial=r,arm=arm,topology_after_patch=start_change,
                topology_after_polish=change(p,q),final_soft_overlap=cost2,final_peak=peak,
                bbox_side=side,certificate=exact,v20=checks,total_global_iterations=step+step2),z
def savecsv(out,name,p):
    save_candidates(out/name,{len(p):[[format(float(v),'.17g') for v in x] for x in p]})
def save_result(out,d):
    (out/'connected_receipt.json').write_text(json.dumps(d,indent=2)+'\n')
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(args.baseline.read_bytes()).hexdigest()
    if digest!="ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616":
        raise ValueError(f"Unrecognized S13 SHA-256: {digest}")
    report={'baseline_sha256':digest,
            'control':[],'benchmark':[],'geometry':'center-graph contacts via SAT gaps <0.045',
            'pinned_g9_score': 'v20','n138_target':T}
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        report['control_input_v20'] = multiroute(positive_start()[0])
        for rec,q in pool.map(ctrl,[(0,'fixed'),*[(t,'patch') for t in range(32)]]):
            report['control'].append(rec)
            val=rec['certificate']
            if val is not None and val<report.get('control_best',4.):
                report['control_best']=val;report['control_best_seed']=rec['seed'];savecsv(args.out,'planted_witness.csv',q)
                print('new control',rec['seed'],val,flush=True)
        save_result(args.out,report)
        if report['control_best']>=3.713:
            print('control missed; gate stops n138',flush=True);return
        ps=[]
        for fam,p in enumerate([chevron(5)[0],grid(12,'annulus',12.018,96),grid(12,'diagonal',12.018,75)]):
            q,_,_=optimize(p,T+.013,380)
            ps.append((fam,q))
        jobs=[(f,0,0,'unchanged',p) for f,p in ps]
        jobs+=[(f,k,r,'patch',p) for f,p in ps for k in (14,24,38) for r in range(6)]
        for rec,q in pool.map(n138,jobs):
            report['benchmark'].append(rec)
            val=rec['certificate']
            if val is not None and val<report.get('n138_best',99):
                report['n138_best']=val;savecsv(args.out,'benchmark_witness.csv',q)
                print('new 138',rec['family'],rec['arm'],rec['neighborhood'],rec['trial'],val,flush=True)
            if len(report['benchmark'])%3==0:save_result(args.out,report)
        save_result(args.out,report)
if __name__=='__main__':main()
