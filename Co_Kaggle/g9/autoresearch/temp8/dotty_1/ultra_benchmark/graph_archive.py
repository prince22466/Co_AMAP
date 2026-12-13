"""n19 blind comparison of overlap ranking versus wall-colored graph coverage."""
import argparse, csv, hashlib, json, statistics, subprocess, zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from autoresearch.temp8.dotty_1.eject_reseat import pair_gaps
from autoresearch.temp8.dotty_1.vacancy_relax import residual
from autoresearch.temp8.dotty_1.ultra_benchmark.pressure_replica import polish
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import save_rows
HERE=Path(__file__).parent
N=19
GRID=5.
REF=4.88561808316
GATE=GRID-.9*(GRID-REF)
NTRIAL=10
SWEEPS=720
KEEP=20
POOL=240
WIDTH=256
WALL_GROUP=(
 (0,1,2,3),(3,2,0,1),(1,0,3,2),(2,3,1,0),
 (1,0,2,3),(2,3,0,1),(0,1,3,2),(3,2,1,0))
ARMS=('overlap','graph')
def folds(x):return np.abs((x+np.pi/4.)%(np.pi/2.)-np.pi/4.)
def colored_graph(p,gate=GATE):
    xy=p[:,:2];a=p[:,2]
    h=.5*(abs(np.cos(a))+abs(np.sin(a)))
    bound=np.c_[xy[:,0]-h,gate-xy[:,0]-h,xy[:,1]-h,gate-xy[:,1]-h]
    walls=bound<.105
    t=np.searchsorted(np.radians([8,20,35]),folds(a))
    G=pair_gaps(xy,a,xy,a)
    near=(G<.12)&~np.eye(len(p),dtype=bool)
    edge=(1+(G<.035).astype(int)+2*(folds(a[:,None]-a)<.08).astype(int))
    nb=[np.flatnonzero(r) for r in near]
    color=[edge[i,r].tolist() for i,r in enumerate(nb)]
    h0=np.zeros(WIDTH*3)
    for perm in WALL_GROUP:
        initial=(walls[:,perm]@np.array([1,2,4,8])) + 16*t
        label=list(map(int,initial))
        for k in range(3):
            for l in label:h0[k*WIDTH+l%WIDTH]+=1
            if k<2:
                sigs=((label[i],*sorted(65537*label[j]+c for j,c in zip(nb[i],color[i])))
                                  for i in range(len(p)))
                label=[zlib.crc32(','.join(map(str,s)).encode()) for s in sigs]
    h0=np.sqrt(h0)
    return h0/np.linalg.norm(h0)
def sanity_check():
    rng=np.random.default_rng(128314)
    base=np.c_[rng.uniform(.1,GATE-.1,(N,2)),rng.uniform(-1,1,N)]
    xy=base[:,:2]-GATE*.5
    a=base[:,2];x=colored_graph(base)
    assert np.array_equal(x,colored_graph(base[rng.permutation(N)]))
    for sign in (-1,1):
        for k in range(4):
            q=xy.copy();q[:,0]*=sign
            b=np.where(sign==-1,np.pi-a,a)+k*np.pi/2
            for _ in range(k):q=np.c_[-q[:,1],q[:,0]]
            q+=GATE*.5
            z=colored_graph(np.c_[q,b])
            assert np.array_equal(x,z)
    return True
def parse(x):
    ln=x.read_text().splitlines();items=[]
    for i in range(0,len(ln),N+1):
        loss,sig,bath,step=ln[i].split();p=np.array([list(map(float,r.split())) for r in ln[i+1:i+N+1]])
        p[:,:2]*=GATE
        items.append((float(loss),sig,int(bath),int(step),p))
    items.sort(key=lambda t:(t[0], t[1],t[2],t[3]));good=[];seen=set()
    for u in items:
        if u[1] not in seen:good.append(u);seen.add(u[1])
    return len(items),good
def select(pool):
    scores=np.array([x[0] for x in pool[:POOL]])
    if len(scores)<KEEP:raise RuntimeError('insufficient unique states')
    features=np.array([colored_graph(x[-1]) for x in pool[:POOL]],np.float32)
    D=np.clip(1.-features@features.T,0.,1.)
    lo,hi=np.percentile(scores,[0,80])
    quality=np.minimum(1.2,np.log1p(3.*(scores-lo)/max(1e-8,hi-lo))/np.log(4.))
    graph=list(range(4));d=D[graph,:].min(0)
    novelty=d.copy()
    for _ in range(len(graph),KEEP):
        utility=d-.24*quality;utility[graph]=-np.inf
        idx=int(utility.argmax())
        graph.append(idx); d=np.minimum(d,D[idx,:])
    return {'overlap':list(range(KEEP)), 'graph':graph},D
def trymany(job):
    ix,dest,exe=job
    raw=dest/f'trial_{ix}.raw'
    subprocess.run([str(exe),str(N),format(GATE,'.17g'),str(ix),str(SWEEPS),str(raw)],check=True)
    total,points=parse(raw);choose,dist=select(points)
    ev={};bys=[]
    for i in sorted(set(choose['graph'])|set(choose['overlap'])):
        f,s,b,t,p=points[i]
        chk=residual(p.ravel(),GATE)[0];assert abs(chk-f)<1e-10
        r,z=polish(p,GATE)
        r.update(rank=i+1,signature=s,bath=b,step=t,seed_overlap=f)
        ev[i]=(r,z)
    wins={}
    for name in ARMS:
        sel=choose[name];d=dist[sel,:][:,sel]
        arm={'ranks':[i+1 for i in sel],'mean_pair_graph_distance':float(d[np.triu_indices(KEEP,1)].mean()),
                    'median_seed_overlap':float(np.median([points[i][0] for i in sel])),
                    'runs':[ev[i][0] for i in sel]}
        winners=[i for i in sel if ev[i][0]['certificate'] is not None]
        if len(winners):
            b0=min(winners,key=lambda i:ev[i][0]['certificate'])
            wins[name]=(ev[b0][0]['certificate'],ev[b0][1].copy())
        bys.append((name,arm))
    d=dict(trial=ix,raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
           states=total,distinct_signatures=len(points),union_polishes=len(ev),arms=dict(bys))
    return d,wins
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('out',type=Path);a=q.parse_args()
    o=a.out.resolve();o.mkdir(parents=True,exist_ok=True)
    prereg=dict(n=19,sealed_reference_scalar=REF,grid_side=GRID,gate=GATE,trials=NTRIAL,sweeps=SWEEPS,
                 replicas=6,local_moves=19,global_moves=2,keep_per_arm=KEEP,graph_pool=POOL,
                 archive_policy='4 common elite seeds + max-min distance in D4-invariant WL wall-colored contact histograms with .24 quality penalty',
                 neutral_policy='common de-duplication, sort by overlap alone',raw_saves_every=8,
                 no_reference_pose_input=True,if_clear='attempt to beat n19 with generated witnesses only')
    (o/'preregister.json').write_text(json.dumps(prereg,indent=2)+'\n')
    assert sanity_check()
    x=o/'graph_archive'
    subprocess.run(['g++','-O3','-std=c++17',str(HERE/'graph_archive.cpp'),'-o',str(x)],check=True)
    R=dict(preregistration=prereg,trials=[],best={},feature_permutation_D4_invariant=True)
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for report,wins in pool.map(trymany,[(i,o,x) for i in range(NTRIAL)]):
            R['trials'].append(report)
            print(report['trial'],{k:r[0] for k,r in wins.items()},flush=True)
            for k,(L,p) in wins.items():
                if L<R['best'].get(k,99.):
                    R['best'][k]=L
                    save_rows(o/f'{k}_best.csv',p)
            (o/'receipt.json').write_text(json.dumps(R,indent=2)+'\n')
if __name__=='__main__':main()
