"""Blind n26 hard-square decompression/recompression with collision relays."""
import argparse, csv, hashlib, json, statistics, subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from autoresearch.temp8.dotty_1.ultra_benchmark.disjunctive import multiroute
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import center,save_rows
from autoresearch.temp8.dotty_1.ultra_benchmark.pressure_replica import polish
from autoresearch.temp8.dotty_1.ultra_benchmark.connected import change
HERE=Path(__file__).parent
N=26
REF=5.62132034356
GRID=6.
GATE=GRID-.90*(GRID-REF)
NTRIAL=12
PHASES=16
EVENTS=1700
KEEP=6
def parse(src):
    L=src.read_text().splitlines();data=[]
    for j in range(0,len(L),N+1):
        turn,Ls,calls,bump,relay,rot,travel,starts=L[j].split()
        p=np.array([list(map(float,z.split()))for z in L[j+1:j+N+1]])
        row=dict(phase=int(turn),hard_working_box=float(Ls),event_queries=int(calls),hits=int(bump),relay_handoffs=int(relay),
                 accepted_spins=int(rot),traveled_distance=float(travel),fresh_starts=int(starts))
        data.append((row,p))
    return data
def side_cert(p):
    z=multiroute(p)
    assert all(v['side'] is not None for v in z.values()),z
    return max(float(v['side'])for v in z.values()),z
def trial(xx):
    t,arm,out,exe=xx;raw=out/f'{t}_{arm}.raw'
    subprocess.run([str(exe),str(t),str(int(arm=='relay')),str(PHASES),str(raw)],check=True)
    data=parse(raw);assert len(data)==PHASES+1
    rdata=[]
    init=data[0][1]
    hard_best=(99.,None);polish_best=(99.,None)
    for r,p in data:
        L,V=side_cert(p)
        r.update(hard_exact=L,hard_routes=V)
        if r['phase'] not in (-1,): 
            assert r['event_queries']==EVENTS
        if L<hard_best[0]:hard_best=(L,p.copy())
        rdata.append(r)
    picked={0,len(data)-1}
    candidates=sorted(range(1,len(data)-1),key=lambda j:rdata[j]['hard_exact'])
    for j in candidates:
        picked.add(j)
        if len(picked)==KEEP:break
    for j in picked:
        r,p=data[j];z,_=center(p);z[:,:2]+=GATE*.5
        R,Q=polish(z,GATE)
        r.update(polish=R,graph_change=change(init,p))
        if R['certificate'] is not None and R['certificate']<polish_best[0]:polish_best=(R['certificate'],Q.copy())
    T=dict(arm=arm,trial=t,dataset_family='frame' if t%2 else 'random_grid',raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
           states=rdata,best_hard=hard_best[0],best_polished=polish_best[0])
    return T,hard_best,polish_best
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);z=a.parse_args()
    o=z.out.resolve();o.mkdir(parents=True,exist_ok=True)
    cfg=dict(n=N,grid=GRID,sealed_scalar=REF,goal=GATE,known_poses_opened=False,starts_per_arm=NTRIAL,
             phases=PHASES,event_queries_per_phase=EVENTS,rotation_proposals_per_phase=EVENTS//2,polish_per_arm_per_trial=KEEP,
             condition='No refinement or transfer unless a legal exact witness reaches sealed 90% gate',
             source_arms=['six random vacancy 6×6 starts','six analytic 5+21 frame starts'])
    (o/'preregister.json').write_text(json.dumps(cfg,indent=2)+'\n')
    exe=o/'hard_relay'
    subprocess.run(['g++','-O3','-std=c++17',str(HERE/'hard_relay.cpp'),'-o',str(exe)],check=True)
    receipt=dict(config=cfg,best={},runs=[])
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for record,hf,pf in pool.map(trial,[(t,arm,o,exe)for t in range(NTRIAL)for arm in ('stop','relay')]):
            k=record['arm'];receipt['runs'].append(record)
            print(record['trial'],k,hf[0],pf[0],flush=True)
            for tag,(L,Q) in [('legal',hf),('polished',pf)]:
                j=k+'_'+tag
                if Q is not None and L<receipt['best'].get(j,99.):
                    receipt['best'][j]=L
                    save_rows(o/f'{j}_best.csv',Q)
            (o/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    copies=[(L,k)for k,L in receipt['best'].items() if L<REF-1e-8]
    if copies:
        _,k=min(copies)
        (o/'offer_26.csv').write_bytes((o/f'{k}_best.csv').read_bytes())
if __name__=='__main__':main()
