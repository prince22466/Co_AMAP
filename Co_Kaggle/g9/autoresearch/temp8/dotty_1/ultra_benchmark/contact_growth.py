"""Blind n53 benchmark for full-unit contact placement and blocking-cut regrowth."""
import argparse,csv,hashlib,json,subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from autoresearch.temp8.dotty_1.ultra_benchmark.disjunctive import multiroute
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import save_rows,center
from autoresearch.temp8.dotty_1.ultra_benchmark.pressure_replica import polish
HERE=Path(__file__).parent
REF=7.82287565553
GRID=8.
GATE=GRID-.90*(GRID-REF)
N=53
BUDGET=112
NTRIAL=8
WIDTH=4
PLANTED=2.710
def job(args):
    trial,arm,exe,out,mode,n,box,cap=args
    tag=f'{arm}_{mode}_{trial}'
    raw=out/f'{tag}.raw'
    subprocess.run([str(exe),str(mode),str(n),str(trial),str(int(arm=='regrow')),str(cap),format(box,'.17g'),str(raw),str(WIDTH)],check=True)
    data=raw.read_text().splitlines();ini,final,calls,probes,cuts,regrowths,backlog=[int(x)for x in data[0].split()]
    p=np.array([list(map(float,x.split()))for x in data[1:]],float)
    assert len(p)==final
    ps=multiroute(p);assert all(v['side'] is not None for v in ps.values()),ps
    best=max(float(v['side'])for v in ps.values())
    assert best<box
    return dict(trial=trial,arm=arm,mode=mode,target=n,inited=ini,count=final,best=best,exact=ps,
                expansions=calls,sites_tested=probes,cut_branches=cuts,restored_plus_one_nodes=regrowths,
                frontier_remaining=backlog),p
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);z=a.parse_args()
    o=z.out.resolve();o.mkdir(parents=True,exist_ok=True)
    cfg=dict(heldout=53,grid=GRID,sealed_scalar=REF,goal=GATE,archive_coordinates=False,
             trial_budget=NTRIAL,bank_budget_per_arm=BUDGET,maximum_children=WIDTH,
             angle_bank_degrees=[0,15,-15,22.5,-22.5,30,-30,45],control_box=PLANTED,
             gate='need 5 exact on obstructed planted control before starting blind n53')
    (o/'preregister.json').write_text(json.dumps(cfg,indent=2)+'\n')
    exe=o/'contact_growth'
    subprocess.run(['g++','-O3','-std=c++17',str(HERE/'contact_growth.cpp'),'-o',str(exe)],check=True)
    d=dict(config=cfg,control=[],runs=[],best={})
    def write():
        (o/'receipt.json').write_text(json.dumps(d,indent=2)+'\n')
    for w in (0,1):
        for arm in ('add','regrow'):
            r,p=job((0,arm,exe,o,w,5,PLANTED,50))
            d['control'].append(r)
            save_rows(o/f'control_{w}_{arm}.csv',p)
            print('control',w,arm,r['count'],r['best'],r['cut_branches'],flush=True)
    write()
    strong=next(r for r in d['control'] if r['mode']==1 and r['arm']=='regrow')
    if not(strong['count']==5 and strong['best']<PLANTED and strong['restored_plus_one_nodes']>0):
        print('Positive control failed; no blind n53.',flush=True);return
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for record,p in pool.map(job,[(i,k,exe,o,2,N,GATE,BUDGET) for i in range(NTRIAL) for k in ('add','regrow')]):
            k=record['arm'];d['runs'].append(record)
            print(record['trial'],k,record['count'],record['best'],record['restored_plus_one_nodes'],flush=True)
            L=record['best'];c=record['count'];old=d['best'].get(k,{'count':-1,'side':99.})
            if c>old['count'] or(c==old['count'] and L<old['side']):
                d['best'][k]=dict(count=c,side=L)
                save_rows(o/f'{k}_best.csv',p)
            if c==N and L<REF-1e-8:
                save_rows(o/f'offer_{k}_{record["trial"]}.csv',p)
            elif c==N:
                # Any follow-on attempts improve the exact generated pose, not a held-out pose.
                q,_=center(p);q[:,:2]+=REF*.5
                follow,polished=polish(q,REF-1.e-6)
                record['generated_polish_toward_incumbent']=follow
                if follow['certificate'] and follow['certificate']<REF-1.e-8:
                    save_rows(o/f'offer_polished_{k}_{record["trial"]}.csv',polished)
            write()
if __name__=='__main__':main()
