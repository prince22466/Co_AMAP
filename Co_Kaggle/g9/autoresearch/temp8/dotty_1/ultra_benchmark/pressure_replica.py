"""Blind pressure-replica recovery. The optimization has no packing input argument."""
import argparse, csv, hashlib, json, statistics, subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from autoresearch.common.geometry import bounds,groups
from autoresearch.common.score_official import verify
from autoresearch.temp8.dotty_1.vacancy_relax import residual, optimize
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import exact,save_rows,center
ROOT=Path(__file__).parent
REFERENCE_18=4.82287565553
GATE_18=5.-.90*(5.-REFERENCE_18)
SWEEPS=600
TRIALS=8
def preflight(output):
    key={
        'sealed_n':18,'reference_side_scalar':REFERENCE_18,'grid_side':5.,
        'blind_gate':GATE_18,'blind_trials':TRIALS,'steps_per_trial_and_replica':SWEEPS,
        'replicas':6,'temperature_beta':[5000,1800,680,260,110,45],
        'wall_offsets':[0,.027,.065,.114,.184,.290],
        'local_proposals_per_sweep':18,'global_shears_per_sweep':2,
        'maximum_archive_topologies':18,'matching':'no-swap and pressure-exchange same chain streams and seeds',
        'behavior':'entire blind optimization lacks any coordinate-source input',
        'transfer_only_if_gate_clears':20,'known_basin_replay_not_part_of_the_blind_result':True}
    (output/'preregister.json').write_text(json.dumps(key,indent=2)+'\n')
    return key
def read_archive(path,n):
    lines=path.read_text().splitlines();i=3
    if not len(lines):raise ValueError(path)
    nums=lambda j: [int(v) for v in lines[j].split()]
    sw,lh,hl=nums(0)
    return dict(swaps=sw,warm_to_cold_walkers=lh,cold_to_warm_walkers=hl,edge_counters=nums(1),accepted_moves=nums(2)),[
        (tuple(lines[k].split()),np.array([list(map(float,x.split())) for x in lines[k+1:k+n+1]]))
        for k in range(i,len(lines),n+1)]
def polish(p,gate):
    n=len(p)
    q=p.copy()
    # Pure continuous relaxation from a fixed proposed topology, no reference geometry or new seeds.
    q,it,(a,b)=optimize(q,gate+.045,500)
    q[:,:2]-=.0225
    q,it2,(loss,peak)=optimize(q,gate,680)
    cert,ps,z=exact(q)
    return dict(certificate=cert,routes=ps,final_overlap=loss,peak=peak,iterations=(it,it2)),z
def trial(job):
    n,gate,t,swap,output,exe=job
    arm={0:"noswap",1:"exchange",2:"local_only"}[swap]
    tag=f'{n}_{t}_{arm}'
    path=output/f'{tag}.raw'
    subprocess.run([str(exe),str(n),format(gate,'.17g'),str(t),str(swap),str(SWEEPS),str(path)],check=True)
    stats,states=read_archive(path,n);res=[];best=(9e5,None)
    for (value,signature,bath,step),p in states:
        p[:,:2]*=gate
        e0=residual(p.ravel(),gate)[0]
        if abs(e0-float(value))>1.e-10:raise ValueError((e0,value))
        row,z=polish(p,gate)
        row.update(seed_overlap=e0,signature=signature,bath=int(bath),step=int(step))
        res.append(row)
        if row['certificate'] is not None and row['certificate']<best[0]:best=(row['certificate'],z.copy())
    stats.update(arm=arm,trial=t,pack_size=n,archive=res,
                 archive_sha=hashlib.sha256(path.read_bytes()).hexdigest())
    return stats,best
def search(n,gate,output,ntrials,exe,key):
    report=dict(configuration=key,N=n,gate=gate,runs=[],best={})
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for record,best in pool.map(trial,[(n,gate,j,swap,output,exe) for j in range(ntrials) for swap in range(2)]):
            arm=record['arm'];report['runs'].append(record)
            print(n,record['trial'],arm,best[0],record['swaps'],record['warm_to_cold_walkers'],flush=True)
            if best[1] is not None and best[0]<report['best'].get(arm,9e5):
                report['best'][arm]=best[0]
                save_rows(output/f'{arm}_best.csv',best[1])
            (output/'blind_receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('out',type=Path);p=a.parse_args()
    output=p.out.resolve();output.mkdir(parents=True,exist_ok=True)
    key=preflight(output)
    exe=output/'pressure_replica'
    subprocess.run(['g++','-O3','-std=c++17',str(ROOT/'pressure_replica.cpp'),'-o',str(exe)],check=True)
    search(18,GATE_18,output,TRIALS,exe,key)
if __name__=='__main__':main()
