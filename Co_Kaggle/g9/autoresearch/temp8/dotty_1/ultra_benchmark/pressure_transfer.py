"""One preregistered transfer target: n20, conditional on the sealed n18 result."""
import argparse,hashlib,json, subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from autoresearch.temp8.dotty_1.ultra_benchmark.pressure_replica import trial,ROOT,GATE_18,TRIALS
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import save_rows
from autoresearch.temp8.dotty_1.ultra_benchmark.disjunctive import multiroute
from autoresearch.common.geometry import groups
import numpy as np
def main():
    pa=argparse.ArgumentParser(description=__doc__);pa.add_argument('witness_dir',type=Path);pa.add_argument('out',type=Path);a=pa.parse_args()
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    b=a.witness_dir/'blind_receipt.json';r=json.loads(b.read_bytes())
    # Only the successful no-swap generator may transfer. Its previous
    # exchange comparison did not support promoting the swap option.
    n,rows=next(groups(a.witness_dir/'noswap_best.csv'))
    side=multiroute(np.asarray(rows,float))
    assert n==18 and len(r['runs'])==2*TRIALS and all(v['side'] and float(v['side'])<=GATE_18 for v in side.values())
    assert r['best']['noswap']<=GATE_18
    exe=a.out/'pressure_replica'
    subprocess.run(['g++','-O3','-std=c++17',str(ROOT/'pressure_replica.cpp'),'-o',str(exe)],check=True)
    gate=4.995; H=hashlib.sha256(b.read_bytes()).hexdigest()
    d=dict(blind_n18_sha=H,known_n18_side=r['best']['noswap'],target_n20_grid_fallback=5.,box_trial=gate,
           protocol='8 matched starts; accepted reversible shears vs replace each with a local move; no replica swaps in either',
           best={},runs=[])
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for record,best in pool.map(trial,[(20,gate,j,swap,a.out,exe) for j in range(TRIALS) for swap in (0,2)]):
            arm=record['arm'];d['runs'].append(record)
            print(record['trial'],arm,best[0],flush=True)
            if best[1] is not None and best[0]<d['best'].get(arm,9e5):
                d['best'][arm]=best[0]
                save_rows(a.out/f'{arm}_best.csv',best[1])
            (a.out/'receipt.json').write_text(json.dumps(d,indent=2)+'\n')
    winner=min(d['best'],key=d['best'].get)
    if d['best'][winner]<5-1e-8:
        (a.out/'offer_20.csv').write_bytes((a.out/f'{winner}_best.csv').read_bytes())
if __name__=='__main__':main()
