"""Add two fixed, nonoverlapping lanes to a live single-lane four-case queue.

Only for the first V70 benchmark: the original worker owns cells 1 and 4.
Reserve cells 2 and 3 with atomic mkdir before any solver jobs can duplicate
them. The original fresh-dir guard will decline these reserved cells (normal
coordinator-level FileExistsError, before any simulator starts). This script is
the authoritative final collector and uses the original audited comparator.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from terminal import sha
from run import writeout
from pair_terminal import compare

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('root','repo','notebook','lock','wait2','wait3'):
        parser.add_argument('--'+k,required=True,type=Path)
    a=parser.parse_args()
    root,repo,nb,lock,w2,w3=(getattr(a,k).resolve() for k in ('root','repo','notebook','lock','wait2','wait3'))
    plan=json.loads((root/'queue_plan.json').read_text())
    freeze=json.loads(lock.read_text()); panel_path=HERE/'panel.json'
    if (len(plan['cases_in_fixed_order'])!=4 or plan['workers']!=1
        or plan['frozen']!=freeze or sha(nb)!=freeze['v70_sha256']
        or sha(panel_path)!=freeze['panel_sha256'] or sha(HERE/'environment.json')!=freeze['environment_sha256']
        or any(sha(HERE/k)!=v for k,v in plan['bench_and_queue_sources'].items())):
        raise SystemExit('Mismatched immutable candidate, panel, environment, runner or initial queue')
    cases=plan['cases_in_fixed_order']
    if not (root/'case1/v68/progress.json').is_file():
        raise SystemExit('Activation requires a live, owned first case')
    # Never inspect any holdout score before declaring ownership and full plan.
    if any((root/f'case{i}').exists() for i in (2,3,4)):
        raise SystemExit('Later cell already taken. Do not start a duplicate.')
    started=datetime.now(timezone.utc).isoformat()
    addition={'recorded_utc':started,'initial_queue_plan_sha256':sha(root/'queue_plan.json'),
              'freeze_sha256':sha(lock),'supplemental_scheduler_sha256':sha(Path(__file__)),
              'source_hashes_unchanged':plan['bench_and_queue_sources'],'total_simulator_process_cap':3,
              'cells_and_owners':{str(i):{'case':c,'owner':('original' if i in (1,4) else 'supplemental'),
                  'start_condition':{1:'already running',2:'completed public development V68 Phoenix2',3:'completed public development V68 Atlanta4',4:'original cell 1 finishes and exclusive claims skip 2,3'}[i]} for i,c in enumerate(cases,1)},
              'aggregation':'All original four cases in original manifest order, one immutable controller, same source and gate. No early numerical rule.',
              'expected_original_coordinator_status':'Cells 2 and 3 intentionally rejected by original atomic fresh-directory guard before invoking any solver. Its eventual coordinator exception is expected; supplemental collector writes the single full comparison.'}
    writeout(root/'lane_extension_plan.json',addition)
    for i in (2,3):
        folder=root/f'case{i}';folder.mkdir()
        writeout(folder/'lane_owner.json',{'owner':'supplemental','case':cases[i-1],'frozen':freeze['v70_sha256'],'plan':sha(root/'lane_extension_plan.json')})
    env=dict(os.environ,PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLBACKEND='Agg')
    def extra(i,wait_receipt,expected_dev):
        d=root/f'case{i}';c=cases[i-1]
        try:
            while not wait_receipt.is_file(): time.sleep(8)
            release=json.loads(wait_receipt.read_text())
            if not (release['phase']=='dev' and release['scenario']==expected_dev and release['full_episode'] and release['steps']==8640):
                raise ValueError('The reserved development slot has not been released')
            def step(v):
                out=d/f'v{v}'
                cmd=[sys.executable,'-u',str(HERE/'terminal.py'),'--repo',str(repo),'--case',c,'--phase','holdout','--lock',str(lock),'--version',str(v),'--out',str(out)]
                if v==68:cmd += ['--shadow67']
                if v==70:cmd += ['--notebook',str(nb)]
                with (d/f'v{v}.log').open('x') as log:
                    subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT,env={**env,'MPLCONFIGDIR':str(d/'mpl-cache')})
                return out/'receipt.json'
            base=step(68)
            b67=step(67) if not json.loads(base.read_text())['shadow_67']['all_steps_exact'] else base
            new=step(70)
            for v,ref in [(67,b67),(68,base)]:writeout(d/f'terminal-vs{v}.json',compare(ref,new))
        except BaseException as e:
            writeout(d/'infrastructure_error.json',{'error':repr(e),'note':'No incomplete case is valid.'});raise
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(extra,2,w2,'building_train_2/phoenix_6'),pool.submit(extra,3,w3,'building_train_4/atlanta_5')]
        for future in futures:future.result()
    while not all((root/f'case{i}/terminal-vs68.json').is_file() and (root/f'case{i}/terminal-vs67.json').is_file() for i in range(1,5)):time.sleep(10)
    receipts=[p for i in range(1,5) for v in (67,68,70) if (p:=root/f'case{i}/v{v}/receipt.json').is_file()]
    subprocess.run([sys.executable,str(HERE/'compare.py'),'--phase','holdout','--out',str(root/'comparison.json'),*map(str,receipts)],check=True,env=env)
    writeout(root/'complete.json',{'completed_utc':datetime.now(timezone.utc).isoformat(),'frozen':sha(nb),'comparison_sha256':sha(root/'comparison.json'),'actual_completions':[str(p.relative_to(root)) for p in receipts]})
    print('All four complete and independently audited:',root/'comparison.json')


if __name__=='__main__':main()
