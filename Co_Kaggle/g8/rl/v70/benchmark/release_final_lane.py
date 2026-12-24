"""Use the first freed full-pair slot for the already-declared fourth case, without reading scores."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from run import writeout
from terminal import sha
from pair_terminal import compare

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root','repo','notebook','lock'):parser.add_argument('--'+key,type=Path,required=True)
    arg=parser.parse_args(); root,repo,nb,lock=(getattr(arg,k).resolve() for k in ('root','repo','notebook','lock'))
    plan=json.loads((root/'queue_plan.json').read_text()); ext=json.loads((root/'lane_extension_plan.json').read_text())
    freeze=json.loads(lock.read_text()); case=plan['cases_in_fixed_order'][3]
    assert plan['frozen']==freeze and freeze['v70_sha256']==sha(nb) and freeze['panel_sha256']==sha(HERE/'panel.json')
    assert all(sha(HERE/k)==v for k,v in plan['bench_and_queue_sources'].items())
    assert ext['total_simulator_process_cap']==3 and ext['cells_and_owners']['4']['case']==case
    # Finished markers only, never inspect earlier scores before committing the slot.
    if not all((root/f'case2/terminal-vs{v}.json').is_file() for v in (67,68)):
        raise SystemExit('A scheduled pair must actually release this lane')
    out=root/'case4'; out.mkdir()  # Original runner also uses exclusive mkdir; only one owner.
    decision={'recorded_utc':datetime.now(timezone.utc).isoformat(),'trigger':'Two whole-pair terminal receipts exist for case2. Numerical contents uninspected.',
              'case':case,'previous_owner':'original serial scheduler after case1','new_owner':'released case2 slot',
              'duplicate_prevention':'Atomic original directory; original scheduler declines before starting another simulator.',
              'complete_aggregation':'Unchanged; expand_locked_queue.py collects all four verified pairs in original order.',
              'freeze_sha256':sha(lock),'queue_sha256':sha(root/'queue_plan.json'),'previous_lane_plan_sha256':sha(root/'lane_extension_plan.json'),
              'runner_sha256':sha(Path(__file__)),'max_simulator_processes':3}
    writeout(root/'last_lane_schedule.json',decision);writeout(out/'lane_owner.json',decision)
    env=dict(os.environ,PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',
             OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR=str(out/'mpl-cache'))
    def step(v):
        folder=out/f'v{v}'
        cmd=[sys.executable,'-u',str(HERE/'terminal.py'),'--repo',str(repo),'--case',case,'--phase','holdout','--lock',str(lock),'--version',str(v),'--out',str(folder)]
        if v==68:cmd+=['--shadow67']
        if v==70:cmd+=['--notebook',str(nb)]
        with (out/f'v{v}.log').open('x') as log:
            subprocess.run(cmd,check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
        return folder/'receipt.json'
    try:
        base=step(68); other=step(67) if not json.loads(base.read_text())['shadow_67']['all_steps_exact'] else base; new=step(70)
        for v,r in ((67,other),(68,base)):writeout(out/f'terminal-vs{v}.json', compare(r,new))
    except BaseException as e:
        writeout(out/'infrastructure_error.json',{'error':repr(e),'note':'Incomplete case is not a result.'});raise


if __name__=='__main__':main()
