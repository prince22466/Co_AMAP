"""Fresh V70 repair acceptance: all four primary cells and separate hot-dry stress."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version,PackageNotFoundError
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from terminal import sha
from run import writeout
from pair_terminal import compare

HERE=Path(__file__).resolve().parent
SOURCES=('run.py','terminal.py','pair_terminal.py','audit.py','room_audit.py','service_capture.py','service_compare.py','compare.py','queue_fresh.py')
REGISTERED=('panel.json','manifest.json','ACCEPTANCE.md','register_panel.py')


def check(condition,msg):
    if not condition:raise ValueError(msg)


def registered():
    lock=json.loads((HERE/'lock.json').read_text())
    actual={p:sha(HERE/p) for p in REGISTERED}
    check(lock['hashes']==actual,'predeclared registration changed')
    return actual


def environment():
    locked=json.loads((HERE/'environment.json').read_text())
    check(platform.python_version()==locked['python'] and platform.system()==locked['system'],'different Python or platform')
    for p,r in locked['official_requirements'].items():
        try:installed=version(p)
        except PackageNotFoundError:installed=None
        check(installed==r['installed'],f'package {p} differs from preregistered environment')
    return sha(HERE/'environment.json')


def candidate_lock(nb):
    manifest=json.loads((HERE/'manifest.json').read_text())
    regs=registered(); e=environment()
    check(manifest['environment_sha256']==e,'environment differs from registration')
    return {'v70_sha256':sha(nb),'panel_sha256':regs['panel.json'],'manifest_sha256':regs['manifest.json'],
            'registered_lock_sha256':sha(HERE/'lock.json'),'environment_sha256':e,'benchmark_sha256':sha(HERE/'run.py'),
            'v67_sha256':manifest['baseline_hashes']['v67_sha256'],'v68_sha256':manifest['baseline_hashes']['v68_sha256'],
            'frozen_sources':{p:sha(HERE/p) for p in SOURCES}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path);parser.add_argument('--notebook',required=True,type=Path)
    parser.add_argument('--root',type=Path);parser.add_argument('--lock',required=True,type=Path)
    parser.add_argument('--create-lock',action='store_true',help='Only after root selects exact corrected notebook; no simulator calls')
    parser.add_argument('--workers',type=int,choices=[1,2,3],default=1)
    args=parser.parse_args()
    args.notebook=args.notebook.resolve();args.lock=args.lock.resolve()
    identity=candidate_lock(args.notebook)
    if args.create_lock:
        check(not args.lock.exists(),'immutable lock already exists')
        with args.lock.open('x') as out:out.write(json.dumps({**identity,'registered_at':datetime.now(timezone.utc).isoformat(),'scope':'One diagnostic-tested corrected notebook. No tuning on this panel.'},indent=2,sort_keys=True)+'\n')
        print('Candidate lock created; no simulation:',sha(args.lock));return
    check(args.repo is not None and args.root is not None,'repo and root required')
    args.repo,args.root=args.repo.resolve(),args.root.resolve()
    lock=json.loads(args.lock.read_text())
    check(all(lock[k]==v for k,v in identity.items()),'supplied candidate/registered/environment/runner lock differs')
    panel=json.loads((HERE/'panel.json').read_text())
    plan=[(phase,i,scenario) for phase in ('holdout','stress') for i,scenario in enumerate(panel[phase],1)]
    check(len(panel['holdout'])==4 and len(panel['stress'])==1 and len({c for _,_,c in plan})==5,'wrong locked panel')
    args.root.mkdir(parents=True,exist_ok=False)
    writeout(args.root/'queue_plan.json',{'freeze':lock,'lock_sha256':sha(args.lock),'workers':args.workers,'fixed_cells':plan,
             'arm_order':'V68+byte-exact V67 independent shadow; V67 separate reset iff unequal; V70; no dropping/swapping; report stress separately.'})
    env=dict(os.environ,PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',
             OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLBACKEND='Agg')
    def execute(cell):
        phase,i,scenario=cell; d=args.root/f'{phase}-{i}';d.mkdir()
        def step(v):
            out=d/f'v{v}'
            cmd=[sys.executable,'-u',str(HERE/'terminal.py'),'--repo',str(args.repo),'--phase',phase,
                  '--case',scenario,'--lock',str(args.lock),'--version',str(v),'--out',str(out)]
            if v==68:cmd+=['--shadow67']
            if v==70:cmd+=['--notebook',str(args.notebook)]
            with (d/f'v{v}.log').open('x') as logfile:
                subprocess.run(cmd,check=True,stdout=logfile,stderr=subprocess.STDOUT,env={**env,'MPLCONFIGDIR':str(d/'mpl-cache')})
            return out/'receipt.json'
        try:
            a=step(68)
            b=step(67) if not json.loads(a.read_text())['shadow_67']['all_steps_exact'] else a
            c=step(70)
            for v,ref in [(67,b),(68,a)]:writeout(d/f'terminal-vs{v}.json',compare(ref,c))
            return (phase,[a,c]+([b] if b!=a else []))
        except BaseException as e:
            writeout(d/'infrastructure_error.json',{'error':repr(e),'note':'Incomplete case is not a result.'});raise
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(execute,cell) for cell in plan]
        cells=[future.result() for future in futures]
    outputs={}
    for phase in ('holdout','stress'):
        files=[f for p,paths in cells if p==phase for f in paths]
        report=args.root/f'{phase}-comparison.json'
        subprocess.run([sys.executable,str(HERE/'compare.py'),'--phase',phase,'--out',str(report),*map(str,files)],check=True,env=env)
        outputs[phase]=json.loads(report.read_text())
    final={'completed_utc':datetime.now(timezone.utc).isoformat(),'candidate':lock['v70_sha256'],
           'complete_primary_and_stress':True,'holdout_comparison_sha256':sha(args.root/'holdout-comparison.json'),
           'stress_comparison_sha256':sha(args.root/'stress-comparison.json'),
           'passes_primary_score_and_global_safety_gate':outputs['holdout']['passes_local_holdout_target'],
           'passes_stronger_primary_per_room_peak_gate':outputs['holdout']['passes_stronger_per_room_peak_gate'],
           'passes_separate_hot_dry_stress_gate':outputs['stress']['passes_separate_stress']}
    final['passes_all_fresh_local_evidence']=all(v for k,v in final.items() if k.startswith('passes_'))
    writeout(args.root/'complete.json',final)
    print(json.dumps(final,indent=2))


if __name__=='__main__':main()
