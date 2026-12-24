"""Run a predeclared, frozen full panel. No score-based early termination or sample selection.

Fresh-output-only launch; do not invoke until the parent explicitly freezes the
candidate. One or two child processes, each with its own configured simulator.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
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
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--notebook', required=True, type=Path)
    parser.add_argument('--lock', required=True, type=Path)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--workers', type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    args.repo, args.notebook, args.lock, args.root = (x.resolve() for x in (args.repo, args.notebook, args.lock, args.root))
    panel_path = HERE / 'panel.json'
    panel = json.loads(panel_path.read_text())['holdout']
    lock = json.loads(args.lock.read_text())
    if not panel or lock['panel_sha256'] != sha(panel_path) or lock['v70_sha256'] != sha(args.notebook):
        raise SystemExit('Missing or inconsistent panel/notebook lock')
    args.root.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONHASHSEED='0', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMBA_NUM_THREADS='1', OMP_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', MPLBACKEND='Agg')
    writeout(args.root / 'queue_plan.json', {'frozen': lock, 'workers': args.workers, 'cases_in_fixed_order': panel,
                'bench_and_queue_sources': {p:sha(HERE / p) for p in ('run.py','terminal.py','pair_terminal.py','compare.py','audit.py','queue_holdout.py')},
                'policy_order': 'Independent V68+exact V67 shadow, V67 independent if shadow differs, then V70. Regardless of early numerical scores.'})
    def case_worker(item):
        i, case = item
        folder = args.root / f'case{i+1}'
        folder.mkdir()
        def step(v):
            out = folder / f'v{v}'
            cmd = [sys.executable, '-u', str(HERE / 'terminal.py'), '--repo', str(args.repo), '--case', case,
                   '--phase','holdout','--lock', str(args.lock), '--version', str(v), '--out', str(out)]
            if v == 68: cmd += ['--shadow67']
            if v == 70: cmd += ['--notebook', str(args.notebook)]
            with (folder / f'v{v}.log').open('x') as file:
                subprocess.run(cmd, check=True, stdout=file, stderr=subprocess.STDOUT, env=env)
            return out / 'receipt.json'
        base = step(68)
        other = None
        if not json.loads(base.read_text())['shadow_67']['all_steps_exact']:
            other = step(67)
        new = step(70)
        for v,ref in [(67,other or base),(68,base)]:
            writeout(folder / f'terminal-vs{v}.json', compare(ref,new))
        return [base, new] + ([other] if other else [])
    # Submit the complete cross panel, not just the first successful scenario;
    # neither controlling thread inspects transient scores or changes any model.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(case_worker, item) for item in enumerate(panel)]
        receipts = [p for future in futures for p in future.result()]
    subprocess.run([sys.executable, str(HERE/'compare.py'), '--phase','holdout','--out',
                    str(args.root/'comparison.json'), *map(str,receipts)],check=True,env=env)
    print(f"Completed all {len(panel)} locked cells. Results: {args.root/'comparison.json'}")


if __name__ == '__main__':
    main()
