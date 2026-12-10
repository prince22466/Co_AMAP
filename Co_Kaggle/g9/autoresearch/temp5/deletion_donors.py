"""Remove a loaded tile from full packings and check the new insertion donors."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal
import json
from pathlib import Path

import numpy as np

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, normalize
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.refit import float_side, refine
from autoresearch.temp5.setup import ROOT, targets
from autoresearch.temp5.wade_hopper import delete_and_compact, initialize_worker, width


def repair(job):
    n, label, index, donor, target, library = job
    before = width(donor)
    _, safe = float_side(donor)
    details, polished, _ = refine(library,(n-1,label,index),donor,target,target)
    if polished is not None and (safe is None or width(polished)<width(safe)):
        safe = polished
    checks = evaluate_transports(n-1,list(decimal_rows(safe))) if safe is not None else None
    scales = [item['side'] for item in checks.values()] if checks else []
    side = max(map(Decimal,scales)) if scales and all(scales) else None
    return n,label,index,safe,dict(before=before,residual=details[3],additional_lps=details[-1],
                                  side=str(side) if side else None,checks=checks)


def main(args):
    specs = {int(row['n']):row for row in targets()}
    sources = [ROOT/'incumbent.csv',*args.sources]
    mode = {n:float(specs[n]['published_side'])-6e-7 for n in args.sizes}
    available = [(n,path,np.asarray(rows,dtype=float)) for path in sources for n,rows in groups(path) if n in mode]
    args.output.mkdir(parents=True,exist_ok=False)
    reports = []
    fitted = []
    best = {}
    suitable = []
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize_worker) as pool:
        jobs = []
        for n,path,pose in available:
            limit = float(specs[n]['incumbent_side'])
            label = path.stem
            jobs.append(pool.submit(delete_and_compact,(n-1,label,normalize(pose),limit,args.removals,args.refits)))
        repairs = []
        for done in as_completed(jobs):
            partial,label,trials,retained,seconds = done.result()
            n = partial+1
            reports.append(dict(n=n,source=label,seconds=seconds,trials=trials))
            print(f'n={n} {label}: {len(trials)} removal starts, {len(retained)} refits',flush=True)
            for index,(name,donor) in enumerate(retained):
                repairs.append(pool.submit(repair,(n,name,index,donor,mode[n],args.library.resolve())))
        for done in as_completed(repairs):
            n,label,index,pose,record = done.result()
            fitted.append(dict(n=n,source=label,index=index,**record))
            if record['side'] is None:
                continue
            rows = list(decimal_rows(pose))
            side = Decimal(record['side'])
            if n not in best or side<best[n][0]:
                best[n] = side,label
                save_candidates(args.output/f'best_partial_{n}.csv',{n-1:rows})
            if side<Decimal(str(mode[n])):
                path = args.output/f'donor_{n}_{label}.csv'
                save_candidates(path,{n-1:rows})
                suitable.append(path.as_posix())
    output = dict(removals=reports,refits=fitted,eligible=suitable,
                  best={n:dict(side=str(side),source=label) for n,(side,label) in best.items()})
    (args.output/'result.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sources',type=Path,nargs='*',default=[])
    parser.add_argument('--sizes',nargs='+',type=int,choices=(456,738,794),default=[456,738,794])
    parser.add_argument('--removals',type=int,default=16)
    parser.add_argument('--refits',type=int,default=4)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--library',type=Path,default=ROOT/'grow_energy.dll')
    args = parser.parse_args()
    if min(args.removals,args.refits,args.workers)<=0:
        parser.error('Use positive removal, refit, and worker counts')
    main(args)
