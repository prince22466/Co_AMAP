"""Verify the pinned Temp 5 groups in downloaded public portfolios."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal
import json
from pathlib import Path

import numpy as np

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.score_official import file_hash
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.band_alignment import match
from autoresearch.temp5.setup import ROOT, targets


def audit(job):
    source,n,rows,reference,target = job
    checks = evaluate_transports(n,rows)
    values = [entry['side'] for entry in checks.values()]
    verified = max(map(Decimal,values)) if all(values) else None
    box = float(target)
    candidate = recenter(np.asarray(rows,float),box)
    incumbent = recenter(np.asarray(reference,float),box)
    cost,_,_,_,close,close_tilted,tilted_pairs = match(candidate,incumbent,box)
    result = dict(source=source,n=n,checks=checks,side=str(verified) if verified is not None else None,
                  target_met=verified is not None and verified<=target,close_pairs=close,
                  close_tilted_pairs=close_tilted,tilted_pairs=tilted_pairs,alignment_cost=cost)
    return result,rows,verified


def run(args):
    specs = {int(row['n']):row for row in targets() if int(row['n']) in args.sizes}
    references = dict(groups(ROOT/'incumbent.csv'))
    args.output.mkdir(parents=True,exist_ok=False)
    examined = []
    files = []
    winners = {}
    jobs = []
    best = {n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    for path in args.paths:
        contents = {n:rows for n,rows in groups(path) if n in specs}
        files.append(dict(path=path.as_posix(),sha256=file_hash(path),sizes=sorted(contents)))
        for n,rows in contents.items():
            jobs.append((path.name,n,rows,references[n],Decimal(specs[n]['published_side'])))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(audit,job) for job in jobs]):
            outcome,rows,side = future.result()
            n = outcome['n']
            examined.append(outcome)
            if side is None:
                print(f"{outcome['source']} n={n}: rejected",flush=True)
                continue
            save_candidates(args.output/f"closest_{n}_{Path(outcome['source']).stem}.csv",{n:rows})
            if float(side)<float(best[n]) or side<=Decimal(specs[n]['published_side'])<best[n]:
                best[n] = side
                winners[n] = rows
                save_candidates(args.output/'verified_improvements.csv',winners)
            print(f"{outcome['source']} n={n}: {side:.12f}, "
                  f"{outcome['close_tilted_pairs']}/{outcome['tilted_pairs']} close tilted pairs",flush=True)
    result = dict(files=files,groups=sorted(examined,key=lambda item:(item['source'],item['n'])),
                  best={n:str(v) for n,v in best.items()})
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('paths',nargs='+',type=Path)
    parser.add_argument('--sizes',nargs='+',choices=(367,456,491,738,794),default=[456,738,794],type=int)
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    if args.workers<=0:
        parser.error('Use a positive worker count')
    run(args)
