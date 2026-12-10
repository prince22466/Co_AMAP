"""Open the analytic contacts in filled bands and verify the resulting CSV groups."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
import json
from pathlib import Path

import numpy as np

from autoresearch.common.geometry import save_candidates
from autoresearch.common.polish import add_clearance, decimal_rows, normalize, spans
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.seam_refill import load
from autoresearch.temp5.setup import targets


def verify(job):
    n, profile, box, label, pose = job
    prepared = add_clearance(normalize(pose))
    if prepared is None:
        raise ValueError(f'Could not open contacts at n={n}, {profile}/{label}')
    rows = list(decimal_rows(prepared))
    checks = evaluate_transports(len(pose),rows)
    return n,profile,box,label,rows,checks


def run(args):
    specs = {int(row['n']):row for row in targets()}
    queue = []
    for root in args.inputs:
        for n in args.sizes:
            path = root/f'seeds_{n}.txt'
            poses = sorted(load(path),key=lambda p:(-len(p[2]),max(spans(p[2]))))
            seen = set()
            for box,label,pose in poses:
                digits = np.rint(pose/1e-6).astype(int)
                signature = digits[np.lexsort(digits.T)].tobytes()
                if signature not in seen:
                    queue.append((n,root.name,box,label,pose))
                    seen.add(signature)
                if len(seen)>=args.limit:
                    break
    args.output.mkdir(parents=True,exist_ok=False)
    best = {}
    gains = {}
    audit = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n,profile,box,label,rows,checks in pool.map(verify,queue):
            count = len(rows)
            values = [item['side'] for item in checks.values()]
            side = max(map(Decimal,values)) if all(values) else None
            goal = Decimal(specs[n]['published_side'])
            audit.append(dict(n=n,count=count,profile=profile,box=box,label=label,checks=checks,
                              target_met=n==count and side is not None and side<=goal))
            if side is None or ((n,count) in best and best[n,count]<=side):
                continue
            best[n,count] = side
            stem = 'closest' if n==count else 'partial'
            save_candidates(args.output/f'{stem}_{n}_{count}.csv',{count:rows})
            if n==count and side<Decimal(specs[n]['incumbent_side']):
                gains[n] = rows
            print(f'n={n}: verified {count} squares at {side}',flush=True)
    if gains:
        save_candidates(args.output/'verified_improvements.csv',gains)
    (args.output/'result.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('inputs',type=Path,nargs='+')
    parser.add_argument('--sizes',nargs='+',type=int,default=[456,738,794])
    parser.add_argument('--limit',type=int,default=2)
    parser.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    if min(args.limit,args.workers)<1:
        parser.error('Use positive candidate and worker counts')
    run(args)
