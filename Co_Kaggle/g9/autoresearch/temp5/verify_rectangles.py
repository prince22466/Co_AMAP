"""Verify native rectangular compositions at their actual tile counts."""

import argparse
from decimal import Decimal
import json
from pathlib import Path

from autoresearch.common.geometry import save_candidates
from autoresearch.common.polish import decimal_rows
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.seam_refill import load
from autoresearch.temp5.setup import targets


def run(sources, sizes=None):
    for source in sources:
        summary = []
        improvements = {}
        for row in targets():
            n = int(row['n'])
            if sizes is not None and n not in sizes:
                continue
            box,_,pose = next(load(source/f'seeds_{n}.txt'))
            count = len(pose)
            coords = list(decimal_rows(pose))
            checks = evaluate_transports(count,coords)
            values = [checks[k]['side'] for k in ('decimal','float64_round_trip')]
            side = max(map(Decimal,values)) if all(values) else None
            goal = Decimal(row['published_side'])
            incumbent = Decimal(row['incumbent_side'])
            if count==n and side is not None:
                save_candidates(source/f'closest_{n}_native.csv',{n:coords})
                if side<incumbent:
                    improvements[n] = coords
            summary.append({'n':n,'count':count,'searched_box':box,'checks':checks,
                            'at_published_box':side is not None and side<=goal,
                            'target_met':count==n and side is not None and side<=goal})
            print(source.name,n,count,str(side),flush=True)
        if improvements:
            save_candidates(source/'verified_improvements.csv',improvements)
        (source/'verification.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources',nargs='+',type=Path)
    parser.add_argument('--sizes',nargs='+',type=int)
    args = parser.parse_args()
    run(args.sources,args.sizes)
