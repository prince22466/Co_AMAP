"""Verify the complete and one-short layouts saved by the diagonal weld search."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
import json
from pathlib import Path

from autoresearch.common.geometry import save_candidates
from autoresearch.common.polish import decimal_rows, normalize
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.refit import load_bank
from autoresearch.temp5.setup import targets


def verify(job):
    n, label, pose = job
    coords = list(decimal_rows(normalize(pose)))
    checks = evaluate_transports(len(pose), coords)
    sides = [result['side'] for result in checks.values()]
    best_side = max(map(Decimal, sides)) if all(sides) else None
    return n, label, len(pose), coords, checks, best_side


def run(args):
    specs = {int(row['n']): row for row in targets()}
    jobs = []
    for n in args.sizes:
        eligible = {n: 0, n - 1: 0}
        for label, pose in load_bank(n, args.input / f'{args.profile}_{n}'):
            count = len(pose)
            if count in eligible and eligible[count] < args.limit:
                jobs.append((n, label, pose))
                eligible[count] += 1
    args.output.mkdir(parents=True, exist_ok=False)
    summaries = []
    best = {}
    gains = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, label, count, coords, checks, side in pool.map(verify, jobs):
            target = Decimal(specs[n]['published_side'])
            summaries.append({'n': n, 'label': label, 'count': count, 'checks': checks,
                              'acceptance_side': str(side) if side else None,
                              'target_met': count == n and side is not None and side <= target})
            if side is None or ((n, count) in best and best[n, count] <= side):
                continue
            best[n, count] = side
            stem = 'closest' if n == count else 'partial'
            save_candidates(args.output / f'{stem}_{n}.csv', {count: coords})
            if count == n and side < Decimal(specs[n]['incumbent_side']):
                gains[n] = coords
    if gains:
        save_candidates(args.output / 'verified_improvements.csv', gains)
    (args.output / 'result.json').write_text(json.dumps(summaries, indent=2) + '\n', encoding='utf-8')
    for (n, count), side in sorted(best.items()):
        print(f'n={n}: checked {count}-square side {side}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--profile', default='warm')
    parser.add_argument('--sizes', type=int, nargs='+', default=(367, 456, 738, 794))
    parser.add_argument('--limit', type=int, default=3)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if min(args.limit, args.workers) < 1:
        parser.error('candidate limit and worker count must be positive')
    run(args)
