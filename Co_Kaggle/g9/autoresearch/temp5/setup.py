"""Pin the five published-side targets and their verified incumbent layouts."""

import csv
from decimal import Decimal, localcontext
import json
from pathlib import Path

from autoresearch.common.certify_deltas import load_reference
from autoresearch.common.geometry import grid_side, save_candidates
from autoresearch.common.score_official import file_hash


ROOT = Path('autoresearch/temp5')
RECORDS = Path('autoresearch/common/records/2026-12-09')
BASELINE = Path('submissions/submission_9.csv')
SNAPSHOT = Path('competition_material/pusblished_scores.txt')


def reference():
    return load_reference(BASELINE, RECORDS / 'submission_9.json', RECORDS / 'submission_9_verified_sides.csv')


def targets():
    with (ROOT / 'targets.csv').open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


def setup():
    receipt, lengths, layouts = reference()
    lines = SNAPSHOT.read_text(encoding='utf-8-sig').splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith('n\tBest Side Length L\t'))
    published = list(csv.DictReader((line for line in lines[header:] if line.strip()), delimiter='\t'))
    ranked = []
    seen = set()
    with localcontext() as ctx:
        ctx.prec = 70
        for row in published:
            n = int(row['n'])
            if n in seen:
                raise ValueError(f'Duplicate published side for {n}')
            seen.add(n)
            side = Decimal(lengths[n] or grid_side(n))
            target = Decimal(row['Best Side Length L'])
            ranked.append(((side-target) / Decimal(n).sqrt(), n, side, target, row))
        ranked.sort(key=lambda row: (-row[0], row[1]))
    top = ranked[:5]
    with (ROOT / 'targets.csv').open('x', encoding='utf-8', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(('rank', 'n', 'incumbent_side', 'published_side', 'score_gap', 'team', 'published_utc'))
        for rank, (score, n, side, target, row) in enumerate(top, 1):
            writer.writerow((rank, n, side, target, score, row['TeamName'], row['DateSubmitted']))
    sizes = [row[1] for row in top]
    save_candidates(ROOT / 'incumbent.csv', {n: layouts[n] for n in sizes})
    save_candidates(ROOT / 'predecessors.csv', {n-1: layouts[n-1] for n in sizes if n-1 in layouts})
    (ROOT / 'published_targets.tsv').write_text(''.join(f'{n}\t{side}\n' for _, n, _, side, _ in top), encoding='ascii')
    manifest = {'baseline': BASELINE.as_posix(), 'baseline_sha256': receipt['sha256'],
                'source': SNAPSHOT.as_posix(), 'source_sha256': file_hash(SNAPSHOT), 'sizes': sizes,
                'ranking': 'largest (incumbent side minus published side) divided by sqrt(n)',
                'completion': 'v20 side at or below target from decimal CSV and after float64 CSV round trip'}
    (ROOT / 'config.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    for _, n, _, side, _ in top:
        print(f'n={n}: published side {side}')


if __name__ == '__main__':
    setup()
