"""Screen cached portfolios for short sides, including rigid rotations."""
import csv
import hashlib
import io
import json
import math
import zipfile
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path

import numpy as np

from autoresearch.common.geometry import SIZES, grid_side, groups, save_candidates
from autoresearch.common.score_official import file_hash, load_sides, score_from_lengths
from autoresearch.temp6.screen import orientation

OUT = Path(__file__).resolve().parent
OLD = OUT.parent / 'temp5'
ROOT = OUT.parents[1]
BASE = ROOT / 'submissions/submission_12.csv'
OUTPUT = OUT / 'offers'
EPS = 1e-12


def baseline():
    ref = OLD / 'submission_11'
    receipt = json.loads((ref / 'result.json').read_bytes())
    delta = json.loads((OUT.parent / 'temp6/receipt.json').read_bytes())
    details = ref / 'submission_details.csv'
    assert file_hash(details) == receipt['sides_sha256']
    assert receipt['sha256'] == delta['baseline_sha256'] and not receipt['rejected']
    assert file_hash(BASE) == delta['sha256']
    lengths = load_sides(details)
    for key, change in delta['changes'].items():
        assert lengths[int(key)] == change['previous']
        lengths[int(key)] = change['checks']['decimal']['side']
    assert score_from_lengths(lengths) == delta['score']
    return lengths


def layouts(path):
    with ExitStack() as stack:
        if path.suffix == '.zip':
            archive = stack.enter_context(zipfile.ZipFile(path))
            stream = io.TextIOWrapper(archive.open('public_frontier_packings.csv'), encoding='utf-8-sig')
        else:
            stream = path.open(encoding='utf-8-sig', newline='')
        reader = csv.DictReader(stack.enter_context(stream))
        seen = set()
        for n, block in groupby(reader, lambda r: int(r['n'])):
            ordered = sorted(block, key=lambda r: int(r['square_id']))
            if n in seen or [int(r['square_id']) for r in ordered] != list(range(n)):
                raise ValueError(f'Invalid group in {path} at {n}')
            seen.add(n)
            yield n, [tuple(r[k] for k in ('x', 'y', 'angle')) for r in ordered]


def screen():
    lengths = baseline()
    sides = {n: float(lengths[n] or grid_side(n)) for n in SIZES}
    published = {}
    for line in (ROOT / 'competition_material/pusblished_scores.txt').read_text(encoding='utf-8-sig').splitlines():
        fields = line.split()
        if fields and fields[0].isdigit():
            published[int(fields[0])] = float(fields[1])
    paths = [BASE, OLD/'hopper_v131/submission.csv', *sorted((OLD/'dec10_public').glob('*.download')),
             *sorted((OLD/'dec10_morning_public').glob('*.csv')), OLD/'dec10_nevska_archive/explorer_v20.zip']
    OUTPUT.mkdir(exist_ok=True)
    best = {}
    cache = {}
    with (OUT/'screen.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source', 'n', 'incumbent', 'published', 'raw', 'rotated', 'angle', 'duplicate'])
        for path in paths:
            source = path.relative_to(ROOT).as_posix()
            for n, rows in layouts(path):
                digest = hashlib.sha256(repr(rows).encode()).digest()
                key = n, digest
                duplicate = key in cache
                if not duplicate:
                    cache[key] = orientation(rows)
                raw, rotated, angle = cache[key]
                writer.writerow([source, n, sides[n], published.get(n), raw, rotated, angle, duplicate])
                if duplicate:
                    continue
                for method, side in [('raw', raw), ('rotation', rotated)]:
                    if method == 'rotation' and rotated >= raw - EPS:
                        continue
                    if side >= best.get((n, method), {}).get('side', sides[n]) - EPS:
                        continue
                    candidate = rows
                    if method == 'rotation':
                        x, y, a = np.asarray(rows, float).T
                        centers = (x + 1j*y) * np.exp(1j*angle) * (1+1e-13)
                        candidate = list(zip(map(str, centers.real), map(str, centers.imag), map(str, a+angle)))
                    save_candidates(OUTPUT/f'{n}_{method}.csv', {n: candidate})
                    best[n, method] = dict(n=n, method=method, source=source, side=side,
                                           previous=sides[n], published=published.get(n),
                                           estimated_gain=(sides[n]-side)/math.sqrt(n))
            print(source, len(cache), len(best), flush=True)
    offers = sorted(best.values(), key=lambda o: -o['estimated_gain'])
    (OUT/'offers.json').write_text(json.dumps(offers, indent=2))


if __name__ == '__main__':
    screen()
