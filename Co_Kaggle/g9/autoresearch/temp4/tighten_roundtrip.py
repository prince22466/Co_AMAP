"""Check precision-level packing gains after float64 CSV transport."""

import argparse
import csv
import io
import json
from decimal import Decimal
from itertools import product
from pathlib import Path

import mpmath as mp
import pandas as pd

from autoresearch.common.geometry import HEADER, groups, save_candidates, write_rows
from autoresearch.common.score_official import file_hash, verify
from autoresearch.temp4.tighten_decimal import near_contacts, tighten_centers


PARSERS = {'decimal': None, 'float64_round_trip': 'round_trip', 'float64_default': 'default'}
CLEARANCES = ('1e-15', '1.8e-15', '2.4e-15', '3e-15', '3.8e-15', '4.4e-15')


def parse_as_floats(n, rows, precision):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(HEADER)
    write_rows(writer, n, rows)
    stream.seek(0)
    kwargs = {} if precision == 'default' else {'float_precision': precision}
    decoded = pd.read_csv(stream, **kwargs)
    return [tuple(row[k] for k in ('x', 'y', 'angle'))
            for row in csv.DictReader(io.StringIO(decoded.to_csv(index=False)))]


def evaluate_transports(n, rows):
    results = {}
    for label, precision in PARSERS.items():
        coords = rows if precision is None else parse_as_floats(n, rows, precision)
        _, score, side, reason = verify((n, coords))
        results[label] = {'side': side, 'score': score, 'reason': reason}
    return results


def center_extrema(points):
    extents = [(abs(mp.cos(a))+abs(mp.sin(a)))/2 for _, _, a in points]
    lo = [min(site[k]-h for site, h in zip(points, extents, strict=True)) for k in (0, 1)]
    hi = [max(site[k]+h for site, h in zip(points, extents, strict=True)) for k in (0, 1)]
    return lo, hi


def geometry_check(rows):
    points = [tuple(map(mp.mpf, row)) for row in rows]
    axes = [(mp.cos(a), mp.sin(a)) for _, _, a in points]
    margin = min((gap for *_, gap in near_contacts(points, axes)), default=mp.inf)
    lo, hi = center_extrema(points)
    return margin, max(upper-lower for lower, upper in zip(lo, hi, strict=True))


def run(args):
    n = args.n
    original = dict(groups(args.baseline))[n]
    baseline = evaluate_transports(n, original)
    failed = dict(groups(args.failed))[n]
    reproduction = evaluate_transports(n, failed)
    assert baseline['decimal']['side'] and baseline['float64_round_trip']['side']
    args.output.mkdir(parents=True, exist_ok=False)
    contenders = []
    trials = []
    with mp.workdps(80):
        points = [tuple(map(mp.mpf, row)) for row in original]
        axes = [(mp.cos(a), mp.sin(a)) for _, _, a in points]
        contacts = near_contacts(points, axes)
        for clearance in CLEARANCES:
            shifted, _ = tighten_centers(points, axes, contacts, mp.mpf('2e-12'), pair_clearance=clearance)
            lo, hi = center_extrema(shifted)
            middle_x, middle_y = ((a+b)/2 for a, b in zip(lo, hi, strict=True))
            for dx, dy in product(('-0.37', '0', '0.29'), repeat=2):
                move_x, move_y = mp.mpf(dx)-middle_x, mp.mpf(dy)-middle_y
                rows = [(repr(float(x+move_x)), repr(float(y+move_y)), row[2])
                        for (x, y, _), row in zip(shifted, original, strict=True)]
                profiles = {}
                for label in ('decimal', 'float64_round_trip', 'float64_default'):
                    incoming = rows if label == 'decimal' else parse_as_floats(n, rows, PARSERS[label])
                    profiles[label] = geometry_check(incoming)
                meta = {'clearance': clearance, 'center_offset': [dx, dy],
                        'minimum_gaps': {key: mp.nstr(gap, 18) for key, (gap, _) in profiles.items()},
                        'max_side': mp.nstr(max(side for _, side in profiles.values()), 55)}
                trials.append(meta)
                if all(gap > 0 for gap, _ in profiles.values()):
                    contenders.append((max(side for _, side in profiles.values()), len(trials)-1, rows))
            print(f'Tested clearance {clearance}', flush=True)

    checked = []
    accepted = None
    for _, index, rows in sorted(contenders)[:5]:
        results = evaluate_transports(n, rows)
        checked.append({'trial': index, 'v20': results})
        if all(result['side'] is not None for result in results.values()):
            previous = Decimal(baseline['float64_round_trip']['side'])
            if max(Decimal(result['side']) for result in results.values()) < previous:
                candidate = args.output / 'best_367.csv'
                save_candidates(candidate, {n: rows})
                assert dict(groups(candidate))[n] == rows
                accepted = {'trial': index, 'csv': candidate.as_posix(), 'sha256': file_hash(candidate),
                            'v20': results}
                break

    report = {'n': n, 'baseline': args.baseline.as_posix(), 'baseline_sha256': file_hash(args.baseline),
              'baseline_v20': baseline, 'rejected_submission': args.failed.as_posix(),
              'failed_sha256': file_hash(args.failed), 'reproduced_v20': reproduction,
              'trials': trials, 'v20_checked': checked, 'accepted': accepted}
    (args.output / 'result.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'baseline': baseline, 'reproduction': reproduction, 'trials': len(trials),
                      'geometrically_feasible_for_all_parsers': len(contenders), 'accepted': accepted}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('failed', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--n', type=int, default=367)
    run(parser.parse_args())
