"""Verify shorter layouts and audit the assembled portfolio from disk."""
import json
import math
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal

import numpy as np

from autoresearch.common.geometry import grid_side, groups, save_candidates
from autoresearch.common.polish import pair_geometry
from autoresearch.common.score_official import file_hash, score_from_lengths
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp7.screen import BASE, OUT, OUTPUT, baseline


def worst_side(checks):
    if all(v['side'] is not None for v in checks.values()):
        return max(Decimal(v['side']) for v in checks.values())
    return Decimal('Infinity')


def separate(rows):
    # Increase the center distances just enough to separate near contacts.
    points = np.asarray(rows, float)
    _, _, _, _, _, _, dot, _, support = pair_geometry(points, 1.45)
    clearance = 3e-14
    scale = max(1., np.max((support+clearance)/np.max(np.abs(dot), axis=1)))
    shifted = (points[:, :2]-points[:, :2].mean(axis=0))*scale
    return [(repr(float(x)), repr(float(y)), row[2]) for (x,y), row in zip(shifted, rows)]


def check_offer(job):
    offer, previous = job
    n = offer['n']
    rows = dict(groups(OUTPUT/f"{n}_{offer['method']}.csv"))[n]
    checks = evaluate_transports(n, rows)
    trials = {'as_saved': checks}
    if worst_side(checks) >= previous:
        rows = separate(rows)
        checks = evaluate_transports(n, rows)
        trials['separated'] = checks
    return offer, trials, checks, rows if worst_side(checks) < previous else None


def audit_group(job):
    n, rows = job
    return n, evaluate_transports(n, rows)


def run():
    lengths = baseline()
    previous_score = score_from_lengths(lengths)
    offers = json.loads((OUT/'offers.json').read_bytes())
    winners, trials = {}, []
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [(o, Decimal(lengths[o['n']] or grid_side(o['n']))) for o in offers]
        for offer, attempts, checks, rows in pool.map(check_offer, jobs):
            n = offer['n']
            trials.append(dict(offer=offer, attempts=attempts))
            if rows and (n not in winners or worst_side(checks) < worst_side(winners[n][1])):
                winners[n] = rows, checks, offer
            print(n, list(attempts), str(worst_side(checks))[:19], flush=True)
        (OUT/'checks.json').write_text(json.dumps(trials, indent=2))
        original = dict(groups(BASE))
        portfolio = {**original, **{n: v[0] for n, v in winners.items()}}
        path = OUT/'submission.csv'
        save_candidates(path, portfolio)
        saved = dict(groups(path))
        assert saved == portfolio
        assert {n for n, r in saved.items() if r != original.get(n)} == winners.keys()
        changes = {}
        for n, checks in pool.map(audit_group, [(n, saved[n]) for n in winners]):
            previous = Decimal(lengths[n] or grid_side(n))
            assert checks == winners[n][1] and worst_side(checks) < previous
            lengths[n] = checks['decimal']['side']
            changes[n] = dict(previous=str(previous), checks=checks, source=winners[n][2]['source'],
                              method=winners[n][2]['method'],
                              score_gain=float(previous-Decimal(lengths[n]))/math.sqrt(n))
    score = score_from_lengths(lengths)
    report = dict(official_metric_version=20, baseline_sha256=file_hash(BASE), sha256=file_hash(path),
                  previous_score=previous_score, score=score, gain=previous_score-score,
                  rows=sum(saved), submitted_groups=len(saved), changes=changes)
    (OUT/'receipt.json').write_text(json.dumps(report, indent=2))
    print(score, len(changes))


if __name__ == '__main__':
    run()
