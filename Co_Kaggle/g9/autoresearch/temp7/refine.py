"""Screen center contraction across the portfolio, then compact selected layouts."""
import csv
import json
import math
from decimal import Decimal

import numpy as np

from autoresearch.common.contact_lp import Contacts, GAP
from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import linear_step, normalize, pair_geometry, spans
from autoresearch.common.score_official import file_hash, score_from_lengths
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp7.screen import BASE, OUT, baseline
from autoresearch.temp7.verify import worst_side


def compact_distances(points):
    centered = points.copy()
    centered[:, :2] -= centered[:, :2].mean(axis=0)
    _, _, _, _, _, _, dot, _, support = pair_geometry(centered, 1.45)
    if len(dot):
        scale = np.max((support+4e-14)/np.max(np.abs(dot), axis=1))
        # Pairs outside the neighbor search stay farther apart than sqrt(2).
        centered[:, :2] *= max(0.99, scale)
    return centered


def compact_contacts(initial):
    best = compact_distances(initial)
    steps = []
    for angle_step in (0., 0.002, 0.0005, 0.0001, 0.):
        source = normalize(best)
        if angle_step:
            move = linear_step(source, angle_step)
        else:
            contacts = Contacts(source, 0.025)
            # Keep the model's conservative neighbor list. Set the clearance
            # on its retained faces to the precision used for this polish.
            contacts.room += GAP - 4e-14
            solution = contacts.lp(3.)
            move = None
            if solution.success:
                # The fixed-angle model optimizes centers only.
                source = contacts.source
                move = np.zeros_like(source)
                move[:, :2] = solution.x[:-1].reshape(2, len(source)).T
        if move is None:
            steps.append(None)
            continue
        trials = [compact_distances(source+fraction*move) for fraction in (1., 0.25, 0.0625)]
        best = min([best, *trials], key=lambda p: max(spans(p)))
        steps.append(float(max(spans(best))))
    return best, steps


def run():
    archive_path = OUT/'submission.csv'
    receipt = json.loads((OUT/'receipt.json').read_bytes())
    assert file_hash(archive_path) == receipt['sha256'] and file_hash(BASE) == receipt['baseline_sha256']
    lengths = baseline()
    for n, change in receipt['changes'].items():
        lengths[int(n)] = change['checks']['decimal']['side']
    assert score_from_lengths(lengths) == receipt['score']
    original = dict(groups(archive_path))
    with (OUT/'screen.csv').open() as f:
        published = {int(r['n']): float(r['published']) for r in csv.DictReader(f) if r['published']}
    quick = {}
    for n, rows in original.items():
        measured = max(spans(compact_distances(np.array(rows, float))))
        quick[n] = (float(lengths[n])-float(measured))/math.sqrt(n)
    # Try the largest archive wins, the largest remaining published gaps, and
    # layouts whose current coordinates show the most directly removable slack.
    archive_rank = sorted(map(int, receipt['changes']), key=lambda n: -receipt['changes'][str(n)]['score_gain'])
    gap_rank = sorted(original.keys() & published.keys(),
                      key=lambda n: (published[n]-float(lengths[n]))/math.sqrt(n))
    slack_rank = sorted(quick, key=quick.get, reverse=True)
    chosen = sorted(set(archive_rank[:12] + gap_rank[:12] + slack_rank[:12]))
    trials, winners = [], {}
    for n in chosen:
        proposal, steps = compact_contacts(np.array(original[n], float))
        trial = dict(n=n, previous=lengths[n], contraction_gain=quick[n], steps=steps)
        estimated = float(max(spans(proposal)))
        trial['candidate_side'] = estimated
        if estimated < float(lengths[n])-1e-12:
            rows = [tuple(repr(float(v)) for v in row) for row in proposal]
            checks = evaluate_transports(n, rows)
            trial['checks'] = checks
            if worst_side(checks) < Decimal(lengths[n]):
                winners[n] = rows, checks
        trials.append(trial)
        print(n, estimated, n in winners, flush=True)
    report = dict(archive_sha256=receipt['sha256'], baseline_sha256=receipt['baseline_sha256'],
                  contraction_groups=len(quick), archive_top=archive_rank[:12],
                  gap_top=gap_rank[:12], contraction_top=slack_rank[:12], trials=trials)
    path = archive_path
    if winners:
        path = OUT/'refined_submission.csv'
        portfolio = {**original, **{n: v[0] for n, v in winners.items()}}
        save_candidates(path, portfolio)
        saved = dict(groups(path))
        assert saved == portfolio
        for n, (_, expected) in winners.items():
            checks = evaluate_transports(n, saved[n])
            assert checks == expected and worst_side(checks) < Decimal(lengths[n])
            lengths[n] = checks['decimal']['side']
    report.update(submission=path.name, sha256=file_hash(path), refined_sizes=sorted(winners),
                  previous_score=receipt['score'], score=score_from_lengths(lengths))
    (OUT/'refinement.json').write_text(json.dumps(report, indent=2))
    print(report['score'], report['refined_sizes'])


if __name__ == '__main__':
    run()
