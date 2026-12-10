"""Audit the assembled CSV against the pinned Submission 11 receipt."""
import json
from decimal import Decimal

from autoresearch.common.certify_deltas import load_reference
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import file_hash, score_from_lengths
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp6.screen import BASE, OLD, OUT

ref = OLD/'submission_11'
receipt, sides, original = load_reference(BASE,ref/'result.json',ref/'submission_details.csv')
portfolio = dict(groups(OUT/'submission.csv'))
assert portfolio.keys() == original.keys()
changes = {}
for n, rows in portfolio.items():
    if rows == original[n]:
        continue
    results = evaluate_transports(n, rows)
    assert all(v['side'] and Decimal(v['side']) < Decimal(sides[n]) for v in results.values())
    changes[n] = dict(previous=sides[n],checks=results)
    sides[n] = results['decimal']['side']
score = score_from_lengths(sides)
report = dict(score=score, previous=receipt['official_metric_score'], changes=changes,
              sha256=file_hash(OUT/'submission.csv'), baseline_sha256=file_hash(BASE))
(OUT/'receipt.json').write_text(json.dumps(report,indent=2))
print(score,sorted(changes))
