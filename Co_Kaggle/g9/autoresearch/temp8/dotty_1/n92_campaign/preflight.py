"""Verify n92 campaign controls and compute conditional frame transfer limits."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path

from autoresearch.common.geometry import groups
from autoresearch.common.score_official import file_hash, load_sides, score_from_lengths

from ..n318_campaign.donor_bearing_screen import credit
from ..n318_campaign.projection import PIN, SIDES
from ..n318_campaign.shortlist import combine, offers
from ..target318.seam_growth import four_paths


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('sides', type=Path)
    args = parser.parse_args()
    assert file_hash(args.baseline) == PIN and file_hash(args.sides) == SIDES
    base = load_sides(args.sides)
    donors = {n: rows for n, rows in groups(args.baseline) if 88 <= n <= 90}
    assert sorted(donors) == [88, 89, 90]
    assert all(base[n] is None for n in range(91, 101))
    checks = {n: four_paths(rows) for n, rows in donors.items()}
    for n, routes in checks.items():
        assert all(r['side'] is not None and abs(float(r['side']) - float(base[n])) < 1e-12
                   for r in routes.values())
    widths = (9.99995, 9.98, 9.9)
    bounds = []
    for side in widths:
        h = side / 10
        a, t = credit(0, h), credit(math.pi / 4, h)
        required = 92 - 9 * side
        bounds.append(dict(side=side, target=92, credit_required=required,
                           min_non_axis=math.ceil((required - 92*a)/(t-a)),
                           retained_donor=[
                               dict(n=n, folded_non_axis=sum(abs(math.sin(2*float(r[-1]))) > 1e-8 for r in rows),
                                    optimistic_credit=math.fsum(credit(float(r[-1]), h) for r in rows))
                               for n, rows in donors.items()]))
    projections = {}
    for n in (91, 92):
        lo, hi = 9.873258, 9.99995
        result = lambda side: combine(base, [offers(base, n, side)])
        assert result(lo)['after_worst_grid'] < 22.04 < result(hi)['after_worst_grid']
        for _ in range(44):
            mid = (lo + hi) / 2
            if result(mid)['after_worst_grid'] < 22.04:
                lo = mid
            else:
                hi = mid
        projections[n] = dict(conditional_solo_threshold_below=hi, portfolio_at_width=[
            dict(side=s, **result(s)) for s in widths])
    print(json.dumps(dict(baseline_sha256=PIN, baseline_side_receipt_sha256=SIDES,
                          baseline_score=score_from_lengths(base), four_route_controls=checks,
                          chord_credit_necessary_only=bounds, projection_scope=
                          'Only if seed and each geometric frame/crop descendant validate; no new witness.',
                          frame_projection=projections), indent=2))


if __name__ == '__main__':
    main()
