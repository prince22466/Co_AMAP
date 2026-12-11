"""Owned n212 alternate controls and conditional pinned-v20 portfolio."""
import argparse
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('sides', type=Path)
    args = parser.parse_args()
    assert file_hash(args.baseline) == PIN and file_hash(args.sides) == SIDES
    base = load_sides(args.sides)
    donors = {n: rows for n, rows in groups(args.baseline) if n in (209, 210, 211)}
    checks = {n: four_paths(rows) for n, rows in donors.items()}
    for n, r in checks.items():
        assert r['decimal']['side'] == base[n]
    assert not base[212]
    def model(width):
        return combine(base, [offers(base, 212, width)])
    lo, hi = 14.5801278403, 14.99995
    for _ in range(44):
        mid = (lo + hi) / 2
        if model(mid)['after_worst_grid'] < 22.04:
            lo = mid
        else:
            hi = mid
    widths = (14.99995, 14.98, 14.96, lo)
    row = []
    for side in widths:
        h = side / 15
        a, t = credit(0, h), credit(math.pi/4, h)
        req = 212 - 14*side
        row.append(dict(side=side, target_credit=req,
                        min_tilted=math.ceil((req-212*a)/(t-a)),
                        bearing_inventory_upper_for_retained_plus_one_upright=
                        math.fsum([a, *(credit(float(t0), h) for _, _, t0 in donors[211])])))
    print(json.dumps(dict(baseline_sha256=PIN, side_receipt_sha256=SIDES,
                          baseline_score=score_from_lengths(base), controls=checks,
                          n212_grid=15, conditional_threshold_below=hi, 
                          projections=[dict(side=x, **model(x)) for x in widths],
                          necessary_bearing_screen_only=row), indent=2))


if __name__ == '__main__':
    main()
