"""Reproduce the alternate n161 launch controls and conditional score model."""
import argparse
import json
from pathlib import Path

from autoresearch.common.geometry import groups
from autoresearch.common.score_official import file_hash, load_sides, score_from_lengths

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
    sizes = {155, 156, 157, 181, 182, 183}
    owned = {n: four_paths(rows) for n, rows in groups(args.baseline) if n in sizes}
    assert set(owned) == sizes
    assert all(v['decimal']['side'] == base[n] for n, v in owned.items())
    experiments = {}
    for n, bound, grid in ((161, 12.8646284261, 13), (188, 13.86450228, 14)):
        assert base[n] is None
        lo, hi = bound, grid - 1e-5
        def model(width):
            return combine(base, [offers(base, n, width)])
        assert model(lo)['after_worst_grid'] < 22.04 < model(hi)['after_worst_grid']
        for _ in range(44):
            mid = (lo + hi) / 2
            if model(mid)['after_worst_grid'] < 22.04:
                lo = mid
            else:
                hi = mid
        experiments[n] = dict(lower_bound_strict=bound, baseline_grid=grid,
                              solo_threshold_below=hi, scores=[
                                  dict(width=w, **model(w))
                                  for w in (grid-.01, grid-.02, grid-.04)])
    public = {}
    for n, w in ((202,14.724372709109), (263,16.724372709109), (273,16.978119363431)):
        assert base[n] is not None
        public[n] = dict(baseline=base[n], public_safe_rounded_side=w,
                         projected_gain=combine(base,[offers(base,n,w)])['gain'])
    print(json.dumps(dict(baseline_sha256=PIN, sides_sha256=SIDES,
                          baseline_score=score_from_lengths(base),
                          owned_controls=owned, conditional_frame=experiments,
                          numeric_public_comparison=public), indent=2))


if __name__ == '__main__':
    main()
