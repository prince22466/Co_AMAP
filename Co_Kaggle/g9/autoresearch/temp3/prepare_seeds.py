"""Extract full and one-short layouts for the fixed-band search."""

import argparse
from pathlib import Path

from autoresearch.common.certify_deltas import load_reference
from autoresearch.common.geometry import groups


def tilt_sweeps(cases):
    """Use hot LP wall changes on the tilted subset before rebuilding the rows."""
    import numpy as np

    from autoresearch.common.polish import decimal_rows, half_extent, normalize, spans
    from autoresearch.common.warm_lp import WallSweep

    for label, n, rows in cases:
        layout = normalize(np.asarray(rows, dtype=float))
        tilted = np.abs(layout[:, 2]) > 0.002
        source = layout[tilted]
        if len(source) < 2:
            continue
        origin = (source[:, :2] - half_extent(source[:, 2, None])).min(axis=0)
        sweep = WallSweep(source, trust=0.025)
        for suffix, (trial, result) in zip(("square", "wide", "tall"),
                                           sweep.sweep("warm-simplex", 3, (0, 0.01, -0.01)), strict=True):
            if result is None:
                continue
            compacted = result.copy()
            compacted[:, :2] += origin + 0.5 * (spans(source) - spans(result))
            changed = layout.copy()
            changed[tilted, :2] = 0.5 * (source[:, :2] + compacted[:, :2])
            print(f"n={n} {label}/{suffix} moved {int(tilted.sum())} tilted squares, "
                  f"basis reused={trial['basis_reused']}")
            yield f"hot_{label}_{suffix}", n, list(decimal_rows(changed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--all", action="store_true", help="Include the other near misses and their baseline layouts")
    parser.add_argument("--sizes", nargs="+", type=int, help="Restrict the target sizes")
    parser.add_argument("--tilt-sweep", action="store_true", help="Also seed hot LP variations of the n=730 band")
    args = parser.parse_args()
    temp2 = Path("autoresearch/temp2")
    bundle = temp2 / "best"
    _, sides, layouts = load_reference(Path("submissions/submission_9.csv"), bundle / "result.json",
                                       bundle / "submission_details.csv")
    cases = [("reference", 730, layouts[730])]
    sources = [("alternate", temp2 / "rectangle_composition/warm_seeds.csv", {730}, 0),
               ("refined", temp2 / "rectangle_composition/n730_refined_seed.csv", {730}, 0),
               ("removed_106", temp2 / "regions/n730_near_sat/n730_106/donor.csv", {730}, 1)]
    if args.all:
        others = {332, 414, 456, 499, 532, 582, 632, 731, 850, 851}
        cases.extend(("reference", n, layouts[n]) for n in sorted(others) if n in layouts)
        sources.extend((label, temp2 / path, others, offset) for label, path, offset in (
            ("diagonal", "diagonal_columns/insertion_seeds.csv", 1),
            ("public_crop", "large_donors/near_seeds.csv", 1),
            ("alternate", "rectangle_composition/warm_seeds.csv", 0),
        ))
    for label, path, targets, offset in sources:
        cases.extend((label, n + offset, poses) for n, poses in groups(path) if n + offset in targets)
    if args.sizes:
        cases = [(label, n, poses) for label, n, poses in cases if n in args.sizes]
    if args.tilt_sweep:
        n730_bands = [case for case in cases if case[1] == 730 and case[0] in {"refined", "removed_106"}]
        cases.extend(tilt_sweeps(n730_bands))
    if not cases:
        parser.error("no layouts for the requested sizes")

    with args.output.open("x", encoding="ascii") as stream:
        for label, n, poses in cases:
            stream.write(f"{n} {sides[n]} {label} {len(poses)}\n")
            stream.writelines(" ".join(row) + "\n" for row in poses)
    print(f"Prepared {len(cases)} starts for {len({n for _, n, _ in cases})} sizes")
