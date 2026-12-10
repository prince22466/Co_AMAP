"""Prepare diversified archived inputs for an expanded Temp 3 size sweep."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from autoresearch.common.certify_deltas import load_reference
from autoresearch.common.geometry import grid_side, groups, save_candidates
from autoresearch.common.polish import decimal_rows, normalize, spans
from autoresearch.temp2.search_gpu import donor_layouts, reference_pose


ROOT = Path("autoresearch")
RECORDS = ROOT / "common/records"
ARCHIVE = ROOT / "temp2"
PUBLIC = ARCHIVE / "frontier_refresh/late_1207"


def signature(poses):
    # Quantize all eight symmetries to avoid spending runs on decimal reprints.
    variants = []
    for swap in (False, True):
        canonical = poses[:, (1, 0, 2)].copy() if swap else poses.copy()
        if swap:
            canonical[:, 2] *= -1
        for x, y in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            image = normalize(canonical * (x, y, x * y))
            values = np.rint(image * 10000).astype(np.int32)
            order = np.lexsort((values[:, 2], values[:, 1], values[:, 0]))
            variants.append(values[order].tobytes())
    return min(variants)


def choose(reference, alternatives, limit):
    output = [("reference", reference)]
    seen = {signature(reference)}
    labels = {"reference"}
    for label, pose in sorted(alternatives, key=lambda item: (-len(item[1]), float(max(spans(item[1]))))):
        key = signature(pose)
        if key in seen:
            continue
        seen.add(key)
        if label in labels:
            label = f"{label}_{len(output)}"
        labels.add(label)
        output.append((label, pose))
        if len(output) >= limit:
            break
    return output


def read_banks(wanted):
    sources = (
        ("boxedin", PUBLIC / "after_sat/jazivxt/submission.csv"),
        ("atlas", PUBLIC / "malyshevdanil/submission.csv"),
        ("daily", PUBLIC / "kmmmvs/submission.csv"),
        ("faultline", PUBLIC / "alexchilton/submission.csv"),
        ("holefill", PUBLIC / "kozykappa/submission.csv"),
        ("composition", ARCHIVE / "rectangle_composition/warm_seeds.csv"),
    )
    banks = {n: [] for n in wanted}
    for label, path in sources:
        for n, rows in groups(path):
            if n in wanted:
                banks[n].append((label, normalize(np.asarray(rows, dtype=float))))
    return banks


def prepare(output, sizes):
    dated = RECORDS / "2026-12-09"
    report, lengths, layouts = load_reference(Path("submissions/submission_9.csv"), dated / "submission_9.json",
                                              dated / "submission_9_verified_sides.csv")
    with (RECORDS / "2026-12-07/frontier_targets.csv").open(encoding="utf-8-sig", newline="") as file:
        records = {int(row["n"]): float(row["record_side"]) for row in csv.DictReader(file)}
    sources = read_banks(set(sizes))
    partial_crops = {n + 1: normalize(np.asarray(rows, dtype=float))
                     for n, rows in groups(ARCHIVE / "large_donors/near_seeds.csv") if n + 1 in sizes}

    output.mkdir(parents=True, exist_ok=False)
    full, insertion, revisits = {}, {}, {}
    targets = []
    with (output / "seed_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("n", "reference", "area_bound", "source", "seed_count", "seed_side"))
        for n in sizes:
            before = float(lengths[n] or grid_side(n))
            lower = math.sqrt(n)
            if before <= lower:
                writer.writerow((n, before, lower, "area_optimal", n, before))
                continue

            reference = reference_pose(n, layouts)
            alternatives = sources[n] + [(label, normalize(pose)) for label, pose in donor_layouts(n, lengths, layouts)]
            full_seeds = choose(reference, [(label, pose) for label, pose in alternatives
                                            if max(spans(pose)) <= before + 0.065], 3)
            near = reference_pose(n - 1, layouts)
            partial = [("predecessor", near)]
            if n in partial_crops:
                partial.append(("crop", partial_crops[n]))
                revisits[n - 1] = list(decimal_rows(partial_crops[n]))
            if n - 1 not in layouts:
                m = next((k for k in range(n - 2, max(0, n - 70), -1)
                          if lengths[k] and float(lengths[k]) < before - 1e-6), None)
                if m is not None:
                    partial.append((f"subgrid_{m}", reference_pose(m, layouts)))
            insertion[n - 1] = list(decimal_rows(near))
            targets.append(f"{n} {before:.17g} {records.get(n, before):.17g}\n")

            used = set()
            with (output / f"rows_{n}.txt").open("w", encoding="ascii") as stream:
                for label, pose in [*full_seeds, *partial]:
                    key = signature(pose)
                    if key in used:
                        continue
                    used.add(key)
                    rows = list(decimal_rows(pose))
                    stream.write(f"{n} {before:.17g} {label} {len(rows)}\n")
                    stream.writelines(" ".join(row) + "\n" for row in rows)
                    writer.writerow((n, before, lower, label, len(rows), max(spans(pose))))
                    if len(rows) == n:
                        full.setdefault(label, {})[n] = rows

    (output / "insertion_targets.tsv").write_text("".join(targets), encoding="ascii")
    save_candidates(output / "insertion_seeds.csv", insertion)
    if revisits:
        save_candidates(output / "crop_insertion_seeds.csv", revisits)
        (output / "crop_insertion_targets.tsv").write_text(
            "".join(row for row in targets if int(row.split()[0]) - 1 in revisits), encoding="ascii"
        )
    directory = output / "full_inputs"
    directory.mkdir()
    for label, entries in full.items():
        save_candidates(directory / f"{label}.csv", entries)
    print(f"Verified baseline {report['official_metric_score']:.15f}; prepared {len(targets)} searchable sizes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sizes", nargs="+", type=int)
    args = parser.parse_args()
    if any(not 2 <= n <= 1000 for n in args.sizes):
        parser.error("sizes must be between 2 and 1000")
    prepare(args.output, sorted(set(args.sizes)))
