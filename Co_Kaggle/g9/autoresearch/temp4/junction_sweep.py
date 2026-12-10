"""Checkpoint a large local junction sweep and refine its strongest full layouts."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
import json
import math
import os
from pathlib import Path
import subprocess
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from autoresearch.common.certify_deltas import load_reference
from autoresearch.common.geometry import groups
from autoresearch.common.polish import normalize, pair_geometry, spans
from autoresearch.common.score_official import file_hash
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.balance_bands import BASELINE, DATED, N, ROOT
from autoresearch.temp4.fit_junction import TARGET
from autoresearch.temp4.restart_sweep import load_parents, refine


PUBLISHED = 19.667547420661
FAMILIES = ('single_reorientation', 'opposite_rotation', 'row_kink',
            'mixed_corner_release', 'paired_junctions', 'cavity_reorder')
AIMS = (PUBLISHED, TARGET, 19.691, 19.714)
HOLD_PER_GROUP = 8


def write_json(path, value):
    temporary = path.with_suffix('.json.part')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def parent_bank(incumbent):
    for label, pose, anchors in load_parents(incumbent):
        yield label, pose, anchors
    previous = ROOT / 'temp4/n367_80k'
    for source in (previous / 'main/deep_closest.csv', previous / 'free_side/closest_367.csv'):
        group = dict(groups(source))[N]
        pose = normalize(np.asarray(group, dtype=float))
        i, j, _, _, _, _, dots, angle, support = pair_geometry(pose, 1.48)
        mixed = (np.abs(pose[i, 2]) > .12) != (np.abs(pose[j, 2]) > .12)
        near = np.max(np.abs(dots), axis=1) - support < .075
        use = mixed & near & (np.abs(np.sin(2 * angle)) > .2)
        yield source.as_posix(), pose, np.column_stack((i[use], j[use]))


def write_bank(path, parents):
    with path.open('w', newline='\n', encoding='ascii') as file:
        file.write(f'{len(parents)} {N} {len(AIMS)}\n')
        file.write(' '.join(map(str, AIMS)) + '\n')
        for _, pose, anchors in parents:
            file.write(str(len(anchors)) + '\n')
            np.savetxt(file, pose, fmt='%.17g')
            np.savetxt(file, anchors, fmt='%d')


def shard_paths(folder, first):
    stem = f'{first:08d}'
    return folder / f'{stem}.csv', folder / f'{stem}.bin', folder / f'{stem}.json'


def load_checkpoint(folder, first, count):
    shortlist, hashes, receipt = shard_paths(folder, first)
    if not receipt.exists():
        return None
    data = json.loads(receipt.read_bytes())
    assert data['first'] == first and data['trials'] == count, receipt
    assert data['evaluations'] == 3 * count and sum(data['families']) == count, receipt
    assert shortlist.is_file() and hashes.stat().st_size == 8 * count, receipt
    return data


def run_shard(executable, bank, folder, seed, first, count):
    shortlist, hashes, receipt = shard_paths(folder, first)
    partial_csv = shortlist.with_suffix('.csv.part')
    partial_bin = hashes.with_suffix('.bin.part')
    command = [str(executable), str(bank), str(first), str(count), str(seed), str(partial_csv), str(partial_bin)]
    result = subprocess.run(command, capture_output=True, text=True,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise RuntimeError(f'Shard {first} failed ({result.returncode}): {result.stderr.strip()}')
    actual_start, actual_count, evaluations, moved, *families = map(int, result.stdout.split())
    if ((first, count, 3 * count) != (actual_start, actual_count, evaluations) or
            len(families) != len(FAMILIES) or sum(families) != count or partial_bin.stat().st_size != 8 * count):
        raise RuntimeError(f'Incomplete shard {first}: {result.stdout.strip()}')
    data = {'first': first, 'trials': count, 'evaluations': evaluations,
            'two_or_more_moved': moved, 'families': families}
    partial_csv.replace(shortlist)
    partial_bin.replace(hashes)
    write_json(receipt, data)
    return data


def screen(args, bank, shards):
    batches = [(i, min(args.batch, args.starts-i)) for i in range(0, args.starts, args.batch)]
    saved = {}
    remaining = []
    for first, count in batches:
        checkpoint = load_checkpoint(shards, first, count)
        if checkpoint is None:
            remaining.append((first, count))
        else:
            saved[first] = checkpoint
    start = perf_counter()
    already = sum(row['trials'] for row in saved.values())
    print(f'{already:,}/{args.starts:,} checkpointed, {len(remaining)} shards pending', flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run_shard, args.executable, bank, shards, args.seed, first, count)
                for first, count in remaining]
        for future in as_completed(jobs):
            data = future.result()
            saved[data['first']] = data
            trials = sum(row['trials'] for row in saved.values())
            write_json(args.output / 'screen_progress.json', {'trials': trials, 'requested': args.starts,
                       'shards': len(saved), 'total_shards': len(batches)})
            if len(saved) % 4 == 0 or len(saved) == len(batches):
                print(f'Screened {trials:,}/{args.starts:,} starts ({perf_counter()-start:.1f}s this session)', flush=True)

    signatures = np.empty(args.starts, dtype='<u8')
    for first, count in batches:
        _, hashes, _ = shard_paths(shards, first)
        signatures[first:first+count] = np.fromfile(hashes, dtype='<u8')
    signatures.sort()
    if (signatures[1:] == signatures[:-1]).any():
        raise ValueError('Some restart fingerprints coincide')
    total = {'distinct_screened': args.starts,
             'local_objective_evaluations': sum(row['evaluations'] for row in saved.values()),
             'two_or_more_moved': sum(row['two_or_more_moved'] for row in saved.values()),
             'family_counts': {family: sum(row['families'][i] for row in saved.values())
                               for i, family in enumerate(FAMILIES)},
             'screen_seconds_this_session': perf_counter()-start, 'shards': len(saved)}
    write_json(args.output / 'screen_result.json', total)
    return total, batches


def make_finalists(args, parents, shards, batches):
    selected = defaultdict(list)
    wide_parents = [max(spans(pose)) > 19.72 for _, pose, _ in parents]
    for first, _ in batches:
        shortlist, _, _ = shard_paths(shards, first)
        with shortlist.open(newline='', encoding='ascii') as file:
            for fields in csv.reader(file):
                index, parent, aim, family, zone, count, moved = map(int, fields[:7])
                loss, maximum = map(float, fields[8:10])
                assert 1 <= count <= 7 and len(fields) == 10 + 4*count
                group = aim, family, zone, moved >= 2, wide_parents[parent]
                rank = loss, maximum, index
                bucket = selected[group]
                if len(bucket) < HOLD_PER_GROUP or rank < bucket[-1][0]:
                    bucket.append((rank, fields))
                    bucket.sort(key=lambda t: t[0])
                    del bucket[HOLD_PER_GROUP:]
    ordered = []
    groups_by_change = sorted(selected, key=lambda group: (not group[3], group[0], group[4], group[1], group[2]))
    for rank in range(HOLD_PER_GROUP):
        for group in groups_by_change:
            if rank < len(selected[group]):
                ordered.append(selected[group][rank][1])

    native = Pressure(args.library.resolve())
    finalists = []
    for fields in ordered[:args.refits]:
        index, parent, aim, family = map(int, fields[:4])
        pose = recenter(parents[parent][1], AIMS[aim])
        for k in range(10, len(fields), 4):
            pose[int(fields[k])] = list(map(float, fields[k+1:k+4]))
        loss, _, _ = native.objective(pose.ravel(), N, AIMS[aim])
        if not math.isclose(loss, float(fields[8]), rel_tol=1e-8, abs_tol=7e-12):
            raise RuntimeError(f'Incremental loss disagrees with full loss for start {index}: {fields[8]} vs {loss}')
        finalists.append(((index, parent, FAMILIES[family], AIMS[aim]), pose))
    return finalists


def run_with_checkpoint(args):
    start = perf_counter()
    report, lengths, layouts = load_reference(BASELINE, DATED / 'submission_9.json', DATED / 'submission_9_verified_sides.csv')
    complete_path = args.output / 'result.json'
    if complete_path.exists():
        print(complete_path.read_text(encoding='utf-8'), flush=True)
        return
    shards = args.output / 'shards'
    shards.mkdir(exist_ok=True)
    bank = args.output / 'parents.txt'
    temporary = bank.with_suffix('.txt.part')
    parents = list(parent_bank(np.asarray(layouts[N], dtype=float)))
    write_bank(temporary, parents)
    config = {'n': N, 'benchmark': str(PUBLISHED), 'target': TARGET, 'starts': args.starts,
              'batch': args.batch, 'seed': args.seed, 'aims': AIMS, 'families': FAMILIES,
              'refits_requested': args.refits, 'deep_requested': args.deep,
              'parents': [label for label, _, _ in parents], 'bank_sha256': file_hash(temporary),
              'executable_sha256': file_hash(args.executable), 'pressure_sha256': file_hash(args.library),
              'baseline_sha256': report['sha256'], 'baseline_side': lengths[N]}
    config_path = args.output / 'config.json'
    if config_path.exists():
        if json.loads(config_path.read_bytes()) != json.loads(json.dumps(config)):
            raise ValueError('The current inputs differ from this run’s checkpoint configuration')
        if file_hash(bank) != config['bank_sha256']:
            raise ValueError('The saved parent bank changed')
        temporary.unlink()
    else:
        temporary.replace(bank)
        write_json(config_path, config)
    screen_result, batches = screen(args, bank, shards)
    if args.screen_only:
        return
    finalists = make_finalists(args, parents, shards, batches)
    refinement = args.output / 'refinement'
    attempt = 2
    while refinement.exists():
        refinement = args.output / f'refinement_{attempt:02d}'
        attempt += 1
    refinement.mkdir()
    np.savez_compressed(refinement / 'screen_finalists.npz', ids=[r[0] for r, _ in finalists],
                        poses=[pose for _, pose in finalists])
    phase = SimpleNamespace(output=refinement, library=args.library, deep=args.deep, seed=args.seed)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        result = refine(phase, pool, finalists, float(lengths[N]), families=FAMILIES)
    write_json(complete_path, {**config, **screen_result, **result,
               'refinement_directory': refinement.name, 'elapsed_seconds_this_session': perf_counter()-start})


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'run.lock').open('a+b') as handle:
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f'A sweep is already running in {args.output}') from error
        run_with_checkpoint(args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--executable', type=Path, required=True)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--starts', type=int, default=8_000_000)
    parser.add_argument('--batch', type=int, default=100_000)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--refits', type=int, default=288)
    parser.add_argument('--deep', type=int, default=48)
    parser.add_argument('--seed', type=int, default=3678120067)
    parser.add_argument('--screen-only', action='store_true')
    args = parser.parse_args()
    if min(args.starts, args.batch, args.workers, args.refits, args.deep, args.seed) < 1:
        parser.error('run budgets, worker count and seed must be positive')
    run(args)
