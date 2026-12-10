"""Test contact-event replacements in verified one-short layouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, spans
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.seam_refill import load
from autoresearch.temp5.setup import ROOT, targets


class ContactEvents:
    def __init__(self, path):
        self.library = ctypes.CDLL(str(path))
        self.scan = self.library.contact_ejections
        floating = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        counts = np.ctypeslib.ndpointer(dtype=np.uint64, flags='C_CONTIGUOUS')
        self.scan.argtypes = [floating, ctypes.c_int, ctypes.c_double, floating, ctypes.c_int,
                              floating, ctypes.c_int, floating, ctypes.POINTER(ctypes.c_int), counts,
                              ctypes.c_int, floating, ctypes.c_int, ctypes.c_double,
                              ctypes.POINTER(ctypes.c_int)]
        self.scan.restype = ctypes.c_int

    def choices(self, pose, box, angles, limit, pairwise=False):
        options, winner, stats, kind, _ = self._collect(pose,box,angles,limit,pairwise,0,0.)
        return options, winner, stats, kind

    def near_replacements(self, pose, box, angles, limit, slack):
        _, winner, stats, kind, near = self._collect(pose,box,angles,0,True,limit,slack)
        return near, winner, stats, kind

    def _collect(self, pose, box, angles, limit, pairwise, keep, slack):
        options = np.empty((limit, 4))
        winner = np.empty((3, 3))
        removed = (ctypes.c_int * 2)()
        stats = np.empty(7, dtype=np.uint64)
        near = np.empty((keep, 12))
        retained = ctypes.c_int()
        used = self.scan(pose, len(pose), box, angles, len(angles), options, limit,
                         winner, removed, stats, int(pairwise), near, keep, slack, ctypes.byref(retained))
        near = near[:retained.value]
        if removed[0] == -1:
            return options[:used], np.vstack((pose, winner[:1])), stats, 'direct', near
        if removed[1] >= 0:
            remaining = np.delete(pose, list(removed), axis=0)
            return options[:used], np.vstack((remaining, winner)), stats, 'three_for_two', near
        if removed[0] >= 0:
            remaining = np.delete(pose, removed[0], axis=0)
            return options[:used], np.vstack((remaining, winner[:2])), stats, 'two_for_one', near
        return options[:used], None, stats, None, near


def key(pose):
    rounded = np.rint(pose/[.035,.035,.038]).astype(np.int32)
    return rounded[np.lexsort(rounded.T)].tobytes()


def sampling_angles(pose, step, depth):
    deg = np.arange(-45.,45.,step)
    if depth%2:
        deg += step/2
    digits, counts = np.unique(np.round(pose[:,2],3), return_counts=True)
    common = digits[np.argsort(-counts, kind='stable')[:6]]
    angles = np.r_[np.deg2rad(deg), common, 0.]
    return np.unique(np.round((angles+np.pi/4)%(np.pi/2)-np.pi/4, 9))


def search(job):
    n, name, pose, box, step, width, max_depth, library, pair_depth = job
    start = perf_counter()
    native = ContactEvents(library)
    states = [pose]
    visited = {key(pose)}
    history = []
    winner = None
    method = None
    for depth in range(max_depth+1):
        totals = np.zeros(7, dtype=np.uint64)
        queues = []
        scanned = 0
        for state in states:
            scanned += 1
            angles = sampling_angles(state, step, depth)
            options, winner, counts, method = native.choices(state, box, angles, 5*width, depth<=pair_depth)
            totals += counts
            if winner is not None:
                break
            queues.append((state, options))

        children = []
        for rank in range(5*width):
            for state, options in queues:
                if rank>=len(options):
                    continue
                blocker, *replacement = options[rank]
                moved = state.copy()
                moved[int(blocker)] = replacement
                signature = key(moved)
                if signature not in visited:
                    visited.add(signature)
                    children.append(moved)
                if len(children)==width:
                    break
            if len(children)==width:
                break
        history.append(dict(depth=depth, scanned=scanned, contact_events=int(totals[0]),
                            single_blocker=int(totals[2]), unique_moves=int(totals[3]),
                            double_blocker=int(totals[4]), unique_double_moves=int(totals[5]),
                            pair_compatibility_checks=int(totals[6]),
                            next_states=len(children)))
        if winner is not None or not children:
            break
        states = children
    log = dict(n=n, source=name, searched_box=box, method=method, levels=history,
               seconds=perf_counter()-start)
    return log, winner


def controls(library):
    native = ContactEvents(library)
    angle = np.array([0.])
    single = np.array([[.500002,.500002,0.]])
    blocked = np.array([[1.000003,.500002,0.],[.500002,1.500004,0.],[1.500004,1.500004,0.]])
    for initial, method in ((single, 'direct'), (blocked, 'two_for_one')):
        _, won, counts, kind = native.choices(initial, 2.00001, angle, 10)
        assert counts[0]>0 and kind==method and len(won)==len(initial)+1
        checks = evaluate_transports(len(won), list(decimal_rows(won)))
        assert all(checks[k]['side'] for k in ('decimal','float64_round_trip')), checks
    full = np.vstack((single, [[1.500004,.500002,0.],[.500002,1.500004,0.],[1.500004,1.500004,0.]]))
    _, won, _, _ = native.choices(full, 2.00001, angle, 10)
    assert won is None
    centers = [[x,y,0.] for y in (1.500003,2.500005) for x in (.500002,1.500004,2.500006)]
    pair = np.array([[.95,.500002,0.],[2.05,.500002,0.],*centers])
    _, won, counts, kind = native.choices(pair, 3.00001, angle, 10, True)
    assert counts[5]>0 and kind=='three_for_two' and len(won)==9
    checks = evaluate_transports(len(won), list(decimal_rows(won)))
    assert all(checks[k]['side'] for k in ('decimal','float64_round_trip')), checks


def run(args):
    library = args.library.resolve()
    controls(library)
    original = dict(groups(ROOT/'predecessors.csv')) if args.seed_roots is None else {}
    roots = args.seed_roots or [ROOT/'fault_chain',ROOT/'fractional_composition']
    specs = {int(row['n']):row for row in targets()}
    chosen = set(args.sizes or specs)
    if chosen-specs.keys():
        raise ValueError('Select sizes from the Temp 5 targets')
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = []
    log = []
    winners = {}
    best = {n:Decimal(specs[n]['incumbent_side']) for n in chosen}
    for n in sorted(chosen):
        target = float(specs[n]['published_side'])
        seeds = [('predecessor', np.array(original[n-1],dtype=float))] if n-1 in original else []
        for root in roots:
            _, _, candidate = next(load(root/f'seeds_{n}.txt'))
            if len(candidate)==n-1:
                seeds.append((root.name,candidate))
        for extra in args.slacks:
            box = target+extra-3e-7
            used = set()
            for name, seed in seeds:
                if max(spans(seed))+1e-8>box:
                    continue
                pose = np.ascontiguousarray(recenter(seed,box))
                signature = key(pose)
                if signature in used:
                    continue
                used.add(signature)
                jobs.append((n,name,pose,box,args.step,args.width,args.depth,library,args.pair_depth))

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(search, job) for job in jobs]
        for i, future in enumerate(as_completed(pending), 1):
            record, pose = future.result()
            n = record['n']
            if pose is not None:
                coords = list(decimal_rows(pose))
                checks = evaluate_transports(n, coords)
                record['checks'] = checks
                checked = [checks[k]['side'] for k in ('decimal','float64_round_trip')]
                if all(checked):
                    side = max(map(Decimal, checked))
                    save_candidates(args.output/f'closest_{n}_{i}.csv',{n:coords})
                    if side<best[n]:
                        best[n] = side
                        winners[n] = coords
                        save_candidates(args.output/'verified_improvements.csv',winners)
            log.append(record)
            print(f"{i}/{len(jobs)} n={n} {record['source']} {record['searched_box']:.9f}: "
                  f"{sum(x['scanned'] for x in record['levels'])} states; "
                  f"{sum(x['contact_events'] for x in record['levels'])} contact events; "
                  f"{record['method'] or 'one short'}",flush=True)
            (args.output/'runs.json').write_text(json.dumps(log,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--library', type=Path, default=ROOT/'contact_ejections.dll')
    parser.add_argument('--step', type=float, default=3.75)
    parser.add_argument('--width', type=int, default=6)
    parser.add_argument('--depth', type=int, default=4)
    parser.add_argument('--pair-depth', type=int, default=-1)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--sizes', nargs='+', type=int)
    parser.add_argument('--seed-roots', nargs='+', type=Path)
    parser.add_argument('--slacks', nargs='+', type=float, default=[0.])
    args = parser.parse_args()
    if min(args.step,args.width,args.workers)<=0 or args.depth<0:
        parser.error('Positive search budgets are required')
    run(args)
