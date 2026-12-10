"""Find one extra seat across every maximum selection of a diagonal weld."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from local_patch import collides
from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, half_extent, normalize, spans
from autoresearch.temp2.contact_sites import centers_at_contacts
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.refit import refine
from autoresearch.temp5.setup import ROOT, targets


PITCH = 1. + 8e-9
ROOM = 3e-8


def clash_edges(first, second, slack):
    close = cKDTree(first[:, :2]).sparse_distance_matrix(cKDTree(second[:, :2]), 1.415,
                                                         output_type='ndarray')
    a, b = close['i'], close['j']
    active = collides(first[a], second[b], margin=2e-10-slack)
    return a[active], b[active]


def closure(graph, source):
    seen = 1 << source
    pending = [source]
    while pending:
        for node in graph[pending.pop()]:
            if not (seen >> node) & 1:
                seen |= 1 << node
                pending.append(node)
    return seen


class MaximumSelections:
    """Use the implications between endpoints of a fixed maximum matching."""

    def __init__(self, left, right, i, j):
        self.left = maximum_bipartite_matching(
            coo_matrix((np.ones(len(i), dtype=bool), (i, j)), shape=(left, right)).tocsr(),
            perm_type='column')
        self.right = np.full(right, -1, dtype=int)
        matched = np.flatnonzero(self.left >= 0)
        self.right[self.left[matched]] = matched
        self.size = left + right - len(matched)
        forward = [[] for _ in range(left)]
        reverse = [[] for _ in range(left)]
        true, false = set(), set()
        # A minimum cover chooses one endpoint from every matched edge. A true
        # variable covers the left endpoint. An uncovered right endpoint forces
        # every adjacent matched left endpoint into the cover.
        for a, b in zip(map(int, i), map(int, j), strict=True):
            same_left = int(self.right[b])
            if self.left[a] < 0:
                assert same_left >= 0
                false.add(same_left)
            elif same_left < 0:
                true.add(a)
            else:
                forward[same_left].append(a)
                reverse[a].append(same_left)
        self.must_true = [closure(forward, k) for k in range(left)]
        self.must_false = [closure(reverse, k) for k in range(left)]
        self.initial_true = self.initial_false = 0
        for k in true:
            self.initial_true |= self.must_true[k]
        for k in false:
            self.initial_false |= self.must_false[k]
        assert not self.initial_true & self.initial_false

    def forced_masks(self, left, right):
        true, false = self.initial_true, self.initial_false
        for k in left:
            if self.left[k] < 0:
                return None
            true |= self.must_true[k]
        for k in right:
            if self.right[k] < 0:
                return None
            false |= self.must_false[self.right[k]]
        return true,false

    def cover_mask(self, left, right):
        masks = self.forced_masks(left,right)
        return None if masks is None or masks[0]&masks[1] else masks[0]

    def independent(self, mask):
        a = [i for i in range(len(self.left)) if not ((mask >> i) & 1)]
        b = [j for j, i in enumerate(self.right) if i < 0 or (mask >> int(i)) & 1]
        assert len(a) + len(b) == self.size
        return a, b


def control():
    rng = np.random.default_rng(86462)
    tested = 0
    for left, right in ((2, 2), (4, 3), (3, 5), (5, 5)):
        bits = np.arange(1 << (left + right))[:, None] >> np.arange(left + right) & 1
        for _ in range(25):
            i, j = np.nonzero(rng.random((left, right)) < rng.uniform(.14, .82))
            valid = bits[~(bits[:, i] & bits[:, j + left]).any(axis=1)]
            maximum = valid[valid.sum(axis=1) == max(valid.sum(axis=1))]
            selection = MaximumSelections(left, right, i, j)
            assert selection.size == maximum[0].sum()
            for block in (np.flatnonzero(rng.random(left+right) < .35) for _ in range(12)):
                truth = bool((~maximum[:, block].any(axis=1)).any())
                mask = selection.cover_mask(block[block < left], block[block >= left] - left)
                assert (mask is not None) == truth
                if mask is not None:
                    a, b = selection.independent(mask)
                    assert not set(block) & (set(a) | {k+left for k in b})
                    assert not any(x in a and y in b for x,y in zip(i,j,strict=True))
                tested += 1
    return tested


def orient(pose, sym):
    result = pose.copy()
    if sym & 1:
        result[:, :2] = result[:, [1, 0]]
        result[:, 2] *= -1
    for axis, flag in enumerate((2, 4)):
        if sym & flag:
            result[:, axis] *= -1
            result[:, 2] *= -1
    result = normalize(result)
    result[:, :2] *= PITCH
    return normalize(result)


def grid(x, y, width, height):
    xs = x + .5 + ROOM / 2 + PITCH * np.arange(max(0, int(np.floor((width-ROOM)/PITCH))))
    ys = y + .5 + ROOM / 2 + PITCH * np.arange(max(0, int(np.floor((height-ROOM)/PITCH))))
    X, Y = np.meshgrid(xs, ys)
    return np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]


def weld(first, second, dx, dy, box):
    width, height = spans(first)
    shift = np.clip([dx, dy], 0., box-spans(second)-1e-10)
    dx, dy = shift
    out_width, out_height = np.maximum([width, height], spans(second)+shift)
    second = second + [dx, dy, 0.]
    lower = grid(width, 0., out_width-width, min(dy,height))
    upper = grid(0., height, dx, out_height-height)
    top = grid(0., out_height, box, box-out_height)
    right = grid(out_width, 0., box-out_width, out_height)
    return np.vstack((first, lower, upper, top, right)), second


def probe_seats(a, b, incumbent, box):
    probes = [recenter(incumbent, box)]
    square = grid(0.,0.,box,box)
    for sx, sy in ((1,1), (1,-1), (-1,1), (-1,-1)):
        probes.append((square - [box/2, box/2, 0.]) * [sx,sy,1] + [box/2,box/2,0.])
    source = np.vstack((a, b))
    for turn in (0., .046, -.046):
        for stride in (.028, .084, .18, .34):
            for x, y in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)):
                probes.append(source+[stride*x,stride*y,turn])
    poses = np.vstack(probes)
    room = half_extent(poses[:, 2, None]) + 3e-8
    inside = ((poses[:, :2]>=room) & (poses[:, :2]<=box-room)).all(axis=1)
    _, ids = np.unique(np.round(poses[inside],5), axis=0, return_index=True)
    return poses[inside][np.sort(ids)]


def exception_choices(a,b,select,blocked,limit):
    single = Counter()
    matched = Counter()
    for left,right in blocked:
        if len(left)+len(right)>5:
            continue
        pairs = [(idx,int(select.left[idx])) for idx in left]
        pairs += [(int(select.right[idx]),idx) for idx in right]
        extra = {entry for entry in pairs if min(entry)<0}
        if len(extra)==1:
            single.update(extra)
        elif not extra:
            matched.update(pairs)
    centers = []
    for rank in (single,matched):
        count = 0
        for (i,j),_ in rank.most_common():
            centers_here = [side[k,:2] for side,k in ((a,i),(b,j)) if k>=0]
            center = np.mean(centers_here,axis=0)
            if any(np.linalg.norm(center-previous)<1.50 for previous in centers):
                continue
            centers.append(center)
            yield i,j,center
            count += 1
            if count>=limit:
                break


def blocker_lists(probes, left, right, slack):
    blocks = []
    for side in (left,right):
        seat_i, original_j = clash_edges(probes,side,slack)
        grouped = [[] for _ in probes]
        for x,y in zip(seat_i,original_j,strict=True):
            grouped[x].append(int(y))
        blocks.append(grouped)
    return list(zip(*blocks,strict=True))


def try_pairs(a,b,i,j,select,probes,blocked,slack,limit,box=None):
    index = cKDTree(probes[:,:2])
    cases = tests = 0
    best_seats = 0
    contact_sites = 0
    winners = []
    for drop_a,drop_b,center in exception_choices(a,b,select,blocked,limit):
        cases += 1
        # A cover one larger than minimum can cover both endpoints of one
        # matched edge, or one vertex outside the matching.
        keep_a = np.delete(np.arange(len(a)),drop_a) if drop_a>=0 else np.arange(len(a))
        keep_b = np.delete(np.arange(len(b)),drop_b) if drop_b>=0 else np.arange(len(b))
        ai = np.full(len(a),-1,dtype=int)
        bi = np.full(len(b),-1,dtype=int)
        ai[keep_a] = np.arange(len(keep_a))
        bi[keep_b] = np.arange(len(keep_b))
        valid = (ai[i]>=0)&(bi[j]>=0)
        reduced = MaximumSelections(len(keep_a),len(keep_b),ai[i[valid]],bi[j[valid]])
        assert reduced.size==select.size-1
        identities = set()
        seats = []
        near = index.query_ball_point(center,3.4,return_sorted=True)
        local = probes[near]
        locks = [([ai[x] for x in blocked[k][0] if ai[x]>=0],
                  [bi[x] for x in blocked[k][1] if bi[x]>=0]) for k in near]
        if box is not None:
            source = np.vstack((a[keep_a],b[keep_b]))
            nearby = source[np.linalg.norm(source[:,:2]-center,axis=1)<3.2]
            values,counts = np.unique(np.round(nearby[:,2],3),return_counts=True)
            angles = np.unique(np.r_[np.deg2rad([-45,-33,-22,-11,0,11,22,33]),
                                     values[np.argsort(-counts)[:3]]])
            sites = np.vstack(list(centers_at_contacts(source,center,1.65,box,angles)))
            _,ids = np.unique(np.round(sites,6),axis=0,return_index=True)
            sites = sites[np.sort(ids)]
            contact_sites += len(sites)
            locks.extend(blocker_lists(sites,a[keep_a],b[keep_b],slack))
            local = np.vstack((local,sites))
        spatial_step = .12 if box is not None else .22
        for k,(left,right) in enumerate(locks):
            if len(left)+len(right)>7:
                continue
            token = (tuple(sorted(left)),tuple(sorted(right)),
                     tuple(np.rint(local[k,:2]/spatial_step).astype(int)))
            if token in identities:
                continue
            identities.add(token)
            masks = reduced.forced_masks(left,right)
            if masks is not None and not masks[0]&masks[1]:
                seats.append((k,*masks))
        best_seats = max(best_seats,len(seats))
        if len(seats)<2:
            continue
        ids = np.asarray([k for k,_,_ in seats])
        for u,(k,true,false) in enumerate(seats[:-1]):
            later = local[ids[u+1:]]
            compatible = ~collides(later,np.broadcast_to(local[k],later.shape),margin=2e-10-slack)
            for v in np.flatnonzero(compatible)+u+1:
                other,yes,no = seats[v]
                tests += 1
                if (true|yes)&(false|no):
                    continue
                x,y = reduced.independent(true|yes)
                pose = np.vstack((a[keep_a[x]],b[keep_b[y]],local[[k,other]]))
                winners.append(pose)
                return cases,best_seats,tests,contact_sites,winners
    return cases,best_seats,tests,contact_sites,winners


def pair_control():
    for b in (np.empty((0,3)),np.array([[1.,.51,0.]])):
        a = np.array([[1.,.51,0.]])
        probes = np.array([[.50001,.51,0.],[1.50002,.51,0.]])
        i,j = clash_edges(a,b,0.)
        select = MaximumSelections(len(a),len(b),i,j)
        blocked = [([0],[0] if len(b) else []) for _ in probes]
        for left,right in blocked:
            assert select.cover_mask(left,right) is None
        cases,admissible,tests,_,winners = try_pairs(a,b,i,j,select,probes,blocked,0.,2)
        assert cases==1 and admissible==2 and tests==1
        assert len(winners)==1 and np.array_equal(winners[0],probes)


def scan(job):
    n,label,first,second,sym_a,sym_b,dx,dy,box,slack,incumbent,limit,exceptions,contacts = job
    timer = perf_counter()
    trial = dict(n=n, label=label, box=box, slack=slack, source_count=0,
                 cross_conflicts=0, seats=0, trials=0, successes=0)
    first,second = orient(first,sym_a),orient(second,sym_b)
    if max(*spans(first),*spans(second))>box:
        trial['seconds'] = perf_counter()-timer
        return trial,[]
    a,b = weld(first,second,dx,dy,box)
    i,j = clash_edges(a,b,slack)
    select = MaximumSelections(len(a),len(b),i,j)
    trial.update(source_count=select.size,cross_conflicts=len(i))
    found = []
    if select.size == n:
        x,y = select.independent(select.initial_true)
        found.append(np.vstack((a[x],b[y])))
    elif select.size == n-1:
        probes = probe_seats(a,b,incumbent,box)
        trial['seats'] = len(probes)
        blocked = blocker_lists(probes,a,b,slack)
        seen = set()
        for k,(left,right) in enumerate(blocked):
            identity = (tuple(sorted(left)),tuple(sorted(right)))
            if identity in seen:
                continue
            seen.add(identity)
            trial['trials'] += 1
            mask = select.cover_mask(left,right)
            if mask is not None:
                keep_a,keep_b = select.independent(mask)
                pose = np.vstack((a[keep_a],b[keep_b],probes[k]))
                found.append(pose)
                trial['successes'] += 1
                if len(found)==limit:
                    break
        if not found and exceptions:
            cases,admissible,tests,sites,found = try_pairs(a,b,i,j,select,probes,blocked,slack,exceptions,
                                                         box if contacts else None)
            trial.update(pair_cases=cases,pair_seats=admissible,pair_trials=tests,contact_sites=sites,
                         pair_completions=len(found))
    trial['seconds'] = perf_counter()-timer
    return trial,found


def recipes(root, n, limit):
    for profile in ('strong_soft','soft','warm'):
        path = root / f'{profile}_{n}' / 'recipes.csv'
        if not path.is_file():
            continue
        raw = path.read_bytes()
        encoding = 'utf-16' if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8-sig'
        for index,row in enumerate(csv.reader(raw.decode(encoding).splitlines())):
            if index >= limit or int(row[7]) < n-1:
                break
            yield f'{profile}_{index}',*map(int,row[1:5]),*map(float,row[5:7])


def run(args):
    controls = control()
    pair_control()
    specs = {int(row['n']):row for row in targets()}
    req = {n:list(recipes(args.recipe_root,n,args.recipes)) for n in args.sizes}
    needed = {x for options in req.values() for _,a,b,*_ in options for x in (a,b,*args.sizes)}
    layouts = {n:np.asarray(rows,dtype=float) for n,rows in groups(args.portfolio) if n in needed}
    jobs = []
    for n,options in req.items():
        target = float(specs[n]['published_side'])
        jobs.extend((n,f'{label}_{offset}',layouts[a],layouts[b],sa,sb,dx,dy,target+offset-3e-7,
                     slack,layouts[n],args.limit,args.exceptions,args.contacts)
                    for label,a,b,sa,sb,dx,dy in options for offset in args.offsets for slack in args.slacks)
    args.output.mkdir(parents=True,exist_ok=False)
    trials = []
    checks = []
    improvements = {}
    best = {n:Decimal(specs[n]['incumbent_side']) for n in args.sizes}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.jsonl').open('x',encoding='utf-8') as file:
        pending = [pool.submit(scan,job) for job in jobs]
        finalists = []
        for done,future in enumerate(as_completed(pending),1):
            row,poses = future.result()
            trials.append(row)
            n = row['n']
            file.write(json.dumps(row)+'\n')
            file.flush()
            finalists.extend((n,row['label'],row['slack'],pose) for pose in poses)
            if done%12==0 or done==len(jobs) or poses:
                print(f'{done}/{len(jobs)} n={n}: {row["source_count"]} original seats, '
                      f'{row["trials"]} exclusion sets, {len(poses)} completions',flush=True)
        ns = {n:0 for n in args.sizes}
        pending = {}
        for n,label,slack,pose in sorted(finalists,key=lambda x:x[2]):
            idx = ns[n]
            ns[n] += 1
            if idx >= args.finalists:
                continue
            if slack:
                future = pool.submit(refine,args.library.resolve(),(n,label,idx),pose,
                                     float(specs[n]['published_side']),float(best[n]))
                pending[future] = n,label,idx
            else:
                checks.append(record(args.output,n,label,idx,pose,best,improvements))
        for future in as_completed(pending):
            n,label,idx = pending[future]
            _,pose,_ = future.result()
            if pose is not None:
                checks.append(record(args.output,n,label,idx,pose,best,improvements))
            else:
                checks.append(dict(n=n,label=label,index=idx,checks=None))
    (args.output/'result.json').write_text(json.dumps(dict(controls=controls,trials=trials,finalists=checks),
                                                     indent=2)+'\n',encoding='utf-8')


def record(out,n,label,idx,pose,best,improvements):
    coords = list(decimal_rows(pose))
    checks = evaluate_transports(n,coords)
    sizes = [item['side'] for item in checks.values()]
    if all(sizes):
        save_candidates(out/f'closest_{n}_{idx}.csv',{n:coords})
        length = max(map(Decimal,sizes))
        if length<best[n]:
            best[n]=length
            improvements[n]=coords
            save_candidates(out/'verified_improvements.csv',improvements)
    return dict(n=n,label=label,index=idx,checks=checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',type=int,default=[456,738,794])
    parser.add_argument('--recipe-root',type=Path,default=ROOT/'weld_search')
    parser.add_argument('--portfolio',type=Path,default=ROOT/'public_refresh/hopper_latest.csv')
    parser.add_argument('--library',type=Path,default=ROOT.parent/'temp1/pressure.dll')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--recipes',type=int,default=4)
    parser.add_argument('--limit',type=int,default=2)
    parser.add_argument('--finalists',type=int,default=6)
    parser.add_argument('--exceptions',type=int,default=0)
    parser.add_argument('--contacts',action='store_true')
    parser.add_argument('--offsets',nargs='+',type=float,default=[0.,.006])
    parser.add_argument('--slacks',nargs='+',type=float,default=[0.,.003,.012])
    args = parser.parse_args()
    if min(args.workers,args.recipes,args.limit,args.finalists)<1 or args.exceptions<0:
        parser.error('Use positive search budgets and a nonnegative cover-exception limit')
    run(args)
