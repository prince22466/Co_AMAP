"""Insert the missing square in diversified donors and refit the full layouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
import math
from pathlib import Path

import numpy as np

from autoresearch.common.geometry import save_candidates
from autoresearch.common.polish import add_clearance, decimal_rows, linear_step, spans, try_step
from autoresearch.temp2.insertion_relax import insertions
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.setup import ROOT, targets


def load_bank(n, bank):
    with (bank / f'rows_{n}.txt').open(encoding='ascii') as file:
        for line in file:
            observed, _, label, count = line.split()
            if int(observed) != n:
                raise ValueError(f'Unexpected seed {label}')
            pose = np.asarray([file.readline().split() for _ in range(int(count))], dtype=float)
            yield label, pose


def assess(native, pose, box):
    aligned = recenter(pose, box)
    loss, _, violation = native.objective(aligned.ravel(), len(pose), box)
    return aligned, (violation, loss)


def float_side(pose):
    safe = add_clearance(pose)
    return (float(max(spans(safe))), safe) if safe is not None else (math.inf, None)


def screen_group(library, n, seed, donor, target, tries):
    native = Pressure(library)
    if len(donor) == n:
        starts = [(0., donor)]
    elif len(donor) == n - 1:
        starts = list(insertions(recenter(donor, target), target, tries, spacing=.46))
    else:
        raise ValueError(f'Unsupported seed count for {seed}')
    records = []
    for i, (initial, pose) in enumerate(starts):
        oversize = (.009, .036, .081)[i % 3]
        steered = native.repair(pose, target + oversize, 175)
        current = native.repair(steered, target, 350)
        aligned, (violation, loss) = assess(native, current, target)
        side, _ = float_side(aligned)
        records.append(((n, seed, i, initial, oversize, violation, loss, side), aligned))
    return records


def refine(library, record, start, target, incumbent):
    native = Pressure(library)
    pose = native.repair(start, target, 920)
    pose, key = assess(native, pose, target)
    best_side, best = float_side(pose)
    tries = 0
    for xy, angle in ((.05,.022),(.02,.009),(.007,.003),(.0024,.0012)):
        for step in range(5):
            if key[0] < 2e-8:
                break
            rng = np.random.default_rng(record[0]*1987 + record[2]*173 + tries) if step == 3 else None
            tries += 1
            change = linear_step(pose, angle, rng, method='highs-ipm', fixed_side=target,
                                 release_upright=True, position_trust=xy)
            if change is None:
                break
            attempts = [assess(native, pose + scale*change, target) for scale in (1.,.55,.25)]
            proposal, altered = min(attempts, key=lambda x:x[1])
            if altered >= key:
                break
            pose, key = proposal, altered
            side, safe = float_side(pose)
            if side < best_side:
                best_side, best = side, safe
    if best is not None and best_side < incumbent + .004:
        for angle in (.004, .001):
            best = try_step(best, angle, release_upright=True, method='highs-ipm')
        best_side = float(max(spans(best)))
    n, seed, index = record[:3]
    return (n, seed, index, key[0], key[1], best_side, tries), best, pose


def finalists(records, limit):
    by_violation = sorted(records, key=lambda x:(x[0][5], x[0][6], x[0][7], x[0][:3]))
    by_side = sorted(records, key=lambda x:(x[0][7], x[0][5], x[0][:3]))
    by_family = {}
    for result in by_violation:
        by_family.setdefault(result[0][1], result)
    order = [*by_violation[:limit//2], *by_side[:max(1,limit//4)], *by_family.values(), *by_violation]
    seen = set()
    for row, pose in order:
        identity = row[:3]
        if identity not in seen:
            seen.add(identity)
            yield row, pose
        if len(seen) == limit:
            break


def main(args):
    specs = {int(r['n']):r for r in targets() if args.sizes is None or int(r['n']) in args.sizes}
    if args.sizes is not None and set(args.sizes) != specs.keys():
        raise ValueError('Select only pinned Temp 5 targets')
    modes = {n:(float(r['published_side']), float(r['incumbent_side'])) for n,r in specs.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    library = args.library.resolve()
    by_n = {n: [] for n in specs}
    seeds = []
    for n in specs:
        arrays = list(load_bank(n,args.bank))
        for count, limit in ((n, args.full), (n-1, args.partial)):
            matching = [(label,pose) for label,pose in arrays if len(pose)==count]
            seeds.extend((n,label,pose) for label,pose in matching[:limit])
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'screen.csv').open('x',encoding='utf-8',newline='') as file:
        writer=csv.writer(file,lineterminator='\n')
        writer.writerow(('n','seed','index','initial_loss','warm_margin','violation','loss','side_estimate'))
        futures=[pool.submit(screen_group,library,n,label,pose,modes[n][0],args.tries) for n,label,pose in seeds]
        for i,done in enumerate(as_completed(futures),1):
            results=done.result()
            for row,pose in results:
                by_n[row[0]].append((row,pose))
                writer.writerow(row)
            file.flush()
            if i%5==0 or i==len(futures):
                print(f'Screened {i}/{len(futures)} donors',flush=True)

    leading={n:list(finalists(rows,args.deep)) for n,rows in by_n.items()}
    for n,rows in leading.items():
        np.savez_compressed(args.output/f'finalists_{n}.npz',
                            labels=[f'{row[1]}_{row[2]}' for row,_ in rows], poses=[pose for _,pose in rows])
    saved={}
    sides={n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    checks={}
    nearest={}
    details={n:[] for n in specs}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'refits.csv').open('x',encoding='utf-8',newline='') as file:
        writer=csv.writer(file,lineterminator='\n')
        writer.writerow(('n','seed','index','violation','loss','side_estimate','lp_trials'))
        futures=[pool.submit(refine,library,row,pose,*modes[n]) for n,rows in leading.items() for row,pose in rows]
        for i,done in enumerate(as_completed(futures),1):
            row,safe,pose=done.result()
            n=row[0]
            details[n].append(row)
            if safe is not None and (n not in nearest or row[5]<nearest[n][0]):
                nearest[n]=(row[5],safe)
            writer.writerow(row)
            file.flush()
            if safe is not None and row[5]<float(sides[n])-1e-8:
                coords=list(decimal_rows(safe))
                result=evaluate_transports(n,coords)
                plain=result['decimal']['side']; roundtrip=result['float64_round_trip']['side']
                if plain and roundtrip and max(Decimal(plain),Decimal(roundtrip))<sides[n]:
                    sides[n]=max(Decimal(plain),Decimal(roundtrip))
                    checks[n]=result
                    saved[n]=coords
                    save_candidates(args.output/'verified_improvements.csv',saved)
                    print(f'n={n}: v20 and round trip accept side {sides[n]}',flush=True)
            if i%6==0 or i==len(futures):
                print(f'Finished {i}/{len(futures)} whole-layout refits',flush=True)
    closest={}
    for n,(_,pose) in nearest.items():
        rows=list(decimal_rows(pose))
        closest[n]=evaluate_transports(n,rows)
        save_candidates(args.output/f'closest_{n}.csv',{n:rows})
    summary={'sizes': {n:{'starts':len(by_n[n]),'refits':len(details[n]),
                           'best_target_violation':min((r[3] for r in details[n]),default=None),
                           'best_side':str(sides[n]),'target':specs[n]['published_side'],
                           'target_met':sides[n]<=Decimal(specs[n]['published_side']),
                           'nearest_refit':closest.get(n),'verified_improvement':checks.get(n)}
                       for n in specs}}
    (args.output/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--bank',type=Path,default=ROOT/'bank')
    p.add_argument('--library',type=Path,default=Path('autoresearch/temp1/pressure.dll'))
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--full',type=int,default=6)
    p.add_argument('--partial',type=int,default=5)
    p.add_argument('--tries',type=int,default=10)
    p.add_argument('--deep',type=int,default=7)
    p.add_argument('--sizes',type=int,nargs='+')
    a=p.parse_args()
    if min(a.workers,a.full,a.partial,a.tries,a.deep)<1:
        p.error('worker count and search budgets must be positive')
    main(a)
