"""Prepare rigid local graft searches and audit their directly feasible layouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from decimal import Decimal
import json
from pathlib import Path

import numpy as np

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import add_clearance, decimal_rows, normalize, spans
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.grow_insertions import cavities
from autoresearch.temp5.seam_refill import load
from autoresearch.temp5.setup import ROOT, targets


ALTERNATES = {
    456: ROOT/'weld_verification'/'partial_456.csv',
    738: ROOT/'corners_633_donor'/'partial_738.csv',
    794: ROOT/'weld_search'/'repair_partial_794'/'partial_794.csv',
}
PROTOTYPES = {456:261,738:633,794:491}


def write(path,n,entries):
    with path.open('x',encoding='ascii',newline='\n') as stream:
        for label,pose in entries:
            stream.write(f'{n} 0 {label} {len(pose)}\n')
            np.savetxt(stream,pose,fmt='%.17g')


def prepare(args):
    specifications = {int(row['n']):row for row in targets()}
    previous = dict(groups(ROOT/'predecessors.csv'))
    wanted = {n:{n-2,n-1,n,n+1,n+2,n+5,n+11,PROTOTYPES[n]} for n in args.sizes}
    relevant = set.union(*wanted.values())
    portfolio = {n:rows for n,rows in groups(ROOT/'public_refresh'/'hopper_latest.csv') if n in relevant}
    args.output.mkdir(parents=True,exist_ok=False)
    summaries = []
    for n in args.sizes:
        box = float(specifications[n]['published_side'])+args.margin-7e-7
        alternate_count,alternate = next(groups(ALTERNATES[n]))
        if alternate_count!=n-1:
            raise ValueError(f'n={n}: alternate must be one square short')
        hosts = []
        anchors = []
        for label,points in (('predecessor',previous[n-1]),('alternate',alternate)):
            safe = add_clearance(normalize(np.array(points,dtype=float)))
            if safe is None or max(spans(safe))>=box:
                raise ValueError(f'n={n}: host {label} does not fit the search box')
            pose = recenter(safe,box)
            hosts.append((label,pose))
            found = list(cavities(pose,box,20,spacing=.90))
            holes = np.array([a for _,a in found],dtype=float).reshape(-1,3)
            tilted = pose[np.abs(pose[:,2])>.08]
            anchors.append((label,np.vstack((pose[::3],tilted[::2],holes,holes))))
        modern = ROOT/'public_refresh'/'shubin_alternate_seeds.csv'
        donors = [(f'public_{m}',np.array(portfolio[m],dtype=float)) for m in sorted(wanted[n])]
        donors.append(('gallery',np.array(dict(groups(modern))[n],dtype=float)))
        if n==794:
            path = ROOT/'filled_band_diverse_checks'/'partial_794_790.csv'
            donors.append(('filled_bands',np.array(next(groups(path))[1],dtype=float)))
        donors.append(('short_alternate',hosts[-1][1]))
        cleaned = []
        for label,pose in donors:
            safe = add_clearance(normalize(pose))
            if safe is None:
                raise ValueError(f'n={n}: donor {label} could not be separated')
            cleaned.append((label,safe))
        write(args.output/f'hosts_{n}.txt',n,hosts)
        write(args.output/f'anchors_{n}.txt',n,anchors)
        write(args.output/f'donors_{n}.txt',n,cleaned)
        summaries.append(dict(n=n,box=box,hosts=[label for label,_ in hosts],
                              anchor_counts=[len(poses) for _,poses in anchors],donors=[label for label,_ in donors]))
        print(f'n={n}: {len(donors)} donor layouts and {sum(len(x[1]) for x in anchors)} host anchors',flush=True)
    (args.output/'inputs.json').write_text(json.dumps(summaries,indent=2)+'\n',encoding='utf-8')


def check_offer(job):
    n,source,pose = job
    safe = add_clearance(normalize(pose))
    if safe is None:
        return n,source,None,None
    rows = list(decimal_rows(safe))
    return n,source,rows,evaluate_transports(n,rows)


def audit(args):
    specs = {int(row['n']):row for row in targets()}
    args.output.mkdir(parents=True,exist_ok=False)
    jobs = []
    for folder in args.folders:
        for n in args.sizes:
            with (folder/f'offers_{n}.csv').open(encoding='ascii',newline='') as stream:
                offers = {f'graft_{row["trial"]}':row for row in csv.DictReader(stream)}
            for _,label,pose in load(folder/f'rows_{n}.txt'):
                if float(offers[label]['minimum_overlap'])<=0.:
                    jobs.append((n,f'{folder.name}_{label}',pose))
    final = []
    improvements = {}
    sides = {n:Decimal(specs[n]['incumbent_side']) for n in args.sizes}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n,source,rows,checks in pool.map(check_offer,jobs):
            final.append(dict(n=n,source=source,checks=checks))
            if not checks or not all(item['side'] for item in checks.values()):
                continue
            width = max(Decimal(item['side']) for item in checks.values())
            save_candidates(args.output/f'closest_{n}_{source}.csv',{n:rows})
            if width<sides[n]:
                sides[n]=width
                improvements[n]=rows
                print(f'n={n}: verified {width}',flush=True)
    if improvements:
        save_candidates(args.output/'verified_improvements.csv',improvements)
    (args.output/'result.json').write_text(json.dumps(final,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command',required=True)
    ready = subs.add_parser('prepare')
    ready.add_argument('output',type=Path)
    ready.add_argument('--sizes',nargs='+',choices=tuple(ALTERNATES),type=int,default=list(ALTERNATES))
    ready.add_argument('--margin',type=float,default=0.)
    verify = subs.add_parser('verify')
    verify.add_argument('output',type=Path)
    verify.add_argument('folders',type=Path,nargs='+')
    verify.add_argument('--sizes',nargs='+',choices=tuple(ALTERNATES),type=int,default=list(ALTERNATES))
    verify.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    (prepare if args.command=='prepare' else audit)(args)
