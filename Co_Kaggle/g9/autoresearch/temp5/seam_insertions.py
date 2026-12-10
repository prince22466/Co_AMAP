"""Screen full layouts and insert missing squares into selected donor layouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path

import numpy as np

from opencl_search import accelerator, evolve
from autoresearch.common.geometry import save_candidates
from autoresearch.common.polish import decimal_rows, spans
from autoresearch.temp2.insertion_relax import insertions
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp3.prepare_requested import signature
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.refit import assess, finalists, float_side, refine
from autoresearch.temp5.seam_refill import load
from autoresearch.temp5.setup import ROOT, targets


def seeds(n, box, limit, sources, include_full=False):
    options = []
    if include_full:
        sources = tuple(dict.fromkeys(sources))
    modes = [source.name for source in sources] if include_full else ('band_seams','band_oblique')
    minimum = n-3 if include_full else n-2
    maximum = n if include_full else n-1
    for mode,source in zip(modes,sources,strict=True):
        for _,label,pose in load(source/f'seeds_{n}.txt'):
            if minimum<=len(pose)<=maximum:
                options.append((mode+'_'+label,pose))
    options.sort(key=lambda item:(-len(item[1]),max(spans(item[1]))))
    seen = set()
    donors = []
    for label,pose in options:
        key = signature(pose)
        if key in seen:
            continue
        seen.add(key)
        donors.append((label,pose))
        if len(donors)>=limit:
            break
    rng = np.random.default_rng(n+2581)
    for label,pose in donors:
        placed = recenter(pose,box)
        if len(pose)==n:
            yield label,0.,placed
            for step in (.006,.014,.026,.037,.048):
                perturbed = placed+rng.uniform(-step,step,placed.shape)*[1.,1.,.55]
                yield label,0.,perturbed
        elif len(pose)==n-1:
            yield from ((label,cost,trial) for cost,trial in insertions(placed,box,12,spacing=.68))
        else:
            for first,trial in insertions(placed,box,4,spacing=.9):
                accepted = 0
                for second,pair in insertions(trial,box,6,spacing=.68):
                    if np.linalg.norm(pair[-1,:2]-trial[-1,:2])>1.3:
                        if len(pair)==n:
                            yield label,first+second,pair
                        else:
                            for third,triple in insertions(pair,box,2,spacing=.85):
                                yield label,first+second+third,triple
                        accepted += 1
                    if accepted==3:
                        break


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    library = args.library.resolve()
    native = Pressure(library)
    runtime = accelerator(kernel_source=(ROOT.parent/'common/cpp/opencl_pressure.cl').read_text(encoding='ascii'))
    specs = {int(row['n']):row for row in targets()}
    best = {n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    winners = {}
    verified = []
    counts = {}
    with (args.output/'screen.csv').open('x',encoding='utf-8',newline='') as file, \
            ProcessPoolExecutor(max_workers=args.workers) as pool:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','seed','index','initial_loss','warm_margin','violation','loss','side_estimate'))
        pending = []
        for n,spec in specs.items():
            target,before = float(spec['published_side']),float(spec['incumbent_side'])
            margin = args.margin
            options = list(seeds(n,target+margin,args.donors,(args.axial,args.oblique),args.include_full))
            counts[n] = len(options)
            if not options:
                continue
            states = np.asarray([pose for _,_,pose in options])
            boxes = (target+margin,target+.28*margin,target) if args.include_full else (target+margin,target)
            for box in boxes:
                states = evolve(runtime,np.asarray([recenter(pose,box) for pose in states]),box,.72)
            screened = []
            for i,((label,cost,_),pose) in enumerate(zip(options,states,strict=True)):
                pose,(violation,loss) = assess(native,pose,target)
                side,_ = float_side(pose)
                row = n,label,i,cost,margin,violation,loss,side
                screened.append((row,pose))
                writer.writerow(row)
            file.flush()
            for row,pose in finalists(screened,args.finalists):
                pending.append(pool.submit(refine,library,row,pose,target,before))
            print(f'n={n}: screened {counts[n]} starts from input layouts',flush=True)
        for job in as_completed(pending):
            row,safe,_ = job.result()
            n,label,index,violation,loss,side,lp_trials = row
            result = dict(n=n,source=label,index=index,violation=violation,loss=loss,
                          side_estimate=side if np.isfinite(side) else None,lp_trials=lp_trials)
            if safe is not None:
                coords = list(decimal_rows(safe))
                checks = evaluate_transports(n,coords)
                result['checks'] = checks
                values = [checks[k]['side'] for k in ('decimal','float64_round_trip')]
                if all(values):
                    value = max(map(Decimal,values))
                    save_candidates(args.output/f'closest_{n}_{index}.csv',{n:coords})
                    if value<best[n]:
                        best[n] = value
                        winners[n] = coords
                        save_candidates(args.output/'verified_improvements.csv',winners)
                        print(f'n={n}: v20 and round trip accept side {value}',flush=True)
            verified.append(result)
    summary = {'device':runtime[-1].name,'starts':counts,'refits':verified,
               'best_side':{n:str(side) for n,side in best.items()}}
    (args.output/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--axial',type=Path,default=ROOT/'band_seams')
    parser.add_argument('--oblique',type=Path,default=ROOT/'band_oblique')
    parser.add_argument('--library',type=Path,default=Path('autoresearch/temp1/pressure.dll'))
    parser.add_argument('--donors',type=int,default=5)
    parser.add_argument('--finalists',type=int,default=5)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--margin',type=float,default=.034)
    parser.add_argument('--include-full',action='store_true')
    args = parser.parse_args()
    if min(args.donors,args.finalists,args.workers,args.margin)<=0:
        parser.error('Positive search budgets are required')
    run(args)
