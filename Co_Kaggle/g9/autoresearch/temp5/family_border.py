"""Build verified border extensions of compact donors for insertion searches."""

import argparse
from decimal import Decimal
from itertools import product
import json
from pathlib import Path

import numpy as np

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import decimal_rows, normalize, spans
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.band_alignment import match
from autoresearch.temp5.graft_augment_seeds import write
from autoresearch.temp5.refit import float_side
from autoresearch.temp5.setup import ROOT, targets


PITCH = 1.+1e-8


def extend(donor, box, sx, sy, phase):
    transformed = donor.copy()
    transformed[:,:2] *= (sx,sy)
    transformed[:,2] *= sx*sy
    transformed = normalize(transformed)
    space = box-PITCH-spans(transformed)
    if min(space)<0.:
        return None
    transformed[:,:2] += PITCH+phase*np.minimum(space,.65)
    count = int(box/PITCH)
    steps = .5+PITCH*np.arange(count)
    slack = box-PITCH*count
    across = np.column_stack((steps+phase*slack,np.full(count,.5),np.zeros(count)))
    upwards = np.column_stack((np.full(count-1,.5),steps[1:]+(1-phase)*slack,np.zeros(count-1)))
    return np.vstack((transformed,across,upwards))


def run(args):
    spec = next(row for row in targets() if int(row['n'])==args.n)
    target = Decimal(spec['published_side'])
    box = float(target)-2e-6
    donor = np.asarray(next(rows for n,rows in groups(args.source) if n==args.donor),dtype=float)
    original = np.asarray(next(rows for n,rows in groups(ROOT/'predecessors.csv') if n==args.n-1),dtype=float)
    original = recenter(original,box)
    args.output.mkdir(parents=True,exist_ok=False)
    choices = []
    for sx,sy,phase in product((-1,1),(-1,1),(0.,.42,.84)):
        pose = extend(donor,box,sx,sy,phase)
        if pose is None or len(pose)!=args.n-1:
            continue
        length,safe = float_side(pose)
        if safe is None or length>=float(target)-4e-7:
            continue
        aligned = recenter(safe,box)
        score = match(aligned,original,box)
        choices.append((sx,sy,phase,length,*score[4:],aligned))
    records = []
    for index,(sx,sy,phase,length,close,close_tilted,tilted,pose) in enumerate(
            sorted(choices,key=lambda item:(item[5],item[3],item[:3]))):
        if index>=args.limit:
            break
        folder = args.output/f'border_{index}'
        folder.mkdir()
        coords = list(decimal_rows(pose))
        checks = evaluate_transports(len(coords),coords)
        verified = [entry['side'] for entry in checks.values()]
        if all(verified) and max(map(Decimal,verified))<=target:
            save_candidates(folder/f'partial_{args.n}.csv',{len(coords):coords})
            write(folder/f'seeds_{args.n}.txt',args.n,[(folder.name,pose)])
        records.append(dict(folder=folder.name,reflection=[sx,sy],phase=phase,estimated_side=length,
                            close_pairs=close,close_tilted_pairs=close_tilted,tilted_pairs=tilted,checks=checks))
    result = dict(n=args.n,donor=args.donor,source=args.source.as_posix(),proposed=12,
                  feasible_estimates=len(choices),records=records)
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--n',type=int,required=True)
    parser.add_argument('--donor',type=int,required=True)
    parser.add_argument('--limit',type=int,default=5)
    run(parser.parse_args())
