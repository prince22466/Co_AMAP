"""Enumerate every wall-cut interval for a rigid periodic lattice."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from autoresearch.common.polish import half_extent
from autoresearch.temp5.adaptive_rows_seeds import feasible, stamp
from autoresearch.temp5.periodic_crops import PAD, PITCH
from autoresearch.temp5.periodic_search import lattice
from autoresearch.temp5.setup import targets


def axis_masks(axis, half, box, period):
    low = half+PAD+2e-9
    high = box-low
    if high-low>=period:
        raise ValueError('This cut model requires at most one legal image per axis')
    edges = np.unique(np.r_[0.,(axis-low)%period,(axis-high)%period])
    next_edges = np.r_[edges[1:],period]
    samples = np.r_[edges,(edges+next_edges)/2.]
    masks = {}
    for phase in samples:
        shifted = (axis-phase)%period
        placed = np.where(shifted<low-1e-12,shifted+period,shifted)
        active = (placed>=low-1e-12)&(placed<=high+1e-12)
        bits = int.from_bytes(np.packbits(active,bitorder='little').tobytes(),'little')
        masks.setdefault(bits,float(phase))
    return masks


def best_cuts(cells,box,period):
    half = float(half_extent(cells[0,2]))
    x_masks = axis_masks(cells[:,0],half,box,period)
    y_masks = axis_masks(cells[:,1],half,box,period)
    best = None
    for left,x in x_masks.items():
        for bottom,y in y_masks.items():
            agreed = left&bottom
            count = agreed.bit_count()
            if best is None or count>best[0]:
                best = (count,x,y,agreed)
    count,x,y,agreed = best
    visible = np.unpackbits(np.frombuffer(agreed.to_bytes((len(cells)+7)//8,'little'),dtype=np.uint8),
                            bitorder='little',count=len(cells)).astype(bool)
    placement = cells[visible].copy()
    low = half+PAD+2e-9
    shifted = (placement[:,:2]-[x,y])%period
    placement[:,:2] = np.where(shifted<low-1e-12,shifted+period,shifted)
    return count,len(x_masks),len(y_masks),placement


def run(output,sizes):
    specs = [row for row in targets() if int(row['n']) in sizes]
    output.mkdir(parents=True,exist_ok=False)
    rows = []
    for spec in specs:
        n = int(spec['n'])
        box = float(spec['published_side'])-3e-7
        choices = [(a,b) for a in range(1,34) for b in range(1,a+1)
                   if n<=a*a+b*b<=(box+.04)**2]
        seen = set()
        largest = 0
        with (output/f'skeletons_{n}.txt').open('x',encoding='ascii',newline='\n') as stream:
            for a,b in choices:
                period = math.hypot(a,b)*PITCH
                cells = lattice(a,b)
                cells[:,:2] *= PITCH
                count,cx,cy,pose = best_cuts(cells,box,period)
                assert feasible(pose,box)
                largest = max(largest,count)
                rows.append((n,a,b,period,box,cx,cy,cx*cy,count))
                token = stamp(pose)
                if token not in seen:
                    seen.add(token)
                    stream.write(f'{n} {box:.15f} cut_{a}_{b} {len(pose)}\n')
                    np.savetxt(stream,pose,fmt='%.17g')
        print(f'n={n}: all cut intervals for {len(choices)} orientations, largest {largest}',flush=True)
    with (output/'cut_counts.csv').open('x',encoding='ascii',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(('n','a','b','period','box','x_masks','y_masks','mask_pairs','largest'))
        writer.writerows(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    args = parser.parse_args()
    run(args.output,args.sizes)
