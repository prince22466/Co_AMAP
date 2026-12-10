"""Crop full tiles at periodic cuts and make room for upright boundary rows."""

import argparse
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from autoresearch.common.polish import half_extent
from autoresearch.temp5.adaptive_rows_seeds import feasible, stamp
from autoresearch.temp5.periodic_search import cuts_on_axis, lattice, penalties
from autoresearch.temp5.setup import targets


PITCH = 1.+2e-8
PAD = 5e-8


def phase_options(axis,half,period,count):
    proposed = cuts_on_axis(axis,half,period)
    error = penalties(axis,half,proposed,period)
    count_crossing = (error>1e-8).sum(axis=1)
    order = np.lexsort((np.arange(len(proposed)),(error**2).sum(axis=1),count_crossing))
    selected = []
    for i in order:
        if all(abs((proposed[i]-j+period/2)%period-period/2)>.15 for j in selected):
            selected.append(proposed[i])
        if len(selected)==count:
            break
    return selected


def subsets(pose,box):
    x,y,a = pose.T
    half = half_extent(a)
    yield 'plain',pose
    # Reserve straight rails, stepped rails, or opposite corners before row fill.
    for width in (1.+PAD,1.17,2.+2*PAD):
        x_clear = x-half>=width
        y_clear = y-half>=width
        y_high = y+half<=box-width
        yield f'lower_{width:.3f}',pose[y_clear]
        yield f'left_{width:.3f}',pose[x_clear]
        yield f'corner_{width:.3f}',pose[x_clear&y_clear]
        if width<1.3:
            for cut in (box*.34,box*.56,box*.74):
                front = (x-half<cut)&y_clear
                back = (x+half>cut)&y_high
                not_cut = (x+half<=cut)|y_high
                not_cut &= (x-half>=cut)|y_clear
                yield f'step_{width:.3f}_{cut:.3f}',pose[(front|back)&not_cut]
    for fraction in (.32,.48,.66,.82):
        radius = fraction*box
        yield f'diagonal_{fraction:.2f}',pose[abs(x-y)<=radius]


def generate(n,box,num_orientations,phase_count):
    choices = [(a,b) for a in range(1,34) for b in range(1,a+1)
               if n<=a*a+b*b<=(box+.04)**2]
    choices.sort(key=lambda pair:(pair[0]**2+pair[1]**2,pair[1]))
    indexes = np.unique(np.linspace(0,len(choices)-1,min(len(choices),num_orientations)).round().astype(int))
    for index in indexes:
        a,b = choices[index]
        period = math.hypot(a,b)*PITCH
        cells = lattice(a,b)
        cells[:,:2] *= PITCH
        half = half_extent(cells[:,2])
        x = phase_options(cells[:,0],half,period,phase_count)
        y = phase_options(cells[:,1],half,period,phase_count)
        for i,j in product(range(len(x)),range(len(y))):
            translated = cells.copy()
            translated[:,:2] = (translated[:,:2]-[x[i],y[j]])%period
            all_cells = np.vstack([translated+np.array([dx*period,dy*period,0.]) for dx,dy in product((0,1),repeat=2)])
            extent = half_extent(all_cells[:,2,None])
            inside = ((all_cells[:,:2]>=extent+PAD)&(all_cells[:,:2]<=box-extent-PAD)).all(axis=1)
            for kind,pose in subsets(all_cells[inside],box):
                if len(pose)>=n//3:
                    yield f'periodic_{a}_{b}_{i}_{j}_{kind}',pose


def run(args):
    specs = {int(row['n']):row for row in targets() if int(row['n']) in args.sizes}
    args.output.mkdir(parents=True,exist_ok=False)
    summary = []
    for n,row in specs.items():
        box = float(row['published_side'])-3e-7
        seen = set()
        proposed,largest = 0,0
        with (args.output/f'skeletons_{n}.txt').open('x',encoding='ascii',newline='\n') as stream:
            for label,pose in generate(n,box,args.orientations,args.phases):
                proposed += 1
                code = stamp(pose)
                if code in seen:
                    continue
                if not feasible(pose,box):
                    raise ValueError(f'Illegal core {label} at n={n}')
                seen.add(code)
                largest = max(largest,len(pose))
                stream.write(f'{n} {box:.15f} {label} {len(pose)}\n')
                np.savetxt(stream,pose,fmt='%.17g')
        summary.append(dict(n=n,box=box,proposed=proposed,unique=len(seen),largest_core=largest))
        print(f'n={n}: {len(seen)} legal cores, largest {largest}',flush=True)
    (args.output/'inputs.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--orientations',type=int,default=5)
    parser.add_argument('--phases',type=int,default=2)
    args = parser.parse_args()
    if min(args.orientations,args.phases)<1:
        parser.error('Use positive search budgets')
    run(args)
