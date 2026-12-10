"""Measure how much of each legal predecessor matches its full incumbent."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from autoresearch.common.geometry import groups
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp5.refit import float_side, load_bank
from autoresearch.temp5.setup import ROOT, targets


def match(donor, full, box):
    alignments = []
    turn_limit = np.deg2rad(4)
    for swap, sx, sy in product((False,True),(-1,1),(-1,1)):
        order = [1,0] if swap else [0,1]
        centers = (donor[:,order]-box/2)*[sx,sy]+box/2
        theta = donor[:,2] * (-1 if swap else 1) * sx * sy
        turns = abs((theta[:,None]-full[:,2]+np.pi/4) % (np.pi/2)-np.pi/4)
        distances = cdist(centers,full[:,:2],metric='sqeuclidean')
        assignment_cost = distances + turns**2
        i,j = linear_sum_assignment(assignment_cost)
        close = (distances[i,j]<.15**2) & (turns[i,j]<turn_limit)
        tilted = (abs(theta[i])>turn_limit) | (abs(full[j,2])>turn_limit)
        cost = float(assignment_cost[i,j].mean())
        alignments.append((cost,swap,sx,sy,int(close.sum()),int((tilted&close).sum()),int(tilted.sum())))
    return min(alignments)


def run(output):
    full = dict(groups(ROOT/'incumbent.csv'))
    previous = dict(groups(ROOT/'predecessors.csv'))
    with output.open('x',encoding='utf-8',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(('n','donor','reference_side','pairs','mean_assignment_cost','swap_axes',
                         'reflect_x','reflect_y','close_pairs','close_tilted_pairs','tilted_pairs'))
        for spec in targets():
            n,box = int(spec['n']),float(spec['published_side'])
            target = recenter(np.asarray(full[n],dtype=float),box)
            donors = [('preceding_incumbent',np.asarray(previous[n-1],dtype=float))]
            donors.extend((label,pose) for label,pose in load_bank(n,ROOT/'bank') if len(pose)==n-1)
            for label,donor in donors:
                reference,safe = float_side(donor)
                if reference > box-4e-7:
                    continue
                cost,swap,sx,sy,count,close_tilted,tilted = match(recenter(safe,box),target,box)
                writer.writerow((n,label,reference,n-1,cost,swap,sx<0,sy<0,count,close_tilted,tilted))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    run(parser.parse_args().output)
