"""Bracketing the number of tiles that must leave a rigid donor exterior."""
import argparse
import heapq
from itertools import product
import json
from pathlib import Path
import numpy as np
from closure import load
from pilot import half
from refit import checks


def best_at_bearing(poses, angle, side):
    xy = poses[:, :2] - poses[:, :2].mean(axis=0)
    c, s = np.cos(angle), np.sin(angle)
    xy = xy @ np.array([[c, s], [-s, c]])
    radii = half(poses[:, 2] + angle)[:, None]
    low, high = xy - radii, xy + radii
    # Move a nonempty frame right and up until it touches retained tiles.
    # This proves that searching the two lists of edge events is sufficient.
    mx = (low[:, 0] >= low[:, 0, None]) & (high[:, 0] <= low[:, 0, None]+side)
    my = (low[:, 1] >= low[:, 1, None]) & (high[:, 1] <= low[:, 1, None]+side)
    ij = np.unravel_index(np.argmax((mx.astype(np.int16) @ my.T)), mx.shape)
    keep = mx[ij[0]] & my[ij[1]]
    return int(keep.sum()), keep


def bracket(poses, side, steps):
    delta = np.pi / (4*steps)
    # Any subset that fits at a between-sample bearing must fit its nearest
    # sampled bearing in this expanded frame. Include conservative fp guards.
    expanded = side * (np.cos(delta) + np.sin(delta)) + 1e-10
    upper, lower, best_angle, mask = 0, 0, 0., None
    for angle in np.linspace(0., np.pi/2, steps, endpoint=False):
        upper = max(upper, best_at_bearing(poses, angle, expanded)[0])
        k, kept = best_at_bearing(poses, angle, side-1e-10)
        if k > lower:
            lower, best_angle, mask = k, angle, kept
    return dict(side=side, samples=steps, expanded=expanded,
                keep_lower=lower, keep_upper=upper,
                must_move_at_least=len(poses)-upper,
                witness_cut=None if mask is None else np.flatnonzero(~mask).tolist(),
                witness_bearing=best_angle)


def tighten(poses, side, base, steps=96, budget=16000):
    """Refine only angular intervals whose upper count exceeds a witness."""
    lower, mask, witness = base["keep_lower"], base["witness_cut"], base["witness_bearing"]
    heap, evaluations = [], 0
    def add(angle, delta):
        nonlocal evaluations, lower, mask, witness
        expanded = side * (np.cos(delta) + np.sin(delta)) + 1e-10
        hi = best_at_bearing(poses, angle, expanded)[0]
        evaluations += 1
        if hi > lower:
            k, kept = best_at_bearing(poses, angle, side-1e-10)
            if k > lower:
                lower, mask, witness = k, np.flatnonzero(~kept).tolist(), angle
            if hi > lower:
                heapq.heappush(heap, (-hi, -delta, angle))
    delta=np.pi/(4*steps)
    for i in range(steps):
        add((2*i+1)*delta, delta)
    while heap and -heap[0][0] > lower and evaluations < budget and -heap[0][1] > 1e-10:
        _, neg, middle = heapq.heappop(heap)
        d=-neg/2
        add(middle-d,d)
        add(middle+d,d)
    upper=max(lower, -heap[0][0] if heap else 0)
    return dict(keep_lower=lower, keep_upper=upper, must_move_at_least=len(poses)-upper,
                witness_cut=mask, witness_bearing=witness, interval_evaluations=evaluations)


def controls():
    grid = np.array([(i, j, 0.) for i,j in product(range(3), repeat=2)])
    a = bracket(grid, 2.01, 144)
    assert a['keep_lower'] == a['keep_upper'] == 4
    keep = np.delete(grid, a['witness_cut'], axis=0)
    assert all(v['reason']=='ok' for v in checks(keep).values())
    # Long row deliberately rotated off grid: the expanded test must not
    # exclude a fit that can be missed by a sampled strict test.
    angle=0.713
    row=np.array([(i*np.cos(angle), i*np.sin(angle), angle) for i in range(3)])
    # At exactly 45 deg, its enclosing square has side 2*sqrt(2).
    b=bracket(row, 2*np.sqrt(2)+1e-8, 24)
    assert b['keep_upper']==3 and b['keep_lower']<3
    return [a,b]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('gates', type=Path)
    parser.add_argument('result', type=Path)
    args = parser.parse_args()
    control=controls()
    d=load(args.archive)
    rows=[]
    for r in json.loads(args.gates.read_text())['gates']:
        n=r['n']
        for scale in (.25, .5, 1.):
            side=r['s5']+scale*(r['s5_gate']-r['s5'])
            out=bracket(d[n],side,1024)
            tight = tighten(d[n],side,out)
            q=np.delete(d[n],tight["witness_cut"],axis=0)
            a=tight["witness_bearing"]
            c,s=np.cos(a),np.sin(a)
            q[:,:2]=(q[:,:2]-q[:,:2].mean(axis=0)) @ np.array([[c,s],[-s,c]])
            q[:,2]+=a
            v=checks(q)
            accepted=all(x["side"] is not None and float(x["side"])<=side for x in v.values())
            rows.append(dict(n=n,fraction_to_gate=scale,uniform=out,adaptive=tight,
                             strict_v20_witness=accepted,witness_v20=v))
    args.result.write_text(json.dumps(dict(controls=control,cases=rows),indent=2)+'\n')

if __name__=='__main__':
    main()
