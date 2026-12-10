"""Screen cached portfolios and minimize the enclosing square of each rigid layout."""
import csv
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.temp4.tighten_roundtrip import evaluate_transports

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
OLD = OUT.parent / "temp5"
BASE = ROOT / "submissions/submission_11.csv"
SIZES = (738, 456, 794, 730, 499, 371, 962, 914, 414, 332)


def orientation(rows):
    x, y, a = np.asarray(rows, float).T
    centers = x + 1j*y
    axis = np.exp(1j*a)/2
    corners = np.concatenate([centers + axis * k for k in (1+1j, 1-1j, -1+1j, -1-1j)])
    hull = corners[ConvexHull(np.c_[corners.real, corners.imag]).vertices]
    # Support vertices change only when an edge aligns with a box axis.
    cuts = sorted({0., math.pi/2, *(-np.angle(np.roll(hull,-1)-hull) % (math.pi/2))})
    angles = list(cuts)
    for lo, hi in zip(cuts, cuts[1:]):
        p = hull*np.exp(1j*(lo+hi)/2)
        dx = hull[p.real.argmax()]-hull[p.real.argmin()]
        dy = hull[p.imag.argmax()]-hull[p.imag.argmin()]
        # On this interval each width is concave. Also test where widths cross.
        cross = math.atan2(dx.real-dy.imag, dx.imag+dy.real) % math.pi
        if lo < cross < hi:
            angles.append(cross)
    def span(t):
        p = hull*np.exp(1j*t)
        return max(np.ptp(p.real), np.ptp(p.imag))
    t = min(angles, key=span)
    return span(0), span(t), t


def screen():
    baseline = {n:r for n,r in groups(BASE) if n in SIZES}
    sides = {n:orientation(r)[0] for n,r in baseline.items()}
    files = [BASE, *sorted((OLD/'dec10_public').glob('*.download')),
             *sorted((OLD/'dec10_morning_public').glob('*.csv')),
             OLD/'hopper_v131/submission.csv', OLD/'dec10_nevska_archive/explorer_v20.zip']
    results, winners, cache = [], {}, {}
    for path in files:
        archive = zipfile.ZipFile(path) if path.suffix=='.zip' else None
        with (io.TextIOWrapper(archive.open('public_frontier_packings.csv')) if archive
              else path.open(encoding='utf-8-sig')) as f:
            layouts = {}
            for row in csv.DictReader(f):
                n = int(row['n'])
                if n in sides:
                    layouts.setdefault(n, {})[int(row['square_id'])] = tuple(row[k] for k in ('x','y','angle'))
        if archive:
            archive.close()
        for n, indexed in layouts.items():
            if set(indexed)!=set(range(n)):
                continue
            rows = [indexed[i] for i in range(n)]
            raw, best, t = orientation(rows)
            record = dict(n=n,source=path.name,side=raw,rotated_side=best,angle=t,baseline=sides[n])
            for side, angle in [(raw,0.),(best,t)]:
                if side >= sides[n]-1e-12:
                    continue
                proposed = rows
                if angle:
                    x,y,a = np.asarray(rows,float).T
                    p = (x+1j*y)*np.exp(1j*angle)*(1+1e-13)
                    proposed = list(zip(map(str,p.real),map(str,p.imag),map(str,a+angle)))
                key = n,tuple(proposed)
                if key not in cache:
                    cache[key] = evaluate_transports(n,proposed)
                checks = cache[key]
                record.setdefault('checks',[]).append(checks)
                if all(v['side'] for v in checks.values()):
                    worst = max(float(v['side']) for v in checks.values())
                    if worst < min(sides[n],winners.get(n,(math.inf,))[0]):
                        winners[n] = worst,proposed
            results.append(record)
    (OUT/'screen.json').write_text(json.dumps(results,indent=2))
    if winners:
        save_candidates(OUT/'verified.csv',{n:v[1] for n,v in winners.items()})
        portfolio = dict(groups(BASE))
        portfolio.update({n:v[1] for n,v in winners.items()})
        save_candidates(OUT/'submission.csv',portfolio)
    for n in SIZES:
        print(n,sides[n],min(r['rotated_side'] for r in results if r['n']==n),winners.get(n,())[:1])


if __name__=='__main__':
    screen()

