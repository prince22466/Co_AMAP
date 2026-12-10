"""Apply the shared row-exchange search to the new donor seam layouts."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import subprocess

import numpy as np

from autoresearch.common.polish import decimal_rows, spans
from autoresearch.temp3.prepare_requested import signature
from autoresearch.temp5.setup import ROOT, targets


def load(path):
    with path.open(encoding='ascii') as file:
        for line in file:
            _,box,label,count = line.split()
            pose = np.asarray([file.readline().split() for _ in range(int(count))],dtype=float)
            yield float(box),label,pose


def refill(executable, output, spec, limit, sources):
    n,published = int(spec['n']),float(spec['published_side'])
    directory = output/str(n)
    directory.mkdir()
    origins = Counter()
    pool = []
    for mode,source in zip(('band_seams','band_oblique'),sources,strict=True):
        path = source/f'seeds_{n}.txt'
        for box,label,pose in load(path):
            pool.append((mode,box,label,pose))
    seen = set()
    source_path = directory/'seeds.txt'
    with source_path.open('x',encoding='ascii',newline='\n') as file:
        for mode,box,label,pose in sorted(pool,key=lambda item:(-len(item[3]),max(spans(item[3])))):
            if origins[mode,box]>=limit or len(pose)<n-4:
                continue
            mark = signature(pose)
            if mark in seen:
                continue
            seen.add(mark)
            origins[mode,box] += 1
            file.write(f'{n} {published+5e-7:.15f} {mode}_{label} {len(pose)}\n')
            file.writelines(' '.join(row)+'\n' for row in decimal_rows(pose))
    trials = directory/'trials.csv'
    with (directory/'stdout.txt').open('x',encoding='utf-8') as log:
        subprocess.run([executable,source_path,trials,directory/'offers.csv',directory/'families'],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    with trials.open(encoding='ascii',newline='') as file:
        rows = list(csv.DictReader(file))
    result = {'n':n,'seeds':len(seen),'plans':sum(int(row['plans']) for row in rows),
              'target_best':max((int(row['staggered_count']) for row in rows if float(row['test_side'])<published),default=0),
              'warm_best':max((int(row['staggered_count']) for row in rows if float(row['test_side'])>published),default=0)}
    print(result,flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--exe',type=Path,default=ROOT/'row_sweep/row_exchange.exe')
    parser.add_argument('--axial',type=Path,default=ROOT/'band_seams')
    parser.add_argument('--oblique',type=Path,default=ROOT/'band_oblique')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--limit',type=int,default=3)
    args = parser.parse_args()
    if min(args.workers,args.limit)<1:
        parser.error('Positive search budgets are required')
    args.output.mkdir(parents=True,exist_ok=False)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        jobs = [executor.submit(refill,args.exe.resolve(),args.output,spec,args.limit,(args.axial,args.oblique))
                for spec in targets()]
        results = sorted((job.result() for job in as_completed(jobs)),key=lambda row:row['n'])
    (args.output/'result.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
